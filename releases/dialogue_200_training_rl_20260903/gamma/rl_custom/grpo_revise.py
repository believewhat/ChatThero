#!/usr/bin/env python3
# train_grpo.py


import warnings
import argparse
import torch
import json
import re
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from thefuzz import fuzz
from trl import GRPOConfig
from GRPOL_Trainer import GRPOLTrainer
from GRPOL_Reward import accuracy_reward, reward_with_tokenizer
from functools import partial


# Filter out specific warnings
warnings.filterwarnings("ignore", message="equations is deprecated, as it handled by the parser now")


IGNORE_TOKEN_ID = -100




def load_json_dataset(file_path, train_ratio=1.0):
   with open(file_path, 'r') as f:
       data = json.load(f)
   df = pd.DataFrame(data)
   train_size = int(len(df) * train_ratio)
   train_df = df[:train_size]
   test_df = df[train_size:]
   train_dataset = Dataset.from_pandas(train_df)
   test_dataset = Dataset.from_pandas(test_df)
   return train_dataset, test_dataset




def build_prompt(example, tokenizer):
   messages = [
       {"role": "system", "content": SYSTEM_PROMPT},
       {"role": "user", "content": example['problem']}
   ]
   text = tokenizer.apply_chat_template(
       messages,
       tokenize=False,
       add_generation_prompt=True,
       enable_thinking=True,  # Setting enable_thinking=False disables thinking mode
   )
   return text




def make_conversation(example, tokenizer):
   return {
       "prompt": build_prompt(example, tokenizer),
       "answer": example["answer"],
       "options": example["options"],
       "solution": example["solution"],
       "key_len": example["key_len"],
       "correct_think": example["correct_think"]
   }




text_example = """
The format must be like: '<think> <Hard> Think: Okay, let's try to figure out this case. 
-> Recognize the patient is a 64-year-old man presenting with headache, nausea, and right-sided symptoms. 
-> Note that the headache began while rocking his grandson. 
-> Observe that the pain is localized around his right eye and upper forehead. 
-> Notice the patient reports difficulty seeing out of his right eye, attributing it to tearing. 
-> Recall the patient's past medical history includes hypertension. 
-> Remember that the patient is currently taking hydrochlorothiazide for hypertension. 
-> On examination, detect that the right pupil is minimally responsive to light. 
-> Palpate and find the globe is firm on the right side. 
-> Detect a right-sided carotid bruit on vascular exam. 
-> First, decide to think about what condition could explain all these symptoms together. 
-> Identify the key points as: location of headache, visual symptoms, firm globe, and carotid bruit. 
-> Consider that a carotid bruit suggests possible vascular pathology such as stenosis or turbulent flow. 
-> Think about the significance of a firm globe and abnormal pupillary response; suspect increased intraocular or intracranial pressure or direct effect on the optic nerve. 
-> Wait, notice that the symptoms are all on the right side, including the visual complaints. 
-> Ponder whether the difficulty seeing could be from papilledema or optic neuropathy. 
-> Remember that a firm globe is more suggestive of increased intraocular pressure rather than intracranial pressure. 
-> Consider the diagnosis of glaucoma, given the firm globe and visual changes. 
-> However, recall that the presence of carotid bruit and systemic symptoms like headache and nausea might indicate a different or additional problem. 
-> Think again: the combination of headache, visual changes, and a carotid bruit could indicate cerebrovascular events such as a stroke or transient ischemic attack (TIA). 
-> Next, reflect that a minimally responsive pupil might indicate involvement of cranial nerves, specifically the optic or oculomotor nerves. 
-> However, reaffirm that the finding of a firm globe is more consistent with glaucoma than central nervous system causes. 
-> Wait, reconsider the vascular findings in light of the carotid bruit; hypothesize that there may be a vascular etiology affecting ocular perfusion or drainage. 
-> Continue to weigh the evidence for glaucoma versus a vascular event. 
-> Consider whether the symptoms could be explained by an acute angle-closure glaucoma, especially given the acute onset, firm globe, and visual changes. 
-> Question whether the carotid bruit is merely a comorbidity or plays a direct role in the current presentation. 
-> Think about the need for urgent ophthalmologic evaluation to measure intraocular pressure and visualize the optic disc. 
-> Realize that missing acute angle-closure glaucoma could have vision-threatening consequences. 
-> Remember that vascular events such as stroke or TIA could also present acutely and require urgent brain imaging. 
-> Wait, consider that the combination of eye findings and carotid bruit could represent both ocular and vascular pathology simultaneously. 
-> Plan to urgently evaluate both intraocular pressure and carotid artery status with imaging and specialist consultation. 
-> Understand that prompt action is necessary to prevent permanent vision loss or brain injury.</think>
"""


def main():
   parser = argparse.ArgumentParser(description="Train a model using GRPO")
   parser.add_argument("--per_device_train_batch_size", type=int, default=1, help="Batch size per GPU")
   parser.add_argument("--data_path", type=str, required=True)
   parser.add_argument("--model_path", type=str, required=True)
   parser.add_argument("--output_dir", type=str, required=True)
   parser.add_argument("--use_lora", action="store_true")
   parser.add_argument("--lora_rank", type=int, default=16)
   parser.add_argument("--lora_alpha", type=int, default=32)
   parser.add_argument("--learning_rate", type=float, default=1e-5)
   parser.add_argument("--max_completion_length", type=int, default=1200)
   parser.add_argument("--num_generations", type=int, default=4)
   parser.add_argument("--max_prompt_length", type=int, default=1500)
   parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
   parser.add_argument("--train_epochs", type=int, default=3)
   parser.add_argument("--save_steps", type=int, default=10)
   parser.add_argument("--num_workers", type=int, default=4)
   parser.add_argument("--use_flash_attention", action="store_true")
   parser.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.8)
   parser.add_argument("--fast_scale", type=float, default=1.0)
   args = parser.parse_args()


   global SYSTEM_PROMPT
   SYSTEM_PROMPT = (
       "You are an expert assistant helping the user solve problems step by step. "
       "For every question, you must always strictly follow this response format:\n\n"
       "Step 1: Immediately after the <think> tag, output exactly one difficulty tag: either <Hard> or <Easy> (choose one based on your assessment).\n"
       "Step 2: Within <think> and </think>, you need to generate enough thinking steps each step should be divided by '->'"
       """
The format must be like: '<Hard> Okay, let's try to figure out this case. 
-> Recognize the patient is a 64-year-old man presenting with headache, nausea, and right-sided symptoms. 
-> Note that the headache began while rocking his grandson. 
-> Observe that the pain is localized around his right eye and upper forehead. 
-> Notice the patient reports difficulty seeing out of his right eye, attributing it to tearing. 
-> Recall the patient's past medical history includes hypertension. 
-> Remember that the patient is currently taking hydrochlorothiazide for hypertension. 
-> On examination, detect that the right pupil is minimally responsive to light. 
-> Palpate and find the globe is firm on the right side. 
-> Detect a right-sided carotid bruit on vascular exam. 
-> First, decide to think about what condition could explain all these symptoms together. 
-> Identify the key points as: location of headache, visual symptoms, firm globe, and carotid bruit. 
-> Consider that a carotid bruit suggests possible vascular pathology such as stenosis or turbulent flow. 
-> Think about the significance of a firm globe and abnormal pupillary response; suspect increased intraocular or intracranial pressure or direct effect on the optic nerve. 
-> Wait, notice that the symptoms are all on the right side, including the visual complaints. 
-> ...
"""
       "Step 3: After the </think> tag, generate your final answer inside <answer>...</answer> tags.\n\n"
   )




   print(f"Loading model from {args.model_path}")
   tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
  
   model = AutoModelForCausalLM.from_pretrained(
       args.model_path,
       torch_dtype="auto",
       attn_implementation="flash_attention_2" if args.use_flash_attention else None,
   )


   print(f"Loading dataset from {args.data_path}")
   train_dataset, test_dataset = load_json_dataset(args.data_path)
   print(f"Train dataset size: {len(train_dataset)}")
   print(f"Test dataset size: {len(test_dataset)}")
   make_conversation_with_tokenizer = partial(make_conversation, tokenizer=tokenizer)
   train_dataset = train_dataset.map(make_conversation_with_tokenizer)


   if args.use_lora:
       print(f"Applying LoRA with rank={args.lora_rank}, alpha={args.lora_alpha}")
       lora_config = LoraConfig(
           task_type="CAUSAL_LM",
           r=args.lora_rank,
           lora_alpha=args.lora_alpha,
           lora_dropout=0.05,
           target_modules=["q proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
       )
       model = get_peft_model(model, lora_config)
       model.print_trainable_parameters()


   training_args = GRPOConfig(
       ddp_find_unused_parameters=False,
       per_device_train_batch_size=args.per_device_train_batch_size,
       remove_unused_columns=False,
       gradient_accumulation_steps=args.gradient_accumulation_steps,
       num_train_epochs=args.train_epochs,
       bf16=True,
       max_completion_length=args.max_completion_length,
       max_prompt_length=args.max_prompt_length,
       num_generations=args.num_generations,
       report_to=["tensorboard"],
       logging_dir=f"{args.output_dir}/logs",
       logging_steps=1,
       push_to_hub=False,
       save_strategy="steps",
       save_steps=args.save_steps,
       save_total_limit=4,
       gradient_checkpointing=True,
       dataloader_num_workers=args.num_workers,
       dataloader_pin_memory=True,
       dataloader_prefetch_factor=2,
       output_dir=args.output_dir,
       #use_vllm=True,
       vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
       temperature=0.6,
       top_k=20,
       top_p=0.95,
       repetition_penalty=1.2
   )
   """
   special_tokens = {
       "additional_special_tokens": ["<Hard>", "<Easy>"]
   }
   tokenizer.add_special_tokens(special_tokens)
   model.resize_token_embeddings(len(tokenizer))
   """
   model.config.use_cache = False         # required for gradient checkpointing
   model.enable_input_require_grads()     # required for gradient checkpointing
   model.gradient_checkpointing_enable()  # enable gradient checkpointing
   trainer = GRPOLTrainer(
       model=model,
       processing_class=tokenizer,
       reward_funcs=reward_with_tokenizer(accuracy_reward, tokenizer),
       args=training_args,
       train_dataset=train_dataset
   )


   print(f"Starting training with {args.train_epochs} epochs")
   #trainer.train(resume_from_checkpoint=True)
   trainer.train()
   #trainer.train(resume_from_checkpoint="/home/azureuser/cloudfiles/code/Users/junda.wang/project/RL/checkpoint2/checkpoint-636")


   print(f"Saving final model to {args.output_dir}")
   trainer.save_model(args.output_dir)
   print("Training complete!")




if __name__ == "__main__":
   main()
