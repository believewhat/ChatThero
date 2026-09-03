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
from trl import GRPOConfig, GRPOTrainer

# Filter out specific warnings
warnings.filterwarnings("ignore", message="equations is deprecated, as it handled by the parser now")

IGNORE_TOKEN_ID = -100

"""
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
"""
def load_json_dataset(file_path, train_ratio=1.0):
    # 按行读取 JSON Lines
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))

    df = pd.DataFrame(data)
    train_size = int(len(df) * train_ratio)
    train_df = df[:train_size]
    test_df = df[train_size:]
    train_dataset = Dataset.from_pandas(train_df)
    test_dataset = Dataset.from_pandas(test_df)
    return train_dataset, test_dataset

"""
def build_prompt(example):
    question = example["problem"]
    options = example["options"]
    prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
    prompt += f"<|im_start|>user\n{question}\n"
    prompt += "<|im_end|>\n<|im_start|>assistant\n"
    return prompt
"""
def build_prompt(example):
    question = example["question"]
    options = {
        "A": example["opa"],
        "B": example["opb"],
        "C": example["opc"],
        "D": example["opd"],
    }
    option_text = "\n".join([f"{k}: {v}" for k, v in options.items()])
    prompt = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
    prompt += f"<|im_start|>user\n{question}\n{option_text}\n<|im_end|>\n<|im_start|>assistant\n"
    return prompt


def make_conversation(example):
    options = {
        "A": example["opa"],
        "B": example["opb"],
        "C": example["opc"],
        "D": example["opd"],
    }
    correct_letter = ["A", "B", "C", "D"][int(example["cop"])-1]
    return {
        "prompt": build_prompt(example),
        "answer": correct_letter,               # 修复：由 cop 映射为 "A"/"B"/"C"/"D"
        "options": options,
        "solution": example.get("exp", "")      # 用 exp 字段作为 solution
    }


def get_choice(answer: str, options: dict):
    highest_score = -1
    highest_option = None
    for char, opt in options.items():
        option = char + ": " + opt
        score = max(fuzz.ratio(answer, option), fuzz.ratio(answer, char), fuzz.ratio(answer, opt))
        if score > highest_score:
            highest_score = score
            highest_option = char
    return highest_option


def format_reward(completions, **kwargs):
    pattern = r"^<think>.*?</think>\s*<answer>.*?</answer>$"
    completion_contents = [completion for completion in completions]
    matches = [re.match(pattern, content, re.DOTALL) for content in completion_contents]
    rewards_list = [1.0 if match else 0.0 for match in matches]
    avg_reward = sum(rewards_list) / len(rewards_list) if rewards_list else 0
    print(f"Format Reward: {avg_reward:.4f}")
    return rewards_list


def accuracy_reward(completions, **kwargs):
    solutions = kwargs['answer']
    options_list = kwargs['options']
    completion_contents = [completion for completion in completions]
    rewards = []
    for content, gold_answer, options in zip(completion_contents, solutions, options_list):
        pattern = r'<answer>(.*?)</answer>'
        match = re.search(pattern, content, re.DOTALL)
        if match:
            parsed_answer = match.group(1).strip()
            pred_answer = get_choice(parsed_answer, options)
            rewards.append(1.0 if gold_answer == pred_answer else 0.0)
        else:
            rewards.append(0.0)
    avg_reward = sum(rewards) / len(rewards) if rewards else 0
    print(f"Accuracy Reward: {avg_reward:.4f}")
    return rewards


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
    parser.add_argument("--max_prompt_length", type=int, default=512)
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
        "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. "
        "The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. "
        "The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively."
    )

    print(f"Loading dataset from {args.data_path}")
    train_dataset, test_dataset = load_json_dataset(args.data_path)
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    train_dataset = train_dataset.map(make_conversation)

    print(f"Loading model from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype="auto",
        attn_implementation="flash_attention_2" if args.use_flash_attention else None,
    )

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
        #use_vllm=True,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
    )
    model.config.use_cache = False         # required for gradient checkpointing
    model.enable_input_require_grads()     # required for gradient checkpointing
    model.gradient_checkpointing_enable()  # enable gradient checkpointing
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[format_reward, accuracy_reward],
        args=training_args,
        train_dataset=train_dataset
    )

    print(f"Starting training with {args.train_epochs} epochs")
    trainer.train(resume_from_checkpoint=True)

    print(f"Saving final model to {args.output_dir}")
    trainer.save_model(args.output_dir)
    print("Training complete!")


if __name__ == "__main__":
    main()
