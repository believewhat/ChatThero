from unsloth import FastLanguageModel
from transformers import AutoTokenizer
import torch
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/phi-4",       # 官方修复版
    max_seq_length = 6000,
    dtype = torch.bfloat16,
    load_in_4bit = False,               # 推荐 4bit 训练
)


from datasets import Dataset
import json

def load_conversations_as_whole(json_path):
    with open(json_path) as f:
        data = json.load(f)

    records = []
    for item in data:
        records.append({
            "conversations": item["conversation"]
        })
    return records

def formatting_prompts_func(examples):
    convos = examples["conversations"]
    texts = [
        tokenizer.apply_chat_template(
            convo,
            tokenize=False,
            add_generation_prompt=False
        )
        for convo in convos
    ]
    return { "text": texts }

records = load_conversations_as_whole("merged_conversations.json")
dataset = Dataset.from_list(records)

# 添加对话模板格式化
dataset = dataset.map(formatting_prompts_func, batched=True)

from trl import SFTTrainer
from transformers import TrainingArguments

model = FastLanguageModel.get_peft_model(
    model,
    r=64,
    target_modules=["q_proj", "v_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing=True,
    random_state=42,
    use_rslora=False,
)


trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=6000,
    packing=False,
    formatting_func=None,
    args = TrainingArguments(
        output_dir="/data/experiment_data/junda/drug_phi4",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        warmup_steps=5,
        learning_rate=2e-5,
        bf16=True,               
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        lr_scheduler_type="cosine",
        optim="paged_adamw_32bit",
        report_to="none",
    )
)
trainer.train()

model.save_pretrained("/data/experiment_data/junda/drug_phi4/phi4-finetuned-lora")
tokenizer.save_pretrained("/data/experiment_data/junda/drug_phi4/phi4-finetuned-lora")

