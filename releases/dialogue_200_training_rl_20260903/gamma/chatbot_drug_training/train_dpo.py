from dataclasses import dataclass, field
from typing import Optional, Dict
import transformers
from transformers import HfArgumentParser
from trl import DPOTrainer, DPOConfig
from datasets import load_dataset
from peft import PeftModel
import torch

DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_UNK_TOKEN = "<unk>"

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="/data/experiment_data/junda/drug/checkpoint-1097")
    peft_model_path: Optional[str] = field(default="/data/experiment_data/junda/drug/checkpoint-1097")

@dataclass
class DPODataArguments:
    data_path: str = field(metadata={"help": "Path to DPO .jsonl file with prompt, chosen, rejected."})

@dataclass
class DPOConfigArguments(DPOConfig):
    model_max_length: int = field(default=5000)
    cache_dir: Optional[str] = field(default=None)
    bf16: bool = field(default=True)
    fp16: bool = field(default=False)
    output_dir: str = field(default="/data/experiment_data/junda/drug_dpo/")

def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg

def train():
    parser = HfArgumentParser((ModelArguments, DPODataArguments, DPOConfigArguments))
    model_args, data_args, dpo_cfg_args = parser.parse_args_into_dataclasses()

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        padding_side="right",
        model_max_length=dpo_cfg_args.model_max_length,
        use_fast=True,
    )

    special_tokens_dict = dict()
    if tokenizer.pad_token is None:
        special_tokens_dict["pad_token"] = DEFAULT_PAD_TOKEN
    if tokenizer.eos_token is None:
        special_tokens_dict["eos_token"] = DEFAULT_EOS_TOKEN
    if tokenizer.bos_token is None:
        special_tokens_dict["bos_token"] = DEFAULT_BOS_TOKEN
    if tokenizer.unk_token is None:
        special_tokens_dict["unk_token"] = DEFAULT_UNK_TOKEN

    config = transformers.AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=dpo_cfg_args.cache_dir,
    )

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        cache_dir=dpo_cfg_args.cache_dir,
        torch_dtype=torch.bfloat16
    )

    smart_tokenizer_and_embedding_resize(
        special_tokens_dict=special_tokens_dict,
        tokenizer=tokenizer,
        model=model,
    )

    model = PeftModel.from_pretrained(model, model_args.peft_model_path)
    model.config.use_cache = False         # required for gradient checkpointing
    model.enable_input_require_grads()     # required for gradient checkpointing
    model.gradient_checkpointing_enable()  # enable gradient checkpointing
    #model = model.merge_and_unload()

    # Ensure all parameters remain trainable after merge
    """
    for name, param in model.named_parameters():
        param.requires_grad = True
    """
    dataset = load_dataset("json", data_files=data_args.data_path, split="train")

    import warnings

    # Suppress Trainer.tokenizer deprecation warning
    warnings.filterwarnings("ignore")

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_cfg_args,
        train_dataset=dataset,
        tokenizer=tokenizer  # required for DPO dataset processing
    
    )

    trainer.train()
    trainer.save_model(dpo_cfg_args.output_dir)
    tokenizer.save_pretrained(dpo_cfg_args.output_dir)

if __name__ == "__main__":
    train()
