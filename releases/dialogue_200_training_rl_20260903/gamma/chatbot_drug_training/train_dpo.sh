export NCCL_P2P_DISABLE=1
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export CUDA_HOME="/usr/local/cuda-12.6"
export LD_LIBRARY_PATH="/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH"
export PATH="/usr/local/cuda-12.6/bin:$PATH"

CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 train_dpo.py \
  --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
  --peft_model_path /data/experiment_data/junda/drug/checkpoint-1097 \
  --data_path dpo_data/merged.jsonl \
  --bf16 True \
  --output_dir /data/experiment_data/junda/drug_dpo \
  --cache_dir /data/experiment_data/junda/cache/ \
  --model_max_length 6000 \
  --num_train_epochs 2 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --save_strategy "epoch" \
  --save_total_limit 5 \
  --learning_rate 2e-5 \
  --lr_scheduler_type "constant_with_warmup" \
  --tf32 True 
