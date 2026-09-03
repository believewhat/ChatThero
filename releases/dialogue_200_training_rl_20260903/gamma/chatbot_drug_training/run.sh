#!/bin/bash

export NCCL_P2P_DISABLE=1
export CUDA_DEVICE_ORDER="PCI_BUS_ID"

# Define dataset and output base directories
DATASET_BASE_DIR="/home/jwang/Project/doctorrobot/BackdoorRAG/datasets"
OUTPUT_BASE_DIR="/data/experiment_data/junda/Backdoor_phi4_ft"
LOG_DIR="./log_phi4"
export CUDA_HOME="/usr/local/cuda-12.6"
export LD_LIBRARY_PATH="/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH"
export PATH="/usr/local/cuda-12.6/bin:$PATH"
# Ensure log directory exists
CUDA_VISIBLE_DEVICES=1,2 torchrun --master_port=12347 --nproc_per_node=2 train.py \
            --resume_from_checkpoint False \
            --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
            --bf16 True \
            --data_path  merged_conversations.json\
            --output_dir /data/experiment_data/junda/drug \
            --cache_dir /data/experiment_data/junda/cache/ \
            --model_max_length 4000 \
            --use_flash_attn True \
            --low_rank_training True \
            --num_train_epochs 2 \
            --per_device_train_batch_size 1 \
            --gradient_accumulation_steps 8 \
            --save_strategy "epoch" \
            --save_total_limit 5 \
            --learning_rate 2e-5 \
            --weight_decay 0.0 \
            --warmup_steps 20 \
            --lr_scheduler_type "constant_with_warmup" \
            --logging_steps 1 \
            --deepspeed "ds_configs/stage2.json" \
            --tf32 True 