#!/bin/bash
export CUDA_DEVICE_ORDER="PCI_BUS_ID" 
# 训练参数
export NCCL_P2P_DISABLE=1
DATA_PATH="/home/jwang/Project/rStar/data/MedQA/train_all.json"
MODEL_PATH="Qwen/Qwen3-8B"
OUTPUT_DIR="/data/experiment_data/junda/grpo_medmcqa"
export CUDA_HOME="/usr/local/cuda-12.2"
export LD_LIBRARY_PATH="/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH"
export PATH="/usr/local/cuda-12.2/bin:$PATH"
# 启动训练
CUDA_VISIBLE_DEVICES=0,1 torchrun --master_port 12347 --nproc_per_node=2 grpo_revise.py \
    --data_path $DATA_PATH \
    --model_path $MODEL_PATH \
    --output_dir $OUTPUT_DIR \
    --learning_rate 5e-6 \
    --train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --save_steps 500 \
    --max_completion_length 4000 \
    --num_generations 4 \
    --use_flash_attention \
    --use_lora \
    --lora_rank 8 \
    --lora_alpha 16
