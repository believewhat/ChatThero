#!/bin/bash
#conda activate /home/sunjae/anaconda3/envs/unsloth/
export NCCL_P2P_DISABLE=1
export CUDA_DEVICE_ORDER="PCI_BUS_ID"

# Define dataset and output base directories
DATASET_BASE_DIR="/home/jwang/Project/doctorrobot/BackdoorRAG/datasets"
OUTPUT_BASE_DIR="/data/experiment_data/junda/Backdoor_phi4_ft"
LOG_DIR="./log_phi4"

export LD_LIBRARY_PATH="/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH"
export CUDA_HOME="/usr/local/cuda-12.6"

export PATH="/usr/local/cuda-12.6/bin:$PATH"


CUDA_VISIBLE_DEVICES=3 python train_unsloth.py 