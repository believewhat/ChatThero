#!/bin/bash

input_dir="/mnt/nfs_home/jwang/Project/chatbot_drug/profile_outputs"
output_dir="./conversations"
batch_size=64
mkdir -p "$output_dir"

# 获取所有 JSON 文件列表
mapfile -t all_files < <(find "$input_dir" -name "*.json")
total_files=${#all_files[@]}

# 分批次运行，每个 batch 并行执行
for ((i = 0; i < total_files; i += batch_size)); do
    echo "Processing batch $((i / batch_size + 1))..."

    for ((j = i; j < i + batch_size && j < total_files; j++)); do
        input_file="${all_files[j]}"
        filename=$(basename "$input_file" .json)  # 去掉 .json 后缀
        output_file="${output_dir}/conversation_${filename}.txt"
        
        if [ -f "$output_file" ]; then
            echo "  → Skipping (already exists): $output_file"
            continue
        fi

        echo "  → Launching: $input_file"
        python3 generate_conversation.py "$input_file" &
    done

    wait  # 等待本 batch 的所有进程执行完成
    echo "Batch $((i / batch_size + 1)) finished."
done

echo "All batches completed!"
