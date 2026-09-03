#!/bin/bash

# 设置输入输出目录
INPUT_DIR="debate_conv_dpo_pre"
OUTPUT_DIR="dpo_data"
SCRIPT="dpo_generate.py"  # ← 改成你的 Python 文件名

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 获取所有输入文件
mapfile -t files < <(find "$INPUT_DIR" -type f -name "*.json" | sort)
total_files=${#files[@]}
batch_size=10

echo "📂 Found $total_files files. Processing in batches of $batch_size..."

for ((i=0; i<total_files; i+=batch_size)); do
    echo "🚀 Starting batch $((i / batch_size + 1))"

    for ((j=0; j<batch_size && (i+j)<total_files; j++)); do
        input_file="${files[i+j]}"
        filename=$(basename "$input_file")
        output_file="$OUTPUT_DIR/$filename"

        echo "  → Processing $filename"
        python3 "$SCRIPT" \
            --input_json_path "$input_file" \
            --output_jsonl_path "$output_file" &
    done

    wait  # 等待当前批次所有任务完成
    echo "✅ Batch $((i / batch_size + 1)) finished."
done

echo "🎉 All batches completed!"
