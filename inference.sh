#!/bin/bash

# 设置基础路径和环境
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$SCRIPT_DIR"

# 重要：确保没有手动设置 CUDA_VISIBLE_DEVICES
unset CUDA_VISIBLE_DEVICES

# 设置 CUDA 相关环境变量在程序启动前
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"

# 检查是否为快速demo模式（第一个参数）
DEMO_MODE=${1:-"false"}

# 设置默认分布式推理环境变量（如果未设置）
export RANK=${RANK:-0}
export WORLD_SIZE=${WORLD_SIZE:-1}
export MASTER_PORT=${MASTER_PORT:-29501}
export ADDR=${2:-"localhost"}

# 根据是否为demo模式设置GPU数量
if [ "$DEMO_MODE" = "demo" ] || [ "$DEMO_MODE" = "--demo" ]; then
    GPUS_PER_NODE=1
    echo "=== Demo 模式：使用 1 GPU 生成 8 张示例图片 ==="
else
    GPUS_PER_NODE=8
    echo "=== 完整推理模式：使用 8 GPUs 生成 50000 张图片用于FID计算 ==="
fi

# 分布式推理参数设置
run_args="--nproc_per_node $GPUS_PER_NODE \
          --master_addr $ADDR \
          --node_rank $RANK \
          --master_port $MASTER_PORT \
          --nnodes $WORLD_SIZE"

# 环境设置
PYTHON_BIN=${PYTHON_BIN:-python}
TORCHRUN_BIN=${TORCHRUN_BIN:-torchrun}
export PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-$PYTHON_BIN}"

# GPU 环境检查
echo "=== GPU 环境检查 ==="
echo "SLURM_GPUS_ON_NODE: $SLURM_GPUS_ON_NODE"
echo "SLURM_JOB_GPUS: $SLURM_JOB_GPUS"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
nvidia-smi || echo "nvidia-smi 不可用"
echo "=========================="

# 推理配置说明
echo "=== LightningDiT 推理配置 ==="
echo "模式: $([ "$DEMO_MODE" = "demo" ] || [ "$DEMO_MODE" = "--demo" ] && echo "Demo快速生成" || echo "完整FID评估")"
echo "主节点地址: $ADDR"
echo "节点数量: $WORLD_SIZE"
echo "当前节点排名: $RANK"
echo "每节点GPU数: $GPUS_PER_NODE"
echo "总GPU数: $((GPUS_PER_NODE*$WORLD_SIZE))"
echo "=========================="

# 简单的 Python GPU 测试
echo "=== Python GPU 测试 ==="
$PYTHON_BIN -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
else:
    print('No CUDA devices found')
" || echo "Python GPU 测试失败"
echo "=========================="

# 启动推理
if [ "$DEMO_MODE" = "demo" ] || [ "$DEMO_MODE" = "--demo" ]; then
    # Demo模式：生成8张示例图片
    echo "启动 Demo 推理：生成 8 张示例图片到 demo_images/ 目录"
    $PYTHON_BIN inference.py \
        --demo \
        --ckpt_path "${DEMO_CKPT_PATH:?Please set DEMO_CKPT_PATH to the demo checkpoint path}" \
        --data_path "${DATA_PATH:?Please set DATA_PATH to the latent dataset path}" \
        --model_type "LightningDiT-XL/1" \
        --image_size 512 \
        --num_classes 1000 \
        --attn_type "NlogNd_avg_rope_first" \
        --ffn_type "swiglu" \
        --rope_type "dynamic" \
        --kernel_fn "relu" \
        --use_qknorm false \
        --use_rmsnorm true \
        --in_chans 32 \
        --vae_model "vavae_f16d32" \
        --downsample_ratio 16 \
        --latent_norm true \
        --latent_multiplier 1.0
else
    # 完整模式：生成8张图片用于FID计算，配置与demo一致
    echo "启动完整推理：生成 8 张图片用于 FID 计算（配置与demo一致）"
    $TORCHRUN_BIN $run_args inference.py \
        --ckpt_path "${CKPT_PATH:?Please set CKPT_PATH to the inference checkpoint path}" \
        --data_path "${DATA_PATH:?Please set DATA_PATH to the latent dataset path}" \
        --model_type "LightningDiT-XL/1" \
        --image_size 512 \
        --num_classes 1000 \
        --attn_type "NlogNd_avg_rope_first" \
        --ffn_type "swiglu" \
        --kernel_fn "relu" \
        --use_qknorm false \
        --rope_type "dynamic" \
        --use_rmsnorm true \
        --in_chans 32 \
        --vae_model "vavae_f16d32" \
        --downsample_ratio 16 \
        --latent_norm true \
        --latent_multiplier 1.0 \
        --fid_reference_file "VIRTUAL_imagenet512.npz" \
        --fid_num 5000 \
        --sample_folder_name "NlogNd_avg_rope_first"

echo "推理完成！"
fi
