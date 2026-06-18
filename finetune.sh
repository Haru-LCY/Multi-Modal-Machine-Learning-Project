#!/bin/bash

# 设置基础路径和环境
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$SCRIPT_DIR"

# 设置缓存目录；如需使用集群共享缓存，可在提交前设置 CACHE_ROOT
CACHE_ROOT=${CACHE_ROOT:-"$SCRIPT_DIR/.cache"}
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/torch/inductor}"
export TORCH_COMPILE_DEBUG=0
export MPLCONFIGDIR="${MPLCONFIGDIR:-$CACHE_ROOT/matplotlib}"

# 重要：确保没有手动设置 CUDA_VISIBLE_DEVICES
# unset CUDA_VISIBLE_DEVICES


# 设置 CUDA 相关环境变量在程序启动前
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"

# 设置默认分布式训练环境变量（如果未设置）
export RANK=${SLURM_PROCID:-${RANK:-0}} 
export WORLD_SIZE=${WORLD_SIZE:-3}
export MASTER_PORT=${MASTER_PORT:-29500}

# 获取主节点地址，如果没有提供参数则使用localhost
export ADDR=${1:-"localhost"}

# 分布式训练参数设置
run_args="--nproc_per_node 8 \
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

# 微调配置说明
echo "=== LightningDiT 微调配置 ==="
echo "主节点地址: $ADDR"
echo "节点数量: $WORLD_SIZE"
echo "当前节点排名: $RANK"
echo "每节点GPU数: 8"
echo "总GPU数: $((8*$WORLD_SIZE))"
echo "SLURM GPU 分配: $SLURM_GPUS_ON_NODE"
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

# 启动微调 - 使用命令行参数控制
# 微调参数说明:
# - 使用更小的学习率 (0.00005 vs 0.0002)
# - 使用更少的训练步数 (20000 vs 100000)
# - 使用更小的批次大小和梯度累积
# - 更频繁的检查点保存
# - 从预训练检查点开始微调
# 
# 重要参数区别说明:
# 
# --ckpt_path: 【微调预训练模型】
#   - 仅加载模型权重(model + ema)
#   - 不加载优化器状态，训练从步数0开始
#   - 适用场景: 使用预训练模型开始新的微调任务
#   - 示例: 使用ImageNet预训练权重在新数据集上微调
# 
# --load_checkpoint: 【继续中断的训练】
#   - 加载完整训练状态(model + ema + optimizer + train_steps)
#   - 从中断的步数继续训练
#   - 适用场景: 训练中断后恢复，或从特定检查点继续训练
#   - 示例: --load_checkpoint "output/finetune_test/checkpoints/0010000.pt"
# 
# --resume: 【自动恢复最新训练】
#   - 自动查找并加载最新的检查点
#   - 等同于 --load_checkpoint 但自动选择最新文件
#   - 适用场景: 训练意外中断后快速恢复
# 
# 使用建议:
# 1. 首次微调: 使用 --ckpt_path 指定预训练模型
# 2. 继续训练: 使用 --load_checkpoint 或 --resume
# 3. 不要同时使用 --ckpt_path 和 --load_checkpoint
# 4. 不要同时使用 --resume 和 --load_checkpoint
# 
# 继续训练设置:
# 选项1: --resume
#   - 自动从最新的检查点继续训练
#   - 适合意外中断后恢复训练
#
# 选项2: --load_checkpoint <checkpoint_path>
#   - 从指定的检查点继续训练
#   - 适合从特定步数继续训练
#   - 示例: --load_checkpoint "output/finetune_test/checkpoints/0010000.pt"
#
# 注意: --resume 和 --load_checkpoint 不要同时使用
$TORCHRUN_BIN $run_args train.py \
    --data_path "${DATA_PATH:?Please set DATA_PATH to the training latent dataset path}" \
    --output_dir "output" \
    --exp_name "test" \
    --model_type "LightningDiT-XL/1" \
    --global_batch_size 1024 \
    --learning_rate 0.0002 \
    --max_steps 80000 \
    --log_every 100 \
    --ckpt_every 2000 \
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
    --use_cosine_loss true \
    --use_lognorm true \
    --cfg_scale 6.7 \
    --num_sampling_steps 250 \
    --use_gradient_checkpointing \
    --num_workers 8 \
    --accumulate_grad_batches 1 \
    --topk_ratio 0.5 \
    --resume true
    # --ckpt_path "output/pretrain_512_2nodes_1024/checkpoints/0080000.pt" \

    # --load_checkpoint "output/finetune_test/checkpoints/0020000.pt"
    # --ckpt_path "${PRETRAINED_CKPT_PATH}" \
    # --resume true
    #--ckpt_path "output/pretrain_512_2nodes_1024/checkpoints/0080000.pt" \
   
