"""
Training Codes of LightningDiT together with VA-VAE.
It envolves advanced training methods, sampling methods, 
architecture design methods, computation methods. We achieve
state-of-the-art FID 1.35 on ImageNet 256x256.

by Maple (Jingfeng Yao) from HUST-VL
"""

import torch
import torch.distributed as dist
import torch.backends.cuda
import torch.backends.cudnn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from models.helper import infer_latent_shape

import math
import yaml
import json
import numpy as np
import logging
import os
import argparse
from time import time
from glob import glob
from copy import deepcopy
from collections import OrderedDict
from PIL import Image
from tqdm import tqdm

from diffusers.models import AutoencoderKL
from models.lightningdit import LightningDiT_models
from transport import create_transport, Sampler
from accelerate import Accelerator
from datasets.img_latent_dataset import ImgLatentDataset

def switch_model_kernel_function(model, new_kernel_fn, rank=0):
    """
    在训练过程中动态切换模型的核函数。
    """
    # 递归获取真实的模型对象，处理多层包装
    actual_model = model
    while hasattr(actual_model, 'module'):
        actual_model = actual_model.module
    
    # 更新所有transformer块中的核函数
    for block in actual_model.blocks:
        if hasattr(block, 'attn') and hasattr(block.attn, 'kernel_fn'):
            block.attn.kernel_fn = new_kernel_fn
            if rank == 0:
                print(f"核函数已切换为: {new_kernel_fn}")
    
    return model

def switch_model_attention_type(model, new_attn_type, rank=0):
    """
    在训练过程中动态切换模型的注意力类型。
    """
    # 递归获取真实的模型对象，处理多层包装
    actual_model = model
    while hasattr(actual_model, 'module'):
        actual_model = actual_model.module
    
    # 更新所有transformer块中的注意力类型
    for block in actual_model.blocks:
        if hasattr(block, 'attn'):
            # Performer相关删除，只保留类型切换
            block.attn.attn_type = new_attn_type
            if rank == 0:
                print(f"注意力类型已切换为: {new_attn_type}")
    
    return model

def do_train(train_config, accelerator):
    """
    Trains a LightningDiT.
    """
    # Setup accelerator:
    device = accelerator.device

    # Setup an experiment folder:
    if accelerator.is_main_process:
        os.makedirs(train_config['train']['output_dir'], exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_index = len(glob(f"{train_config['train']['output_dir']}/*"))
        model_string_name = train_config['model']['model_type'].replace("/", "-")
        if train_config['train']['exp_name'] is None:
            exp_name = f'{experiment_index:03d}-{model_string_name}'
        else:
            exp_name = train_config['train']['exp_name']
        experiment_dir = f"{train_config['train']['output_dir']}/{exp_name}"  # Create an experiment folder
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
        tensorboard_dir_log = f"tensorboard_logs/{exp_name}"
        os.makedirs(tensorboard_dir_log, exist_ok=True)
        writer = SummaryWriter(log_dir=tensorboard_dir_log)

        # add configs to tensorboard
        config_str=json.dumps(train_config, indent=4)
        writer.add_text('training configs', config_str, global_step=0)
    
    # 确保所有进程使用相同的checkpoint_dir路径
    if train_config['train']['exp_name'] is None:
        experiment_index = len(glob(f"{train_config['train']['output_dir']}/*"))
        model_string_name = train_config['model']['model_type'].replace("/", "-")
        exp_name = f'{experiment_index:03d}-{model_string_name}'
    else:
        exp_name = train_config['train']['exp_name']
    
    checkpoint_dir = f"{train_config['train']['output_dir']}/{exp_name}/checkpoints"

    # get rank
    rank = accelerator.local_process_index

    # 获取梯度累积配置
    # 梯度累积用于在有限GPU内存下模拟更大的批次大小
    # 例如: 如果设置accumulate_grad_batches=4，实际的有效批次大小 = global_batch_size * 4
    # 这样可以在不增加GPU内存使用的情况下，获得更大批次训练的效果
    accumulate_grad_batches = train_config['train'].get('accumulate_grad_batches', 1)
    
    # 从配置文件获取梯度检查点设置，如果没有则使用默认值
    use_checkpoint = train_config['train'].get('use_checkpoint', True)

    # 微调配置
    fine_tune_enabled = train_config.get('fine_tune', {}).get('enabled', False)
    if fine_tune_enabled:
        switch_step = train_config['fine_tune']['switch_step']
        initial_attn_type = train_config['fine_tune']['initial_attn_type']
        target_attn_type = train_config['fine_tune']['target_attn_type']
        
        # 如果启用微调，则使用初始注意力类型覆盖模型的attn_type
        train_config['model']['attn_type'] = initial_attn_type
        
        if accelerator.is_main_process:
            logger.info(f"微调已启用: 将在第{switch_step}步从'{initial_attn_type}'切换到'{target_attn_type}'")

    # Create model:
    if 'downsample_ratio' in train_config['vae']:
        downsample_ratio = train_config['vae']['downsample_ratio']
    else:
        downsample_ratio = 16
    assert train_config['data']['image_size'] % downsample_ratio == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = train_config['data']['image_size'] // downsample_ratio
    
    # Only calculate latent dimensions for NlogNd attention
    attn_type = train_config['model']['attn_type']
    if attn_type in ["NlogNd_avg", "NlogNd_dynamic", "NlogNd_avg_rope_first", "NlogNd_dynamic_rope_first", "NlogNd_avg_Compress_Ratio", "NlogNd_dynamic_Compress_Ratio"]:
        latent_H, latent_W, seq_len, _ = infer_latent_shape(train_config)
    else:
        latent_H = None
        latent_W = None
        seq_len = None
    
    # Prepare model kwargs
    model_kwargs = {
        'input_size': latent_size,
        'latent_H': latent_H,
        'latent_W': latent_W,
        'seq_len': seq_len,
        'num_classes': train_config['data']['num_classes'],
        'use_qknorm': train_config['model']['use_qknorm'],
        'use_rmsnorm': train_config['model']['use_rmsnorm'] if 'use_rmsnorm' in train_config['model'] else False,
        'wo_shift': train_config['model']['wo_shift'] if 'wo_shift' in train_config['model'] else False,
        'in_channels': train_config['model']['in_chans'] if 'in_chans' in train_config['model'] else 4,
        'use_checkpoint': train_config['model']['use_checkpoint'] if 'use_checkpoint' in train_config['model'] else False,
        'attn_type': train_config['model']['attn_type'],
        'ffn_type': train_config['model']['ffn_type'],
        'mlp_acts': train_config['model']['mlp_acts'],
        'rope_type': train_config['model']['rope_type'] if 'rope_type' in train_config['model'] else "dynamic",
        'topk_ratio': train_config['model']['topk_ratio'] if 'topk_ratio' in train_config['model'] else 0.5,
        'compress_ratio': train_config['model']['compress_ratio'] if 'compress_ratio' in train_config['model'] else 0.625,
    }
    
    # Only add kernel_fn for linear attention
    if attn_type == "linear":
        model_kwargs['kernel_fn'] = train_config['model']['kernel_fn']
    
    model = LightningDiT_models[train_config['model']['model_type']](**model_kwargs)

    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training

    # load pretrained model
    if 'ckpt' in train_config['train'] and train_config['train']['ckpt'] is not None:
        checkpoint = torch.load(train_config['train']['ckpt'], map_location=lambda storage, loc: storage)
        # remove the prefix 'module.' from the keys
        checkpoint['model'] = {k.replace('module.', ''): v for k, v in checkpoint['model'].items()}
        model = load_weights_with_shape_check(model, checkpoint, rank=rank)
        ema = load_weights_with_shape_check(ema, checkpoint, rank=rank)
        if accelerator.is_main_process:
            logger.info(f"Loaded pretrained model from {train_config['train']['ckpt']}")
    elif 'weight_init' in train_config['train']:
        checkpoint = torch.load(train_config['train']['weight_init'], map_location=lambda storage, loc: storage)
        # remove the prefix 'module.' from the keys
        checkpoint['model'] = {k.replace('module.', ''): v for k, v in checkpoint['model'].items()}
        model = load_weights_with_shape_check(model, checkpoint, rank=rank)
        ema = load_weights_with_shape_check(ema, checkpoint, rank=rank)
        if accelerator.is_main_process:
            logger.info(f"Loaded pretrained model from {train_config['train']['weight_init']}")
    requires_grad(ema, False)
    
    model = DDP(model.to(device), device_ids=[rank])
    transport = create_transport(
        train_config['transport']['path_type'],
        train_config['transport']['prediction'],
        train_config['transport']['loss_weight'],
        train_config['transport']['train_eps'],
        train_config['transport']['sample_eps'],
        use_cosine_loss = train_config['transport']['use_cosine_loss'] if 'use_cosine_loss' in train_config['transport'] else False,
        use_lognorm = train_config['transport']['use_lognorm'] if 'use_lognorm' in train_config['transport'] else False,
    )  # default: velocity; 
    
    # 创建优化器
    opt = torch.optim.AdamW(model.parameters(), lr=train_config['optimizer']['lr'], weight_decay=0, betas=(0.9, train_config['optimizer']['beta2']))
    
    # Setup data
    dataset = ImgLatentDataset(
        data_dir=train_config['data']['data_path'],
        latent_norm=train_config['data']['latent_norm'] if 'latent_norm' in train_config['data'] else False,
        latent_multiplier=train_config['data']['latent_multiplier'] if 'latent_multiplier' in train_config['data'] else 0.18215,
    )
    batch_size_per_gpu = int(np.round(train_config['train']['global_batch_size'] / accelerator.num_processes))
    global_batch_size = batch_size_per_gpu * accelerator.num_processes
    loader = DataLoader(
        dataset,
        batch_size=batch_size_per_gpu,
        shuffle=True,
        num_workers=train_config['data']['num_workers'],
        pin_memory=True,
        drop_last=True
    )
    
    if accelerator.is_main_process:
        logger.info(f"LightningDiT Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        logger.info(f"Optimizer: AdamW, lr={train_config['optimizer']['lr']}, beta2={train_config['optimizer']['beta2']}")
        logger.info(f'Use lognorm sampling: {train_config["transport"]["use_lognorm"]}')
        logger.info(f'Use cosine loss: {train_config["transport"]["use_cosine_loss"]}')
        logger.info(f'Gradient accumulation steps: {accumulate_grad_batches}')
        logger.info(f'Using rope type: {model_kwargs["rope_type"]}')
        logger.info(f'Use gradient checkpointing: {use_checkpoint}')
        if accumulate_grad_batches > 1:
            effective_batch_size = train_config['train']['global_batch_size'] * accumulate_grad_batches
            logger.info(f'Effective batch size: {effective_batch_size} (global_batch_size={train_config["train"]["global_batch_size"]} × accumulate_grad_batches={accumulate_grad_batches})')
            logger.info(f'Batch size per GPU: {batch_size_per_gpu}, Micro-batch size per GPU: {batch_size_per_gpu}, Gradient accumulation: {accumulate_grad_batches}x')
        else:
            logger.info(f'No gradient accumulation (accumulate_grad_batches=1)')
        
        logger.info(f"Dataset contains {len(dataset):,} images {train_config['data']['data_path']}")
        logger.info(f"Batch size {batch_size_per_gpu} per gpu, with {global_batch_size} global batch size")
        if attn_type in ["NlogNd_dynamic", "NlogNd_dynamic_rope_first", "NlogNd_dynamic_Compress_Ratio"]:
            logger.info(f"topk ratio: {model_kwargs['topk_ratio']}")
            
        if attn_type in ["NlogNd_avg_Compress_Ratio","NlogNd_dynamic_Compress_Ratio"]:
            logger.info(f"compress ratio: {model_kwargs['compress_ratio']}")
        logger.info(f"Learning rate: {train_config['optimizer']['lr']}")
        logger.info(f"Batch size per GPU: {batch_size_per_gpu}")
        logger.info(f"Global batch size: {global_batch_size}")
    
    if 'valid_path' in train_config['data']:
        valid_dataset = ImgLatentDataset(
            data_dir=train_config['data']['valid_path'],
            latent_norm=train_config['data']['latent_norm'] if 'latent_norm' in train_config['data'] else False,
            latent_multiplier=train_config['data']['latent_multiplier'] if 'latent_multiplier' in train_config['data'] else 0.18215,
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=batch_size_per_gpu,
            shuffle=True,
            num_workers=train_config['data']['num_workers'],
            pin_memory=True,
            drop_last=True
        )
        if accelerator.is_main_process:
            logger.info(f"Validation Dataset contains {len(valid_dataset):,} images {train_config['data']['valid_path']}")

    # Prepare models for training:
    update_ema(ema, model.module, decay=0)  # Ensure EMA is initialized with synced weights
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode
    
    train_config['train']['resume'] = train_config['train']['resume'] if 'resume' in train_config['train'] else False

    # 初始化 train_steps 变量
    train_steps = 0
    attention_switched = False  # 跟踪注意力类型是否已切换

    # 新增: 加载指定的检查点并继续训练
    # 重要区别说明:
    # - load_checkpoint: 加载完整的训练状态(模型权重+优化器状态+训练步数)并继续训练
    #   用途: 从某个训练中断点恢复训练，保持训练的连续性
    #   加载内容: model, ema, optimizer, train_steps, attention_switched等完整训练状态
    #   示例: 训练到10000步时中断，使用此选项从10000步继续训练到20000步
    #
    # - ckpt_path: 仅加载预训练模型权重(model和ema)，不加载优化器状态
    #   用途: 微调预训练模型，从预训练权重开始新的训练过程
    #   加载内容: 只有model和ema的权重，train_steps从0开始
    #   示例: 使用ImageNet预训练权重开始在新数据集上微调
    if 'load_checkpoint' in train_config['train'] and train_config['train']['load_checkpoint'] is not None:
        load_ckpt_path = train_config['train']['load_checkpoint']
        if os.path.exists(load_ckpt_path):
            if accelerator.is_main_process:
                logger.info(f"正在从指定检查点加载: {load_ckpt_path}")
            
            checkpoint = torch.load(load_ckpt_path, map_location=lambda storage, loc: storage)
            model.load_state_dict(checkpoint['model'])
            opt.load_state_dict(checkpoint['opt'])
            ema.load_state_dict(checkpoint['ema'])
            
            # 从检查点文件名或检查点内容中提取训练步数
            if 'train_steps' in checkpoint:
                train_steps = checkpoint['train_steps']
            else:
                # 尝试从文件名中提取步数 (例如: 0010000.pt -> 10000)
                try:
                    train_steps = int(os.path.basename(load_ckpt_path).split('.')[0])
                except:
                    train_steps = 0
                    if accelerator.is_main_process:
                        logger.warning("无法从检查点中提取训练步数，从步数0开始")
            
            # 恢复微调状态
            if 'attention_switched' in checkpoint:
                attention_switched = checkpoint['attention_switched']
            
            if accelerator.is_main_process:
                logger.info(f"成功加载检查点: {load_ckpt_path}")
                logger.info(f"继续训练从步数: {train_steps}")
                if attention_switched:
                    logger.info(f"注意力类型已切换状态: {attention_switched}")
        else:
            if accelerator.is_main_process:
                logger.error(f"指定的检查点文件不存在: {load_ckpt_path}")
                logger.info("将从头开始训练")
    
    # 原有的 resume 逻辑
    elif train_config['train']['resume']:
        # check if the checkpoint exists
        checkpoint_files = glob(f"{checkpoint_dir}/*.pt")
        if checkpoint_files:
            # 正确的排序方式（按step数字）
            checkpoint_files.sort(key=lambda x: int(os.path.basename(x).split('.')[0]))
            latest_checkpoint = checkpoint_files[-1]
            
            if accelerator.is_main_process:
                logger.info(f"找到检查点文件: {checkpoint_files}")
                logger.info(f"正在加载最新检查点: {latest_checkpoint}")
            
            checkpoint = torch.load(latest_checkpoint, map_location=lambda storage, loc: storage)
            model.load_state_dict(checkpoint['model'])
            # opt.load_state_dict(checkpoint['opt'])
            ema.load_state_dict(checkpoint['ema'])
            train_steps = int(latest_checkpoint.split('/')[-1].split('.')[0])
            # 从检查点恢复微调状态
            if 'attention_switched' in checkpoint:
                attention_switched = checkpoint['attention_switched']
            if accelerator.is_main_process:
                logger.info(f"Resuming training from checkpoint: {latest_checkpoint}")
                logger.info(f"恢复训练步数: {train_steps}")
        else:
            if accelerator.is_main_process:
                logger.info(f"在目录 {checkpoint_dir} 中未找到检查点文件")
                logger.info("No checkpoint found. Starting training from scratch.")
    
    model, opt, loader = accelerator.prepare(model, opt, loader)

    # 用于监控/日志记录的变量:
    log_steps = 0
    running_loss = 0
    start_time = time()
    accumulation_step = 0  # 梯度累积计数器，用于跟踪当前累积了多少个micro-batch
    
    if accelerator.is_main_process:
        logger.info(f"Using checkpointing: {use_checkpoint}")
        logger.info(f"=== 训练配置总结 ===")
        logger.info(f"总GPU数: {accelerator.num_processes}")
        logger.info(f"每GPU批次大小: {batch_size_per_gpu}")
        logger.info(f"全局批次大小: {train_config['train']['global_batch_size']}")
        logger.info(f"梯度累积步数: {accumulate_grad_batches}")
        if accumulate_grad_batches > 1:
            effective_batch_size = train_config['train']['global_batch_size'] * accumulate_grad_batches
            logger.info(f"有效批次大小: {effective_batch_size}")
            logger.info(f"实际每次参数更新处理的样本数: {effective_batch_size}")
        logger.info(f"====================")

    while True:
        for x, y in loader:
            # 微调: 在指定步数切换注意力类型
            if fine_tune_enabled and train_steps == switch_step and not attention_switched:
                if accelerator.is_main_process:
                    logger.info(f"在第{train_steps}步将注意力类型从'{initial_attn_type}'切换到'{target_attn_type}'")
                model = switch_model_attention_type(model, target_attn_type, rank)
                ema = switch_model_attention_type(ema, target_attn_type, rank)
                attention_switched = True
                
            if accelerator.mixed_precision == 'no':
                x = x.to(device, dtype=torch.float32)
                y = y
            else:
                x = x.to(device)
                y = y.to(device)
            model_kwargs = dict(y=y)
            loss_dict = transport.training_losses(model, x, model_kwargs)
            if 'cos_loss' in loss_dict:
                mse_loss = loss_dict["loss"].mean()
                loss = loss_dict["cos_loss"].mean() + mse_loss
            else:
                loss = loss_dict["loss"].mean()
            
            # 梯度累积处理:
            # 将损失除以累积步数，这样累积的梯度相当于一个大批次的平均梯度
            # 例如: 如果accumulate_grad_batches=4，每个micro-batch的loss会除以4
            # 这样累积4个micro-batch的梯度后，相当于一个4倍大小批次的梯度
            loss = loss / accumulate_grad_batches
            
            accelerator.backward(loss)
            accumulation_step += 1
            
            # 只有在累积足够步数后才执行优化器步骤
            # 这样可以模拟更大的批次大小，而不需要更多的GPU内存
            if accumulation_step % accumulate_grad_batches == 0:
                # 梯度裁剪（如果配置了的话）
                if 'max_grad_norm' in train_config['optimizer']:
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), train_config['optimizer']['max_grad_norm'])
                
                # 执行优化器步骤并清零梯度
                opt.step()
                opt.zero_grad()
                update_ema(ema, model.module)
                
                # Log loss values:
                if 'cos_loss' in loss_dict:
                    running_loss += mse_loss.item()
                else:
                    running_loss += loss_dict["loss"].mean().item()
                log_steps += 1
                train_steps += 1
                
                if train_steps % train_config['train']['log_every'] == 0:
                    # Measure training speed:
                    torch.cuda.synchronize()
                    end_time = time()
                    steps_per_sec = log_steps / (end_time - start_time)
                    # Reduce loss history over all processes:
                    avg_loss = torch.tensor(running_loss / log_steps, device=device)
                    dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                    avg_loss = avg_loss.item() / dist.get_world_size()
                    if accelerator.is_main_process:
                        # Add fine-tuning info to log
                        current_attn_type = target_attn_type if attention_switched else initial_attn_type if fine_tune_enabled else train_config['model']['attn_type']
                        
                        # 构建基础日志信息
                        base_log = f"(step={train_steps:07d}) Train Loss: {avg_loss:.4f}, Train Steps/Sec: {steps_per_sec:.2f}"
                        
                        # 添加梯度累积信息
                        if accumulate_grad_batches > 1:
                            effective_batch_size = train_config['train']['global_batch_size'] * accumulate_grad_batches
                            grad_acc_info = f", Grad Acc: {accumulate_grad_batches}x (eff_bs={effective_batch_size})"
                        else:
                            grad_acc_info = ""
                        
                        # 添加注意力类型信息
                        attn_info = f", Attention Type: {current_attn_type}"
                        
                        # 只有在使用linear attention时才显示kernel function
                        if 'linear' in current_attn_type.lower():
                            current_kernel_fn = train_config['model']['kernel_fn']
                            kernel_info = f", Kernel Function: {current_kernel_fn}"
                        else:
                            kernel_info = ""
                        
                        # 组合完整的日志信息
                        full_log = base_log + grad_acc_info + attn_info + kernel_info
                        logger.info(full_log)
                        
                        writer.add_scalar('Loss/train', avg_loss, train_steps)
                        # 添加梯度累积相关的tensorboard日志
                        if accumulate_grad_batches > 1:
                            writer.add_scalar('Training/gradient_accumulation_steps', accumulate_grad_batches, train_steps)
                            writer.add_scalar('Training/effective_batch_size', effective_batch_size, train_steps)
                    # Reset monitoring variables:
                    running_loss = 0
                    log_steps = 0
                    start_time = time()
            else:
                # 在梯度累积过程中，偶尔显示累积进度（可选）
                if accelerator.is_main_process and train_steps > 0 and train_steps % (train_config['train']['log_every'] * 10) == 0:
                    current_acc_step = accumulation_step % accumulate_grad_batches
                    logger.info(f"Accumulating gradients: {current_acc_step}/{accumulate_grad_batches} micro-batches processed")

            # 保存检查点:
            if accumulation_step % accumulate_grad_batches == 0 and train_steps % train_config['train']['ckpt_every'] == 0 and train_steps > 0:
                if accelerator.is_main_process:
                    # 在检查点中保存微调状态
                    checkpoint = {
                        "model": model.module.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "config": train_config,
                        "train_steps": train_steps,  # 添加训练步数到检查点
                        "attention_switched": attention_switched,  # 保存微调状态
                    }
                    checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    if accelerator.is_main_process:
                        logger.info(f"Saved checkpoint to {checkpoint_path}")
                dist.barrier()

                # Evaluate on validation set
                if 'valid_path' in train_config['data']:
                    if accelerator.is_main_process:
                        logger.info(f"Start evaluating at step {train_steps}")
                    val_loss = evaluate(model, valid_loader, device, transport, (0.0, 1.0))
                    dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
                    val_loss = val_loss.item() / dist.get_world_size()
                    if accelerator.is_main_process:
                        logger.info(f"Validation Loss: {val_loss:.4f}")
                        writer.add_scalar('Loss/validation', val_loss, train_steps)
                    model.train()
                    
            if accumulation_step % accumulate_grad_batches == 0 and train_steps >= train_config['train']['max_steps']:
                break
        if train_steps >= train_config['train']['max_steps']:
            break

    if accelerator.is_main_process:
        logger.info("Done!")

    return accelerator

def load_weights_with_shape_check(model, checkpoint, rank=0):
    
    model_state_dict = model.state_dict()
    # check shape and load weights
    for name, param in checkpoint['model'].items():
        if name in model_state_dict:
            if param.shape == model_state_dict[name].shape:
                model_state_dict[name].copy_(param)
            elif name == 'x_embedder.proj.weight':
                # special case for x_embedder.proj.weight
                # the pretrained model is trained with 256x256 images
                # we can load the weights by resizing the weights
                # and keep the first 3 channels the same
                weight = torch.zeros_like(model_state_dict[name])
                weight[:, :16] = param[:, :16]
                model_state_dict[name] = weight
            else:
                if rank == 0:
                    print(f"Skipping loading parameter '{name}' due to shape mismatch: "
                        f"checkpoint shape {param.shape}, model shape {model_state_dict[name].shape}")
        else:
            if rank == 0:
                print(f"Parameter '{name}' not found in model, skipping.")
    # load state dict
    model.load_state_dict(model_state_dict, strict=False)
    
    return model

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        name = name.replace("module.", "")
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag

def load_config(config_path):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    return config

def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    if dist.get_rank() == 0:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger

def create_config_from_args(args):
    """
    从命令行参数创建配置字典
    """
    config = {
        'data': {
            'data_path': args.data_path,
            'image_size': args.image_size,
            'num_classes': args.num_classes,
            'num_workers': args.num_workers,
            'latent_norm': args.latent_norm,
            'latent_multiplier': args.latent_multiplier,
        },
        'vae': {
            'model_name': args.vae_model,
            'downsample_ratio': args.downsample_ratio,
        },
        'model': {
            'model_type': args.model_type,
            'use_qknorm': args.use_qknorm,
            'use_rmsnorm': args.use_rmsnorm,
            'rope_type': args.rope_type,
            'wo_shift': False,
            'in_chans': args.in_chans,
            'attn_type': args.attn_type,
            'ffn_type': args.ffn_type,
            'mlp_acts': ['silu', 'silu', None],
            'kernel_fn': args.kernel_fn,
            'use_checkpoint': args.use_gradient_checkpointing,
            'topk_ratio': args.topk_ratio,
            'compress_ratio': args.compress_ratio,
        },
        'train': {
            'max_steps': args.max_steps,
            'global_batch_size': args.global_batch_size,
            'global_seed': 0,
            'output_dir': args.output_dir,
            'exp_name': args.exp_name,
            'ckpt': getattr(args, 'ckpt_path', None),  # 添加对ckpt_path的支持
            'resume': False,
            'load_checkpoint': getattr(args, 'load_checkpoint', None),  # 添加对load_checkpoint的支持
            'log_every': args.log_every,
            'ckpt_every': args.ckpt_every,
            'accumulate_grad_batches': args.accumulate_grad_batches,
        },
        'optimizer': {
            'lr': args.learning_rate,
            'beta2': 0.95,
        },
        'transport': {
            'path_type': 'Linear',
            'prediction': 'velocity',
            'loss_weight': None,
            'sample_eps': None,
            'train_eps': None,
            'use_cosine_loss': args.use_cosine_loss,
            'use_lognorm': args.use_lognorm,
        },
        'sample': {
            'mode': 'ODE',
            'sampling_method': 'euler',
            'atol': 0.000001,
            'rtol': 0.001,
            'reverse': False,
            'likelihood': False,
            'num_sampling_steps': args.num_sampling_steps,
            'cfg_scale': args.cfg_scale,
            'per_proc_batch_size': 4,
            'fid_num': 50000,
            'cfg_interval_start': 0.11,
            'timestep_shift': 0.3,
        }
    }
    return config

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # 原有的config参数（向后兼容）
    parser.add_argument('--config', type=str, default=None, help='YAML config file path')
    
    # 新增的命令行参数
    parser.add_argument('--data_path', type=str, help='Path to training data')
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to pretrained checkpoint for fine-tuning')
    parser.add_argument('--output_dir', type=str, default='output', help='Output directory')
    parser.add_argument('--exp_name', type=str, help='Experiment name')
    parser.add_argument('--model_type', type=str, default='LightningDiT-XL/1', help='Model type')
    parser.add_argument('--global_batch_size', type=int, default=128, help='Global batch size')
    parser.add_argument('--learning_rate', type=float, default=0.0002, help='Learning rate')
    parser.add_argument('--max_steps', type=int, default=100000, help='Maximum training steps')
    parser.add_argument('--log_every', type=int, default=100, help='Log every N steps')
    parser.add_argument('--ckpt_every', type=int, default=10000, help='Checkpoint every N steps')
    parser.add_argument('--image_size', type=int, default=256, help='Image size')
    parser.add_argument('--num_classes', type=int, default=1000, help='Number of classes')
    parser.add_argument('--attn_type', type=str, default='vanilla', help='Attention type')
    parser.add_argument('--ffn_type', type=str, default='swiglu', help='FFN type')
    parser.add_argument('--kernel_fn', type=str, default='relu', help='Kernel function')
    parser.add_argument('--use_qknorm', type=lambda x: x.lower() == 'true', default=False, help='Use QK norm')
    parser.add_argument('--use_rmsnorm', type=lambda x: x.lower() == 'true', default=True, help='Use RMS norm')
    parser.add_argument('--in_chans', type=int, default=32, help='Input channels')
    parser.add_argument('--vae_model', type=str, default='vavae_f16d32', help='VAE model')
    parser.add_argument('--downsample_ratio', type=int, default=16, help='VAE downsample ratio')
    parser.add_argument('--latent_norm', type=lambda x: x.lower() == 'true', default=True, help='Use latent norm')
    parser.add_argument('--latent_multiplier', type=float, default=1.0, help='Latent multiplier')
    parser.add_argument('--use_cosine_loss', type=lambda x: x.lower() == 'true', default=True, help='Use cosine loss')
    parser.add_argument('--use_lognorm', type=lambda x: x.lower() == 'true', default=True, help='Use log norm')
    parser.add_argument('--cfg_scale', type=float, default=10.0, help='CFG scale')
    parser.add_argument('--num_sampling_steps', type=int, default=250, help='Number of sampling steps')
    parser.add_argument('--use_gradient_checkpointing', action='store_true', help='Use gradient checkpointing')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of data loader workers')
    parser.add_argument('--accumulate_grad_batches', type=int, default=1, 
                       help='Number of gradient accumulation steps. '
                            'Effective batch size = global_batch_size × accumulate_grad_batches. '
                            'Use values > 1 when GPU memory is limited.')
    parser.add_argument('--resume', type=lambda x: x.lower() == 'true', default=False,
                       help='Resume training from latest checkpoint. Use "true" or "false"')
    parser.add_argument('--load_checkpoint', type=str, default=None, 
                       help='Load a specific checkpoint file and continue training from it (includes optimizer state and training steps). '
                            'Use this to resume interrupted training from a specific checkpoint. '
                            'Example: --load_checkpoint output/exp_name/checkpoints/0010000.pt')
    parser.add_argument('--rope_type', type=str, default='dynamic', help='RoPE type (dynamic or original)')
    parser.add_argument('--topk_ratio', type=float, default=0.5, help='Top-k ratio for Top-k attention (if used)')
    parser.add_argument('--compress_ratio', type=float, default=0.625, help='Compress ratio for nlognd attention (if used)')
    
    args = parser.parse_args()

    accelerator = Accelerator()
    
    # 优先使用config文件，如果没有则使用命令行参数创建配置
    if args.config is not None:
        train_config = load_config(args.config)
    else:
        train_config = create_config_from_args(args)
    
    # 如果命令行指定了resume，覆盖配置文件中的设置
    if args.resume:
        train_config['train']['resume'] = True
    
    # 如果命令行指定了load_checkpoint，添加到配置中
    if hasattr(args, 'load_checkpoint') and args.load_checkpoint is not None:
        train_config['train']['load_checkpoint'] = args.load_checkpoint
    
    do_train(train_config, accelerator)
