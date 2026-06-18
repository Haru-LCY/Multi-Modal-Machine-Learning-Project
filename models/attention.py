import os
from timm.models.vision_transformer import Attention as Attention_
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from models.rmsnorm import RMSNorm
import numpy as np
import models.num_and_den as num_and_den
from math import log2, ceil
import logging
from .utils import get_block_map
logger = logging.getLogger(__name__)

### Attention implementations ##

class Attention(nn.Module):
    """
    Attention module of LightningDiT.
    """
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.,
        proj_drop: float = 0.,
        norm_layer: nn.Module = nn.LayerNorm,
        fused_attn: bool = True,
        use_rmsnorm: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = fused_attn
        
        if use_rmsnorm:
            norm_layer = RMSNorm
            
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
    def forward(self, x: torch.Tensor, rope=None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        
        if rope is not None:
            q = rope(q)
            k = rope(k)
           

        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class LiteLA(nn.Module):
    r"""重新写了一版linear attn"""

    PAD_VAL = 1

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        eps=1e-15,
        norm_layer: nn.Module = nn.LayerNorm,
        use_bias=False,
        norm_eps=1e-5,
        kernel_fn: str = 'relu', 
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.eps = eps

        # QKV 投影层
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)

        # 可选的归一化层
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()

        # 激活函数
        if kernel_fn == 'relu':
            self.kernel_func = nn.ReLU(inplace=False)
        elif kernel_fn == 'elu+1':  # 第一个版本的 linear attention
            self.kernel_func = lambda x: F.elu(x) + 1
        else:
            raise ValueError(f"Unsupported kernel function: {kernel_fn}")

    @torch.amp.autocast("cuda", enabled=os.environ.get("AUTOCAST_LINEAR_ATTN", False) == "true")
    def attn_matmul(self, q, k, v: torch.Tensor) -> torch.Tensor:
        # lightweight linear attention
        q = self.kernel_func(q)  # B, h, h_d, N
        k = self.kernel_func(k)

        use_fp32_attention = getattr(self, "fp32_attention", False)  # necessary for NAN loss
        if use_fp32_attention:
            q, k, v = q.float(), k.float(), v.float()

        v = F.pad(v, (0, 0, 0, 1), mode="constant", value=LiteLA.PAD_VAL)
        vk = torch.matmul(v, k)
        out = torch.matmul(vk, q)


        if out.dtype in [torch.float16, torch.bfloat16]:
            out = out.float()
        out = out[:, :, :-1] / (out[:, :, -1:] + self.eps)

        return out

    def forward(self, x: torch.Tensor, mask=None, HW=None, image_rotary_emb=None, block_id=None, rope=None) -> torch.Tensor:
        B, N, C = x.shape  # 使用 C_in 以免和 C 混淆

        # 计算 QKV
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        dtype = q.dtype

        # 应用归一化
        q, k = self.q_norm(q), self.k_norm(k)

        # 应用 RoPE（如果提供）

        if rope is not None:
            q = rope(q)
            k = rope(k)
            
        # 计算注意力
        out = self.attn_matmul(q, k.transpose(-1, -2), v).to(dtype)

        # 多头 concat
        B, H, N, D = out.shape
        out = out.permute(0,2,1,3).reshape(B, N, C)

        # 如果使用 float16，进行安全裁剪
        if torch.get_autocast_gpu_dtype() == torch.float16:
            out = out.clip(-65504, 65504)

        return out

class NlogNdAttentionBase(nn.Module):
    def __init__(self, dim, num_heads, seq_len, H=32, W=32, expand_ratio=1):
        super().__init__()
        self.dim = dim                     
        self.num_heads = num_heads
        self.head_dim = dim
        self.seq_len = seq_len
        self.H = H                         # 图像高度
        self.W = W                         # 图像宽度
        self.expand_ratio = expand_ratio
        self.expand_head_dim = int(self.head_dim * expand_ratio)

        # 线性层定义
        hidden_size = num_heads * dim
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size)

        self.compressed_klen = int(log2(seq_len) * dim)

    def compute_qkv(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # [B, num_heads, seq_len, head_dim]
        return q, k, v
    
    def compress_2d(self, x, target_area):
        B, H_img, W_img, D = x.shape
        ratio = H_img / W_img 
        h = int((target_area * ratio) ** 0.5)
        w = int(target_area / h)
        x = x.permute(0, 3, 1, 2)
        compressed = nn.AdaptiveAvgPool2d((h, w))(x)
        return compressed.permute(0, 2, 3, 1)

    def decompress_2d(self, x, target_H, target_W):
        B, h, w, D = x.shape
        x = x.permute(0, 3, 1, 2)
        decompressed = F.interpolate(x, size=(target_H, target_W), mode='bilinear', align_corners=False)
        return decompressed.permute(0, 2, 3, 1)

    def compress(self, x, target_area):
        raise NotImplementedError

    def decompress(self, x, target_H, target_W):
        raise NotImplementedError

    def forward_core(self, q, k, v, rope=None):
        B0, _ , S, D = q.shape
        BH = B0 * self.num_heads

        # if rope is not None:
        #     q = rope(q)
        #     k = rope(k)

        q_2d = q.reshape(BH, self.H, self.W, D) # for 2d rope
        k_2d = k.reshape(BH, self.H, self.W, D)
        v_2d = v.reshape(BH, self.H, self.W, D)

        k_cmp_2d = self.compress(k_2d, self.compressed_klen)
        v_cmp_2d = self.compress(v_2d, self.compressed_klen)

        hk, wk = k_cmp_2d.shape[1:3]

        if rope is not None:
            q_2d = rope(q_2d)
            k_cmp_2d = rope(k_cmp_2d)

        q = q_2d.reshape(BH, self.H * self.W, D)
        k_cmp = k_cmp_2d.reshape(BH, hk * wk, D)
        v_cmp = v_cmp_2d.reshape(BH, hk * wk, D)

        o_cmp = F.scaled_dot_product_attention(q, k_cmp, v_cmp, is_causal=False)
        # o_cmp_2d = o_cmp.reshape(BH, hq, wq, D)

        o_full = o_cmp  # self.decompress(o_cmp_2d, self.H, self.W)
        o_full = o_full.reshape(B0, self.num_heads, S, D)
        return o_full


class NlogNd_avg(NlogNdAttentionBase):
    def compress(self, x, target_area):
        return self.compress_2d(x, target_area)
   
    def forward(self, x, rope=None):
        q, k, v = self.compute_qkv(x)
        o = self.forward_core(q, k, v, rope)
        B, _, S, D = o.shape
        out = o.transpose(1, 2).reshape(B, self.seq_len, self.num_heads * self.head_dim)
        return self.proj(out)


class NlogNdAttn_Dynamic(NlogNdAttentionBase):
    def __init__(self, dim, num_heads, seq_len, topk_ratio=0.5, H=32, W=32, BLKQ=64, BLKK=64):
        super().__init__(dim, num_heads, seq_len, H, W)
        self.topk_ratio = topk_ratio
        self.BLKQ = BLKQ
        self.BLKK = BLKK

        def softmax_feature_map(x):
                return F.softmax(x, dim=-1)
        self.feature_map_q = softmax_feature_map
        self.feature_map_k = softmax_feature_map

    def compress(self, x, target_area):
        return self.compress_2d(x, target_area)

    def forward(self, x, rope=None):
        q, k, v = self.compute_qkv(x)

        # 改动：mean_pool要求 q,k 连续存储
        if rope is not None: # apply rope before block map computation
            q_r = rope(q)
            k_r = rope(k)
            sparse_map, lut, real_topk = get_block_map(q_r.contiguous(), k_r.contiguous(), topk_ratio=self.topk_ratio, BLKQ=self.BLKQ, BLKK=self.BLKK)
        else:
            sparse_map, lut, real_topk = get_block_map(q.contiguous(), k.contiguous(), topk_ratio=self.topk_ratio, BLKQ=self.BLKQ, BLKK=self.BLKK)
        
        # 根据 sparse_map 计算 token 重要性并选择重要的 tokens
        # sparse_map 形状: [B, num_heads, L_q_blocks, L_k_blocks]
        B, num_heads, S, D = q.shape
        device = q.device
        
        # 计算每个 block 的重要性（行和列的和）
        col_sums = sparse_map.sum(dim=-2)  # [B, num_heads, L_k_blocks]
        
        # 将 block 重要性映射到 token 重要性（使用 tensor 操作，避免循环）
        L_k_blocks = col_sums.shape[-1]
        
        # 创建 block 到 token 的映射：每个 token 属于哪个 block
        k_block_ids = (torch.arange(S, device=device) // self.BLKK).clamp(0, L_k_blocks - 1)  # [S]
        
        # 将 block 重要性映射到 token 重要性（对每个 batch 和 head 求平均）
        k_token_importance = col_sums[:, :, k_block_ids].mean(dim=(0, 1), dtype=torch.float32)  # [S]
        
        # 选择 topk_ratio 比例的重要 tokens
        target_tokens = max(1, int(self.topk_ratio * S))
        _, top_k_indices = torch.topk(k_token_importance, k=target_tokens, dim=0, sorted=False)
        
        # 创建掩码
        k_mask = torch.zeros(S, device=device, dtype=torch.bool)
        k_mask[top_k_indices] = True
        
        # 将不重要的 token 设置为 0（保持序列长度不变）
        k_selected = k.clone()
        v_selected = v.clone()
        
        # 将不重要的 token 位置设置为 0
        # q: [B, num_heads, S, D]
        k_selected[:, :, ~k_mask, :] = 0
        v_selected[:, :, ~k_mask, :] = 0
        
        def calc_linear(q, k, v):
            kvsum = k.transpose(-1, -2) @ v
            ksum = torch.sum(k, dim=-2, keepdim=True)
            return (q @ kvsum) / (q * ksum).sum(dim=-1, keepdim=True)

        # 注意：这里需要检查 self.dtype 是否存在，如果不存在则使用 q.dtype
        dtype = getattr(self, 'dtype', q.dtype)
        c_q = self.feature_map_q(q).contiguous().to(dtype)
        c_k = self.feature_map_k(k).contiguous().to(dtype)
        o_l = calc_linear(c_q, c_k, v)
        
        o = self.forward_core(q, k_selected, v_selected, rope) + o_l

        B_out, _, S_out, D_out = o.shape

        out = o.transpose(1, 2).reshape(B_out, S_out, self.num_heads * self.head_dim)
        return self.proj(out)


  
class NlogNdAttentionBaseRopeFirst(nn.Module):
    def __init__(self, dim, num_heads, seq_len, H=32, W=32, expand_ratio=1):
        super().__init__()
        self.dim = dim                     
        self.num_heads = num_heads
        self.head_dim = dim
        self.seq_len = seq_len
        self.H = H                         # 图像高度
        self.W = W                         # 图像宽度
        self.expand_ratio = expand_ratio
        self.expand_head_dim = int(self.head_dim * expand_ratio)

        # 线性层定义
        hidden_size = num_heads * dim
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size)

        self.compressed_klen = int(log2(seq_len) * dim)

    def compute_qkv(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # [B, num_heads, seq_len, head_dim]
        return q, k, v
    
    def compress_2d(self, x, target_area):
        B, H_img, W_img, D = x.shape
        ratio = H_img / W_img 
        h = int((target_area * ratio) ** 0.5)
        w = int(target_area / h)
        x = x.permute(0, 3, 1, 2)
        compressed = nn.AdaptiveAvgPool2d((h, w))(x)
        return compressed.permute(0, 2, 3, 1)

    def decompress_2d(self, x, target_H, target_W):
        B, h, w, D = x.shape
        x = x.permute(0, 3, 1, 2)
        decompressed = F.interpolate(x, size=(target_H, target_W), mode='bilinear', align_corners=False)
        return decompressed.permute(0, 2, 3, 1)

    def compress(self, x, target_area):
        raise NotImplementedError

    def decompress(self, x, target_H, target_W):
        raise NotImplementedError

    def forward_core(self, q, k, v, rope=None):
        B0, _ , S, D = q.shape
        BH = B0 * self.num_heads

        q_2d = q.reshape(BH, self.H, self.W, D) # for 2d rope
        k_2d = k.reshape(BH, self.H, self.W, D)
        v_2d = v.reshape(BH, self.H, self.W, D)

        if rope is not None:
            q_2d = rope(q_2d)
            k_2d = rope(k_2d)

        k_cmp_2d = self.compress(k_2d, self.compressed_klen)
        v_cmp_2d = self.compress(v_2d, self.compressed_klen)

        hk, wk = k_cmp_2d.shape[1:3]

        q = q_2d.reshape(BH, self.H * self.W, D)
        k_cmp = k_cmp_2d.reshape(BH, hk * wk, D)
        v_cmp = v_cmp_2d.reshape(BH, hk * wk, D)

        o_cmp = F.scaled_dot_product_attention(q, k_cmp, v_cmp, is_causal=False)
        # o_cmp_2d = o_cmp.reshape(BH, hq, wq, D)

        o_full = o_cmp  # self.decompress(o_cmp_2d, self.H, self.W)
        o_full = o_full.reshape(B0, self.num_heads, S, D)
        return o_full



class NlogNd_avg_rope_first(NlogNdAttentionBaseRopeFirst):
    def compress(self, x, target_area):
        return self.compress_2d(x, target_area)
   
    def forward(self, x, rope=None):
        q, k, v = self.compute_qkv(x)
        o = self.forward_core(q, k, v, rope)
        B, _, S, D = o.shape
        out = o.transpose(1, 2).reshape(B, self.seq_len, self.num_heads * self.head_dim)
        return self.proj(out)


class NlogNdAttn_Dynamic_rope_first(NlogNdAttentionBaseRopeFirst):
    def __init__(self, dim, num_heads, seq_len, topk_ratio=0.5, H=32, W=32, BLKQ=64, BLKK=64):
        super().__init__(dim, num_heads, seq_len, H, W)
        self.topk_ratio = topk_ratio
        self.BLKQ = BLKQ
        self.BLKK = BLKK

        def softmax_feature_map(x):
                return F.softmax(x, dim=-1)
        self.feature_map_q = softmax_feature_map
        self.feature_map_k = softmax_feature_map

    def compress(self, x, target_area):
        return self.compress_2d(x, target_area)

    def forward(self, x, rope=None):
        q, k, v = self.compute_qkv(x)

        # 改动：mean_pool要求 q,k 连续存储
        if rope is not None: # apply rope before block map computation
            q_r = rope(q)
            k_r = rope(k)
            sparse_map, lut, real_topk = get_block_map(q_r.contiguous(), k_r.contiguous(), topk_ratio=self.topk_ratio, BLKQ=self.BLKQ, BLKK=self.BLKK)
        else:
            sparse_map, lut, real_topk = get_block_map(q.contiguous(), k.contiguous(), topk_ratio=self.topk_ratio, BLKQ=self.BLKQ, BLKK=self.BLKK)
        
        # 根据 sparse_map 计算 token 重要性并选择重要的 tokens
        # sparse_map 形状: [B, num_heads, L_q_blocks, L_k_blocks]
        B, num_heads, S, D = q.shape
        device = q.device
        
        # 计算每个 block 的重要性（行和列的和）
        col_sums = sparse_map.sum(dim=-2)  # [B, num_heads, L_k_blocks]
        
        # 将 block 重要性映射到 token 重要性（使用 tensor 操作，避免循环）
        L_k_blocks = col_sums.shape[-1]
        
        # 创建 block 到 token 的映射：每个 token 属于哪个 block
        k_block_ids = (torch.arange(S, device=device) // self.BLKK).clamp(0, L_k_blocks - 1)  # [S]
        
        # 将 block 重要性映射到 token 重要性（对每个 batch 和 head 求平均）
        k_token_importance = col_sums[:, :, k_block_ids].mean(dim=(0, 1), dtype=torch.float32)  # [S]
        
        # 选择 topk_ratio 比例的重要 tokens
        target_tokens = max(1, int(self.topk_ratio * S))
        _, top_k_indices = torch.topk(k_token_importance, k=target_tokens, dim=0, sorted=False)
        
        # 创建掩码
        k_mask = torch.zeros(S, device=device, dtype=torch.bool)
        k_mask[top_k_indices] = True
        
        # 将不重要的 token 设置为 0（保持序列长度不变）
        k_selected = k.clone()
        v_selected = v.clone()
        
        # 将不重要的 token 位置设置为 0
        # q: [B, num_heads, S, D]
        k_selected[:, :, ~k_mask, :] = 0
        v_selected[:, :, ~k_mask, :] = 0
        
        def calc_linear(q, k, v):
            kvsum = k.transpose(-1, -2) @ v
            ksum = torch.sum(k, dim=-2, keepdim=True)
            return (q @ kvsum) / (q * ksum).sum(dim=-1, keepdim=True)

        # 注意：这里需要检查 self.dtype 是否存在，如果不存在则使用 q.dtype
        dtype = getattr(self, 'dtype', q.dtype)
        c_q = self.feature_map_q(q).contiguous().to(dtype)
        c_k = self.feature_map_k(k).contiguous().to(dtype)
        o_l = calc_linear(c_q, c_k, v)
        
        o = self.forward_core(q, k_selected, v_selected, rope) + o_l

        B_out, _, S_out, D_out = o.shape

        out = o.transpose(1, 2).reshape(B_out, S_out, self.num_heads * self.head_dim)
        return self.proj(out)


class NlogNdAttentionCompressRatioBase(nn.Module):
    def __init__(self, dim, num_heads, seq_len, H=32, W=32, expand_ratio=1, compress_ratio=0.5):
        super().__init__()
        self.dim = dim                     
        self.num_heads = num_heads
        self.head_dim = dim
        self.seq_len = seq_len
        self.H = H                         # 图像高度
        self.W = W                         # 图像宽度
        self.expand_ratio = expand_ratio
        self.compress_ratio = compress_ratio
        self.expand_head_dim = int(self.head_dim * expand_ratio)

        # 线性层定义
        hidden_size = num_heads * dim
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size)

        # self.compressed_klen = int(log2(seq_len) * dim)
        self.compressed_klen = int(seq_len * compress_ratio)
        logger.info(f"NlogNdAttentionCompressRatioBase: compressed_klen={self.compressed_klen} for compress_ratio={compress_ratio}")

    def compute_qkv(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # [B, num_heads, seq_len, head_dim]
        return q, k, v
    
    def compress_2d(self, x, target_area):
        B, H_img, W_img, D = x.shape
        ratio = H_img / W_img 
        h = int((target_area * ratio) ** 0.5)
        w = int(target_area / h)
        x = x.permute(0, 3, 1, 2)
        compressed = nn.AdaptiveAvgPool2d((h, w))(x)
        return compressed.permute(0, 2, 3, 1)

    def decompress_2d(self, x, target_H, target_W):
        B, h, w, D = x.shape
        x = x.permute(0, 3, 1, 2)
        decompressed = F.interpolate(x, size=(target_H, target_W), mode='bilinear', align_corners=False)
        return decompressed.permute(0, 2, 3, 1)

    def compress(self, x, target_area):
        raise NotImplementedError

    def decompress(self, x, target_H, target_W):
        raise NotImplementedError

    def forward_core(self, q, k, v, rope=None):
        B0, _ , S, D = q.shape
        BH = B0 * self.num_heads

        # if rope is not None:
        #     q = rope(q)
        #     k = rope(k)

        q_2d = q.reshape(BH, self.H, self.W, D) # for 2d rope
        k_2d = k.reshape(BH, self.H, self.W, D)
        v_2d = v.reshape(BH, self.H, self.W, D)

        k_cmp_2d = self.compress(k_2d, self.compressed_klen)
        v_cmp_2d = self.compress(v_2d, self.compressed_klen)

        hk, wk = k_cmp_2d.shape[1:3]

        if rope is not None:
            q_2d = rope(q_2d)
            k_cmp_2d = rope(k_cmp_2d)

        q = q_2d.reshape(BH, self.H * self.W, D)
        k_cmp = k_cmp_2d.reshape(BH, hk * wk, D)
        v_cmp = v_cmp_2d.reshape(BH, hk * wk, D)

        o_cmp = F.scaled_dot_product_attention(q, k_cmp, v_cmp, is_causal=False)
        # o_cmp_2d = o_cmp.reshape(BH, hq, wq, D)

        o_full = o_cmp  # self.decompress(o_cmp_2d, self.H, self.W)
        o_full = o_full.reshape(B0, self.num_heads, S, D)
        return o_full


class NlogNd_avg_Compress_Ratio(NlogNdAttentionCompressRatioBase):
    def compress(self, x, target_area):
        return self.compress_2d(x, target_area)
   
    def forward(self, x, rope=None):
        q, k, v = self.compute_qkv(x)
        o = self.forward_core(q, k, v, rope)
        B, _, S, D = o.shape
        out = o.transpose(1, 2).reshape(B, self.seq_len, self.num_heads * self.head_dim)
        return self.proj(out)


class NlogNdAttn_Dynamic_Compress_Ratio(NlogNdAttentionCompressRatioBase):
    def __init__(self, dim, num_heads, seq_len, topk_ratio=0.5, H=32, W=32, BLKQ=64, BLKK=64, compress_ratio=0.5):
        super().__init__(dim, num_heads, seq_len, H, W)
        self.topk_ratio = topk_ratio
        self.compress_ratio = compress_ratio
        self.BLKQ = BLKQ
        self.BLKK = BLKK

        def softmax_feature_map(x):
                return F.softmax(x, dim=-1)
        self.feature_map_q = softmax_feature_map
        self.feature_map_k = softmax_feature_map

    def compress(self, x, target_area):
        return self.compress_2d(x, target_area)

    def forward(self, x, rope=None):
        q, k, v = self.compute_qkv(x)

        # 改动：mean_pool要求 q,k 连续存储
        if rope is not None: # apply rope before block map computation
            q_r = rope(q)
            k_r = rope(k)
            sparse_map, lut, real_topk = get_block_map(q_r.contiguous(), k_r.contiguous(), topk_ratio=self.topk_ratio, BLKQ=self.BLKQ, BLKK=self.BLKK)
        else:
            sparse_map, lut, real_topk = get_block_map(q.contiguous(), k.contiguous(), topk_ratio=self.topk_ratio, BLKQ=self.BLKQ, BLKK=self.BLKK)
        
        # 根据 sparse_map 计算 token 重要性并选择重要的 tokens
        # sparse_map 形状: [B, num_heads, L_q_blocks, L_k_blocks]
        B, num_heads, S, D = q.shape
        device = q.device
        
        # 计算每个 block 的重要性（行和列的和）
        col_sums = sparse_map.sum(dim=-2)  # [B, num_heads, L_k_blocks]
        
        # 将 block 重要性映射到 token 重要性（使用 tensor 操作，避免循环）
        L_k_blocks = col_sums.shape[-1]
        
        # 创建 block 到 token 的映射：每个 token 属于哪个 block
        k_block_ids = (torch.arange(S, device=device) // self.BLKK).clamp(0, L_k_blocks - 1)  # [S]
        
        # 将 block 重要性映射到 token 重要性（对每个 batch 和 head 求平均）
        k_token_importance = col_sums[:, :, k_block_ids].mean(dim=(0, 1), dtype=torch.float32)  # [S]
        
        # 选择 topk_ratio 比例的重要 tokens
        target_tokens = max(1, int(self.topk_ratio * S))
        _, top_k_indices = torch.topk(k_token_importance, k=target_tokens, dim=0, sorted=False)
        
        # 创建掩码
        k_mask = torch.zeros(S, device=device, dtype=torch.bool)
        k_mask[top_k_indices] = True
        
        # 将不重要的 token 设置为 0（保持序列长度不变）
        k_selected = k.clone()
        v_selected = v.clone()
        
        # 将不重要的 token 位置设置为 0
        # q: [B, num_heads, S, D]
        k_selected[:, :, ~k_mask, :] = 0
        v_selected[:, :, ~k_mask, :] = 0
        
        def calc_linear(q, k, v):
            kvsum = k.transpose(-1, -2) @ v
            ksum = torch.sum(k, dim=-2, keepdim=True)
            return (q @ kvsum) / (q * ksum).sum(dim=-1, keepdim=True)

        # 注意：这里需要检查 self.dtype 是否存在，如果不存在则使用 q.dtype
        dtype = getattr(self, 'dtype', q.dtype)
        c_q = self.feature_map_q(q).contiguous().to(dtype)
        c_k = self.feature_map_k(k).contiguous().to(dtype)
        o_l = calc_linear(c_q, c_k, v)
        
        o = self.forward_core(q, k_selected, v_selected, rope) + o_l

        B_out, _, S_out, D_out = o.shape

        out = o.transpose(1, 2).reshape(B_out, S_out, self.num_heads * self.head_dim)
        return self.proj(out)
