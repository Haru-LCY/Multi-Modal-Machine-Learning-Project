import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)

from .kernel import _attention
from .utils import get_block_map, HedgehogFeatureMap


class SparseLinearAttention(nn.Module):
    def __init__(
        self,
        topk,
        head_dim,
        qkv_bias: bool = False,
        num_heads: int = 8,
        feat_kernel="softmax",
        BLKQ=64,
        BLKK=64,
        use_bf16=True,
        tie_feature_map_qk=True,
    ):
        super().__init__()
        self.dtype = torch.bfloat16 if use_bf16 else torch.float16
        self.topk = topk
        self.BLKQ = BLKQ
        self.BLKK = BLKK
        self.num_heads = num_heads
        self.head_dim = head_dim
        dim = head_dim * num_heads

        self.proj_l = nn.Linear(head_dim, head_dim, dtype=self.dtype)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)


        if feat_kernel == 'hedgehog':
            self.feature_map_q = HedgehogFeatureMap(head_dim).to(self.dtype)
            self.feature_map_k = HedgehogFeatureMap(head_dim).to(self.dtype)
        elif feat_kernel == 'elu':
            def elu_feature_map(x):
                return F.elu(x) + 1
            self.feature_map_q = elu_feature_map
            self.feature_map_k = elu_feature_map
        elif feat_kernel == 'relu':
            self.feature_map_q = nn.ReLU()
            self.feature_map_k = nn.ReLU()
        elif feat_kernel == 'softmax':
            def softmax_feature_map(x):
                return F.softmax(x, dim=-1)
            self.feature_map_q = softmax_feature_map
            self.feature_map_k = softmax_feature_map
        else:
            raise NotImplementedError(f"Not supported feature map `{feat_kernel}`.")

        if tie_feature_map_qk:
            self.feature_map_k = self.feature_map_q

        self.init_weights_()

    def init_weights_(self):
        with torch.no_grad():
            nn.init.zeros_(self.proj_l.weight)
            nn.init.zeros_(self.proj_l.bias)
        
        if isinstance(self.feature_map_q, HedgehogFeatureMap):
            self.feature_map_q.init_weights_()
            self.feature_map_k.init_weights_()

    def forward(self, x, return_sparsity=False, rope=None):
        B, N, C = x.shape
        logger.info(f"[DEBUG] x.shape: {x.shape}")
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        logger.info(f"[DEBUG] qkv.shape (after reshape & permute): {qkv.shape}")
        q, k, v = qkv.unbind(0)
        logger.info(f"[DEBUG] q.shape: {q.shape}, k.shape: {k.shape}, v.shape: {v.shape}")
        dtype = q.dtype
        
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        
        current_topk = self.topk
        
        sparse_map, lut, real_topk = get_block_map(q, k, topk_ratio=current_topk, BLKQ=self.BLKQ, BLKK=self.BLKK)
        logger.info(f"[DEBUG] sparse_map.shape: {sparse_map.shape}, lut.shape: {lut.shape}, real_topk: {real_topk}")

        q = q.to(self.dtype)
        k = k.to(self.dtype)
        v = v.to(self.dtype)
        c_q = self.feature_map_q(q).contiguous().to(self.dtype)
        c_k = self.feature_map_k(k).contiguous().to(self.dtype)
        logger.info(f"[DEBUG] c_q.shape: {c_q.shape}, c_k.shape: {c_k.shape}")

        o_s, o_l = _attention.apply(q, k, v, c_q, c_k, sparse_map, lut, real_topk, self.BLKQ, self.BLKK)
        logger.info(f"[DEBUG] o_s.shape: {o_s.shape}, o_l.shape: {o_l.shape}")
        o = (o_s + self.proj_l(o_l)).to(dtype)
        logger.info(f"[DEBUG] o.shape (final output): {o.shape}")

        # --- Attention style output ---
        # o: [B, num_heads, N, head_dim]
        o = o.transpose(1, 2).reshape(B, N, C)
        o = self.proj_l(o)
        if return_sparsity:
            return o, real_topk / sparse_map.shape[-1]
        else:
            return o
