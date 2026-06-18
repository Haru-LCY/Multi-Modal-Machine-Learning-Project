# --------------------------------------------------------
# EVA-02: A Visual Representation for Neon Genesis
# Github source: https://github.com/baaivision/EVA/EVA02
# Copyright (c) 2023 Beijing Academy of Artificial Intelligence (BAAI)
# Licensed under The MIT License [see LICENSE for details]
# By Yuxin Fang
#
# Based on https://github.com/lucidrains/rotary-embedding-torch
# --------------------------------------------------------'

from math import pi

import torch
from torch import nn

from einops import rearrange, repeat



def broadcat(tensors, dim = -1):
    num_tensors = len(tensors)
    shape_lens = set(list(map(lambda t: len(t.shape), tensors)))
    assert len(shape_lens) == 1, 'tensors must all have the same number of dimensions'
    shape_len = list(shape_lens)[0]
    dim = (dim + shape_len) if dim < 0 else dim
    dims = list(zip(*map(lambda t: list(t.shape), tensors)))
    expandable_dims = [(i, val) for i, val in enumerate(dims) if i != dim]
    assert all([*map(lambda t: len(set(t[1])) <= 2, expandable_dims)]), 'invalid dimensions for broadcastable concatentation'
    max_dims = list(map(lambda t: (t[0], max(t[1])), expandable_dims))
    expanded_dims = list(map(lambda t: (t[0], (t[1],) * num_tensors), max_dims))
    expanded_dims.insert(dim, (dim, dims[dim]))
    expandable_shapes = list(zip(*map(lambda t: t[1], expanded_dims)))
    tensors = list(map(lambda t: t[0].expand(*t[1]), zip(tensors, expandable_shapes)))
    return torch.cat(tensors, dim = dim)



def rotate_half(x):
    x = rearrange(x, '... (d r) -> ... d r', r = 2)
    x1, x2 = x.unbind(dim = -1)
    x = torch.stack((-x2, x1), dim = -1)
    return rearrange(x, '... d r -> ... (d r)')



class VisionRotaryEmbedding(nn.Module):
    def __init__(
        self,
        dim,
        pt_seq_len,
        ft_seq_len=None,
        custom_freqs = None,
        freqs_for = 'lang',
        theta = 10000,
        max_freq = 10,
        num_freqs = 1,
    ):
        super().__init__()
        if custom_freqs:
            freqs = custom_freqs
        elif freqs_for == 'lang':
            freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        elif freqs_for == 'pixel':
            freqs = torch.linspace(1., max_freq / 2, dim // 2) * pi
        elif freqs_for == 'constant':
            freqs = torch.ones(num_freqs).float()
        else:
            raise ValueError(f'unknown modality {freqs_for}')

        if ft_seq_len is None: ft_seq_len = pt_seq_len
        t = torch.arange(ft_seq_len) / ft_seq_len * pt_seq_len

        freqs_h = torch.einsum('..., f -> ... f', t, freqs)
        freqs_h = repeat(freqs_h, '... n -> ... (n r)', r = 2)

        freqs_w = torch.einsum('..., f -> ... f', t, freqs)
        freqs_w = repeat(freqs_w, '... n -> ... (n r)', r = 2)

        freqs = broadcat((freqs_h[:, None, :], freqs_w[None, :, :]), dim = -1)

        self.register_buffer("freqs_cos", freqs.cos())
        self.register_buffer("freqs_sin", freqs.sin())

        # print('======== shape of rope freq', self.freqs_cos.shape, '========')

    def forward(self, t, start_index = 0):
        rot_dim = self.freqs_cos.shape[-1]
        end_index = start_index + rot_dim
        assert rot_dim <= t.shape[-1], f'feature dimension {t.shape[-1]} is not of sufficient size to rotate in all the positions {rot_dim}'
        t_left, t, t_right = t[..., :start_index], t[..., start_index:end_index], t[..., end_index:]
        t = (t * self.freqs_cos) + (rotate_half(t) * self.freqs_sin)
        return torch.cat((t_left, t, t_right), dim = -1)



class VisionRotaryEmbeddingFast(nn.Module):
    def __init__(
        self,
        dim,
        pt_seq_len=16,
        ft_seq_len=None,
        custom_freqs = None,
        freqs_for = 'lang',
        theta = 10000,
        max_freq = 10,
        num_freqs = 1,
    ):
        super().__init__()
        if custom_freqs:
            freqs = custom_freqs
        elif freqs_for == 'lang':
            freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        elif freqs_for == 'pixel':
            freqs = torch.linspace(1., max_freq / 2, dim // 2) * pi
        elif freqs_for == 'constant':
            freqs = torch.ones(num_freqs).float()
        else:
            raise ValueError(f'unknown modality {freqs_for}')

        if ft_seq_len is None: ft_seq_len = pt_seq_len
        t = torch.arange(ft_seq_len) / ft_seq_len * pt_seq_len

        freqs = torch.einsum('..., f -> ... f', t, freqs)
        freqs = repeat(freqs, '... n -> ... (n r)', r = 2)
        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim = -1)

        freqs_cos = freqs.cos().view(-1, freqs.shape[-1])
        freqs_sin = freqs.sin().view(-1, freqs.shape[-1])

        self.register_buffer("freqs_cos", freqs_cos)
        self.register_buffer("freqs_sin", freqs_sin)

        # print('======== shape of rope freq', self.freqs_cos.shape, '========')

    def forward(self, t): return  t * self.freqs_cos + rotate_half(t) * self.freqs_sin



class DynamicVisionRoPE(nn.Module):
    def __init__(
        self,
        dim,
        theta = 10000,
        freqs_for = 'lang',
        max_freq = 10,
        num_freqs = 1,
    ):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.freqs_for = freqs_for
        self.max_freq = max_freq
        self.num_freqs = num_freqs

    def get_freqs(self, H, W, device, scale=1.0):
        dim = self.dim
        if self.freqs_for == 'lang':
            freqs = 1. / (self.theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
        elif self.freqs_for == 'pixel':
            freqs = torch.linspace(1., self.max_freq / 2, dim // 2, device=device) * torch.pi
        elif self.freqs_for == 'constant':
            freqs = torch.ones(self.num_freqs, device=device).float()
        else:
            raise ValueError(f'unknown modality {self.freqs_for}')

        # 这里我们构造 2D 网格
        t_h = torch.arange(H, device=device)
        t_w = torch.arange(W, device=device)
        if (scale > 1.0): # ensure int for alignment with pretraining
            t_h = (t_h * scale).to(torch.long)
            t_w = (t_w * scale).to(torch.long)


        # einsum 出来后是 [H, dim/2] 和 [W, dim/2]
        freqs_h = torch.einsum('h, f -> h f', t_h, freqs)
        freqs_h = freqs_h.repeat_interleave(2, dim=-1)   # [H, dim]
        freqs_w = torch.einsum('w, f -> w f', t_w, freqs)
        freqs_w = freqs_w.repeat_interleave(2, dim=-1)   # [W, dim]

        # broadcast 成 [H, W, dim] 再拼
        # 对应你的 broadcat((freqs_h[:, None, :], freqs_w[None, :, :]), dim=-1)
        # 其实等效于 concat(h-part, w-part) 但我们可以用加法？不，我们想保持你原代码的拼接行为
        # 原代码是 broadcat([...], dim=-1) 不是简单相加，这里我们忠实还原：
        freqs_h_2d = freqs_h[:, None, :]      # [H, 1, dim]
        freqs_w_2d = freqs_w[None, :, :]      # [1, W, dim]
        # broadcat等价于沿最后一维cat并广播shape匹配
        freqs_hw = torch.cat([
            freqs_h_2d.expand(H, W, -1),
            freqs_w_2d.expand(H, W, -1)
        ], dim=-1)  # [H, W, 2*dim]

        # cos/sin
        return freqs_hw.cos(), freqs_hw.sin()  # [H, W, 2*dim]

    def rotate_half(self, x):
        # same logic as your rotate_half
        x = x.view(*x.shape[:-1], -1, 2)     # (..., d, 2)
        x1, x2 = x.unbind(dim=-1)
        x = torch.stack([-x2, x1], dim=-1)
        return x.view(*x.shape[:-2], -1)

    def forward(self, t, scale=1.0):
        """
        t: [BH, Hc, Wc, Dtotal]
        假设要旋转前半 / 指定子区间的通道，这和原 VisionRotaryEmbedding 的 start_index/end_index 逻辑等价。
        为简单起见，这里直接假设全部 head_dim 都可以旋转（也可以像原版那样用 start_index / rot_dim）
        """
        BH, Hc, Wc, Dtotal = t.shape
        freqs_cos, freqs_sin = self.get_freqs(Hc, Wc, t.device, scale)  # [Hc, Wc, 2*dim]

        rot_dim = freqs_cos.shape[-1]
        assert rot_dim <= Dtotal, "head_dim must be >= rope rot_dim"

        t_left  = t[..., :rot_dim]
        t_right = t[..., rot_dim:]

        t_rot = (t_left * freqs_cos) + (self.rotate_half(t_left) * freqs_sin)
        t_out = torch.cat((t_rot, t_right), dim=-1)

        return t_out
