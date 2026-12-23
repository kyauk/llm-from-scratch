import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import TransformerConfig


class SelfAttention(nn.Module):
    def __init__(self, config: TransformerConfig):
        super(SelfAttention, self).__init__()
        self.d_h = config.d_model // config.n_heads
        # intuition here is that we first create QKV, then we split them up in smaller matrices (ie; Q = [Q_1, Q_, ... Q_{n_heads-1}]) where Q_i: Txd_h ignoring batch_dim
        self.W_Q = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.W_K = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.W_V = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.W_O = nn.Linear(config.d_model, config.d_model, bias=config.bias)

    def forward(self,X):
        # Q = XW_Q, K = XW_K, V = XW_V
        # split Q into n_heads, KV to n_kv_heads
        # apply RoPE encodings to QK
        # perform softmax(QK^T/sqrt(d_h) + M) @ V, make sure KV are being shared
        # concat into output matrix and project
        pass


class FFN(nn.Module):
    def __init__(self):
        pass
    
    def forward():
        pass

class TransformerBlock(nn.Module, c):
    def __init__(self, config: TransformerConfig):
        super(TransformerBlock, self).__init__()
        self.pe = nn.Parameter(torch.randn(config.max_seq_len, config.d_model))
        pass
    def forward():
        pass