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
        self.config = config
        # intuition here is that we first create QKV, then we split them up in smaller matrices (ie; Q = [Q_1, Q_, ... Q_{n_heads-1}]) where Q_i: Txd_h ignoring batch_dim
        self.W_Q = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.W_K = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.W_V = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.W_O = nn.Linear(config.d_model, config.d_model, bias=config.bias)
    @staticmethod
    def _apply_rope(x, cos, sin):
        pass
    
    def forward(self,X: torch.Tensor):
        # X is (B,T,d_model)
        # Q = XW_Q, K = XW_K, V = XW_V
        
        # does X @ W_{i}^T
        # all 3 are shape (B,T,d_model)
        Q: torch.Tensor = self.W_Q(X)
        K: torch.Tensor = self.W_K(X)
        V: torch.Tensor = self.W_V(X)
        # split Q into n_heads, KV to n_kv_heads
        B,T,D = Q.shape
        n_heads = self.config.n_heads
        n_kv_heads = self.config.n_kv_heads
        Q = Q.reshape(B,T,n_heads,self.d_h).transpose(1,2)
        K = K.reshape(B,T,n_kv_heads, self.d_h).transpose(1,2)
        V = V.reshape(B,T,n_kv_heads, self.d_h).transpose(1,2)
        # apply RoPE encodings to QK
        # perform softmax(QK^T/sqrt(d_h) + M) @ V, make sure KV are being shared
        # concat into output matrix and project
        pass
class FFN(nn.Module):
    def __init__(self, config: TransformerConfig):
        super(FFN, self).__init__()
        # Swish(xW_up) = xW_up * sigmoid(xW_up)
        # SwiGLU = (Swish(xW_up) * xW_gate)W_down
        self.W_up = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.W_down = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.W_gate = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
    
    def forward(self, X):
        # Pass X through hidden layer
        # z_up = XW_up
        # z_gate = XW_gate
        # activation function
        # h = SwiGLU(z_up) = (Swish(z_up)*z_gate
        # output = hW_down
        pass
    
class RMSNorm(nn.Module):
    def __init__(self, config: TransformerConfig):
        super(RMSNorm, self).__init__()
        

class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig):
        super(TransformerBlock, self).__init__()
        pass
    def forward(self, X):
        # 1.) RMSNorm
        # 2.) Do Self Attention
        # 3.) RMSNorm again
        # 4.) Add residual
        # 5.) RMSNorm
        # 6.) FFN
        # 7.) RMSNorm
        # 8.) Residual
        pass
    
class TransformerLM(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        pass
    
    def forward(self,X):
        # 1.) turn into token embeddings
        # 2.) pass through N transformerblocks
        # 3.) final RMSNorm
        # 4.) LM Head
        # 5. Return Logits
        pass