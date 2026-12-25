import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import TransformerConfig

def precompute_rope_freqs(d_h,max_seq_len,base=10000.0):
    assert d_h % 2 == 0
    # compute frequencies
    indices = torch.arange(0,d_h,2, dtype=torch.float32)
    theta = torch.pow(base, (-indices / d_h))
    # generate positions
    pos = torch.arange(0,max_seq_len, dtype=torch.float32)
    # compute angles
    phi = torch.outer(pos, theta)
    return torch.cos(phi), torch.sin(phi)

def apply_rope(x: torch.Tensor,cos,sin):
    # extract even and odd indices
    x_even = x[:,:,:,0::2]
    x_odd = x[:,:,:,1::2]
    # apply the rotations
    even_rot = x_even * cos - x_odd * sin
    odd_rot = x_even * sin + x_odd * cos
    # interleave coordinates
    rot = torch.stack((even_rot, odd_rot), dim=-1).flatten(-2)
    return rot
class RMSNorm(nn.Module):
    def __init__(self, dim: int, config: TransformerConfig):
        super(RMSNorm, self).__init__()
        self.eps = config.eps
        self.weight = nn.Parameter(torch.ones(dim))
    def _norm(self,x):
        return x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True,) + self.eps)
    def forward(self,x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

class SelfAttention(nn.Module):
    def __init__(self, config: TransformerConfig):
        super(SelfAttention, self).__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.d_h = config.d_model // config.n_heads
        self.max_seq_len = config.max_seq_len
        self.config = config
        # intuition here is that we first create QKV, then we split them up in smaller matrices (ie; Q = [Q_1, Q_, ... Q_{n_heads-1}]) where Q_i: Txd_h ignoring batch_dim
        self.W_Q = nn.Linear(
            config.d_model, self.n_heads * self.d_h, bias=config.bias
            )
        self.W_K = nn.Linear(
            config.d_model, self.n_kv_heads * self.d_h, bias=config.bias
            )
        self.W_V = nn.Linear(
            config.d_model, self.n_kv_heads * self.d_h, bias=config.bias
            )
        self.W_O = nn.Linear(
            config.d_model, config.d_model, bias=config.bias
            )
   
    
    def forward(self,X: torch.Tensor, cos, sin):
        # X is (B,T,d_model)
        # Q = XW_Q, K = XW_K, V = XW_V
        
        # does X @ W_{i}^T
        Q: torch.Tensor = self.W_Q(X)
        K: torch.Tensor = self.W_K(X)
        V: torch.Tensor = self.W_V(X)
        
        # split Q into n_heads, KV to n_kv_heads, we can reuse B,T since these are same all throughout
        B,T,D = Q.shape
        n_heads = self.config.n_heads
        n_kv_heads = self.config.n_kv_heads
        Q = Q.reshape(B,T,n_heads,self.d_h).transpose(1,2)
        K = K.reshape(B,T,n_kv_heads, self.d_h).transpose(1,2)
        V = V.reshape(B,T,n_kv_heads, self.d_h).transpose(1,2)
        
        # apply RoPE encodings to QK
        Q, K = apply_rope(Q, cos, sin), apply_rope(K, cos, sin)
        # perform softmax(QK^T/sqrt(d_h) + M) @ V, make sure KV are being shared
        r = self.n_heads // self.n_kv_heads
        Q_grouped = Q.reshape(B, self.n_kv_heads, r, T, self.d_h)
        # reshape KV to match the group reshape
        K = K.unsqueeze(2) # (B,n_kv_heads,1,T,d_h)
        V = V.unsqueeze(2) # same as above
        
        scores = Q_grouped @  K.transpose(-2,-1) / math.sqrt(self.d_h) # (B,n_kv_heads,R,T,T)
        # create & apply masking
        mask = torch.tril(torch.ones(T,T,device=X.device))
        mask = mask.masked_fill(mask==0, float("-inf"))
        mask = mask.masked_fill(mask==1,0.0)
        scores += mask
        # normalize horizontally
        P = F.softmax(scores,dim=-1)
        out = P @ V # (B, n_kv_heads, R, T, d_h)
        
        # flatten output and return out @ W_O
        out = out.reshape(B, n_kv_heads*r, T,self.d_h)
        # tranpose to make sure tokens stay together
        out = out.transpose(1,2)
        out = out.flatten(2)
        
        return self.W_O(out)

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
        z_up = self.W_up(X)
        z_gate = self.W_gate(X)
        # activation function
        # h = SwiGLU(z_up) = (Swish(z_up)*z_gate
        h = F.silu(z_up) * z_gate
        return self.W_down(h)

class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig):
        super(TransformerBlock, self).__init__()
        self.d_h = d_h = config.d_model // config.n_heads
        self.pre_attn_norm = RMSNorm(config.d_model, config)
        self.post_attn_norm = RMSNorm(config.d_model, config)
        self.pre_ffn_norm = RMSNorm(config.d_model, config)
        self.post_ffn_norm = RMSNorm(config.d_model, config)
        self.attention = SelfAttention(config)
        self.ffn = FFN(config)
    def forward(self, X, cos, sin):
        # H = X + Norm_post(Attention(Norm_pre(X)))
        H = X + self.post_attn_norm(self.attention(self.pre_attn_norm(X), cos, sin))
        Y = H + self.post_ffn_norm(self.ffn(self.pre_ffn_norm(H)))
        return Y
    
class TransformerLM(nn.Module):
    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, config: TransformerConfig):
        super().__init__()
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        self.config = config
        d_h = config.d_model // config.n_heads
        # precompute RoPE tables 
        cos, sin = precompute_rope_freqs(d_h, config.max_seq_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, config)
        self.LMHead = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embedding:
            self.LMHead.weight = self.token_embedding.weight
        
    def forward(self,X):
        # 1.) turn token IDS into token embeddings
        B,T = X.shape
        X = self.token_embedding(X)
        cos, sin = self.cos[:T], self.sin[:T]
        # 2.) pass through N transformerblocks
        for layer in self.layers:
            X = layer(X, cos, sin)
        # 3.) final RMSNorm
        X = self.norm(X)
        # 4.) LM Head
        logits = self.LMHead(X)
        # 5. Return Logits
        return logits
