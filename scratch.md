# LLM from Scratch

V1 is a vanilla Transformer with GQA. V2 is based on Llama 3. If time permits, do Nemotron-Flash based architecture, and add multimodality.

## Architecture

| Component | V1 | V2 |
| --- | --- | --- |
| Position | Sinusoidal | RoPE |
| Normalization | LayerNorm | RMSNorm |
| FFN | ReLU | SwiGLU |
| Attention | Causal GQA | Causal GQA |
| Residuals | Pre-norm | Pre-norm |
| Parameters | 28.33M | 35.66M |

## Configuration

| Hyperparameter | Llama 3 8B | V1 | V2 |
| --- | ---: | ---: | ---: |
| `vocab_size` | 128256 | 8192 | 8192 |
| `d_model` | 4096 | 512 | 512 |
| `n_layers` | 32 | 8 | 8 |
| `n_heads` | 32 | 8 | 8 |
| `n_kv_heads` | 8 | 2 | 2 |
| `head_dim` | 128 | 64 | 64 |
| `d_ff` | 14336 | 1792 | 1792 |
| `max_seq_len` | 8192 | 512 | 512 |
| `rope_theta` | 500000 | — | 500000 |
| `norm_eps` | 1e-5 | 1e-5 | 1e-5 |
| `dropout` | 0.0 | 0.0 | 0.0 |
| `bias` | False | False | False |
| `tie_embeddings` | False | False | False |

## Training

| Hyperparameter | V1 & V2 |
| --- | ---: |
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| Betas | (0.9, 0.95) |
| Epsilon | 1e-8 |
| Weight decay | 0.1 |
| Gradient clipping | 1.0 |
| Warmup | 2% |
| LR schedule | Cosine decay |
| Minimum LR | 3e-5 |

## Tensor Shapes

B = batch size, T = sequence length, D = model width, H = query heads,
G = KV heads, d = head dimension, F = FFN width, V = vocabulary size.

| Tensor | Shape | V1 | V2 |
| --- | --- | --- | --- |
| Token IDs | (B,T) | (B,T) | (B,T) |
| Embeddings | (B,T,D) | (B,T,512) | (B,T,512) |
| Q | (B,T,Hd) | (B,T,512) | (B,T,512) |
| K, V | (B,T,Gd) | (B,T,128) | (B,T,128) |
| Q after splitting | (B,T,H,d) | (B,T,8,64) | (B,T,8,64) |
| K, V after splitting | (B,T,G,d) | (B,T,2,64) | (B,T,2,64) |
| Q after transpose | (B,H,T,d) | (B,8,T,64) | (B,8,T,64) |
| K, V after transpose | (B,G,T,d) | (B,2,T,64) | (B,2,T,64) |
| Attention scores | (B,H,T,T) | (B,8,T,T) | (B,8,T,T) |
| Attention weights | (B,H,T,T) | (B,8,T,T) | (B,8,T,T) |
| Attention output | (B,H,T,d) | (B,8,T,64) | (B,8,T,64) |
| Concatenated heads | (B,T,Hd) | (B,T,512) | (B,T,512) |
| Projected output | (B,T,D) | (B,T,512) | (B,T,512) |
| FFN up | (B,T,F) | (B,T,1792) | (B,T,1792) |
| FFN gate | (B,T,F) | — | (B,T,1792) |
| FFN down | (B,T,D) | (B,T,512) | (B,T,512) |
| Decoder block output | (B,T,D) | (B,T,512) | (B,T,512) |
| Logits | (B,T,V) | (B,T,8192) | (B,T,8192) |

## Weight Shapes

Using the convention Y = XW.

| Weight | Shape | V1 | V2 |
| --- | --- | --- | --- |
| Token embeddings | (V,D) | (8192,512) | (8192,512) |
| W_Q | (D,Hd) | (512,512) | (512,512) |
| W_K | (D,Gd) | (512,128) | (512,128) |
| W_V | (D,Gd) | (512,128) | (512,128) |
| W_O | (Hd,D) | (512,512) | (512,512) |
| W_up | (D,F) | (512,1792) | (512,1792) |
| W_gate | (D,F) | — | (512,1792) |
| W_down | (F,D) | (1792,512) | (1792,512) |
| LM head | (D,V) | (512,8192) | (512,8192) |