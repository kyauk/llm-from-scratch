plan of attack is to a v1,v2 LLM

v1 is going to be a Vanilla Transformer, V2 will be based upon Llama3, and if time permits during the school year will look at implementing Nemotron-Flash inspired LLM. And if further curiousity exists, work multi-modality into it, and work my way up to Kimi-K3!

| Component | V1 · Working baseline | V2 · Llama 3 style |
| - | - | - |
| Position | fixed sinusoidal vectors added to token embeddings | RoPE |
| Normalization | LayerNorm | RMSNorm |
| Feedforward network | Two projections w/ ReLU | Three projections w/ SwiGLU |
| Attention | Causal GQA, 4 query heads per KV head | Same |
| Residuals | Pre-norm before each sublayer, final norm before logits | Same placement |
| Trainable parameters | | |

## Configuration

Llama 3 8B is included for reference.

| Hyperparameter | Llama 3 8B | Micro V1 | Micro V2 |
| - | -: | -: | -: |
| `vocab_size` | 128,256 | 8,192 | 8,192 |
| `d_model` | 4,096 | 512 | 512 |
| `n_layers` | 32 | 8 | 8 |
| `n_heads` | 32 | 8 | 8 |
| `n_kv_heads` | 8 | 2 | 2 |
| `head_dim` | 128 | 64 | 64 |
| `d_ff` | 14,336 | 1,792 | 1,792 |
| `max_seq_len` | 8,192 | 512 | 512 |
| `rope_theta` (V2 only) | 500,000 | — | 500,000 |
| `norm_eps` | 1e-5 | 1e-5 | 1e-5 |
| `dropout` | 0.0 | 0.0 | 0.0 |
| `bias` (linear projections) | False | False | False |
| `tie_embeddings` | False | False | False |

## Optimizer and learning rate schedule

| Setting | Micro V1 and V2 starting values |
| - | - |
| Optimizer | AdamW |
| Peak learning rate | `3e-4` |
| `beta1` | `0.9` |
| `beta2` | `0.95` |
| `eps` | `1e-8` |
| Weight decay | `0.1` |
| Gradient clipping (max global norm) | `1.0` |
| Warmup | First 2% of optimizer steps |
| Learning rate schedule | Cosine decay after warmup |
| Minimum learning rate | `3e-5` |

## Tensor shapes

`B` is batch size, `T` sequence length, `D` model width, `H` query heads, `G` key/value heads, `d` head width, `F` FFN width and `V` vocabulary size.

| Tensor | V1 · Full-sequence shape | Micro V1 | V2 · Full-sequence shape | Micro V2 |
| - | - | - | - | - |
| Token IDs | | | | |
| Embeddings and residual stream | | | | |
| Q after splitting heads | | | | |
| K and V, each before sharing | | | | |
| Attention scores, if materialized | | | | |
| Projected attention output | | | | |
| FFN up projection and V2 gate, each | | | | |
| Decoder block output | | | | |
| Logits | | | | |

## References

- [Meta's Llama 3 implementation](https://github.com/meta-llama/llama3/blob/main/llama/model.py)

- [Llama 3 8B configuration](https://huggingface.co/NousResearch/Meta-Llama-3-8B/blob/main/config.json)
