from dataclasses import dataclass

@dataclass
class TransformerConfig:
    # embedding params
    vocab_size: int = 8192
    max_seq_len: int = 512
    tie_embedding: bool = False
    # attention params
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 2
    # FFN params
    d_ff: int = 1408 # rounded 4(2/3*d_model) makes this gpu-friendly as they work in 128-tiles
    activation_function: str = "swiglu"
    # general params
    bias: bool = False
    dropout: float = 0.0
    eps: float=1e-6
    n_layers: int=8
    