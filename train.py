"""Train on a flat tensor of token IDs saved with torch.save.

    python train.py --smoke-test
    python train.py --data tokens.pt --steps 1000 --batch-size 4
"""

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from config import TransformerConfig
from model import TransformerLM


def main():
   pass

if __name__ == "__main__":
    main()
