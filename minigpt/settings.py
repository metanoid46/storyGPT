"""Sizes and folders shared by every part of the project."""
from pathlib import Path

import torch

# Model size. Changing any of these needs a newly trained model: python train.py
context = 128  # tokens the model can see at once
columns = 256  # numbers that describe each token
how_many_blocks = 6  # transformer blocks, one on top of the other

device = "cuda" if torch.cuda.is_available() else "cpu"

root = Path(__file__).resolve().parent.parent
data = root / "data"  # downloaded stories (not uploaded to GitHub)
models = root / "models"  # what training makes (uploaded)

trained = models / "story_gpt.pt"
tokenizer_file = models / "tokenizer.json"
names_file = models / "names.json"
