"""The GPT itself: token descriptions, transformer blocks and a guess for the next token."""
import torch
from torch import nn

from minigpt.settings import columns, context, how_many_blocks
from minigpt.tokenizer import token_to_id

vocab_size = len(token_to_id)


# ONE BLOCK: look back, then think
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.looking_for = nn.Linear(columns, columns)
        self.offers = nn.Linear(columns, columns)
        self.passes_on = nn.Linear(columns, columns)
        self.think = nn.Sequential(
            nn.Linear(columns, 4 * columns),
            nn.ReLU(),
            nn.Linear(4 * columns, columns),
        )
        self.tidy1 = nn.LayerNorm(columns)
        self.tidy2 = nn.LayerNorm(columns)
        self.forget = nn.Dropout(0.1)

    def attention(self, rows):
        length = rows.shape[1]
        scores = self.looking_for(rows) @ self.offers(rows).transpose(1, 2)
        scores = scores / columns**0.5
        future = torch.ones(length, length, device=rows.device).triu(1).bool()
        scores = scores.masked_fill(future, float("-inf"))
        shares = scores.softmax(dim=-1)
        return shares @ self.passes_on(rows)

    def forward(self, rows):
        rows = rows + self.forget(self.attention(self.tidy1(rows)))
        rows = rows + self.forget(self.think(self.tidy2(rows)))
        return rows


# THE WHOLE MODEL: describe, blocks, guess
class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(vocab_size, columns)
        self.place = nn.Embedding(context, columns)
        self.blocks = nn.Sequential(*[Block() for _ in range(how_many_blocks)])
        self.guess = nn.Linear(columns, vocab_size)

    def forward(self, questions):
        length = questions.shape[1]
        rows = self.table(questions) + self.place(torch.arange(length, device=questions.device))
        rows = self.blocks(rows)
        return self.guess(rows)
