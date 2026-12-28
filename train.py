"""Step 2: train the model on the stories (about 23 minutes on a 4 GB laptop GPU)."""
import math
from concurrent.futures import ProcessPoolExecutor

import torch
from torch import nn

from minigpt.model import MiniGPT
from minigpt.settings import context, data, device, trained
from minigpt.tokenizer import encode_stories

steps = 9000


# 1. STORIES -> NUMBERS (saved, so it only happens once)
def load_ids(name):
    saved = data / f"{name}_ids.pt"
    if not saved.exists():
        print(f"turning {name}.txt into numbers, only once...")
        stories = (data / f"{name}.txt").read_text(encoding="utf-8").splitlines(keepends=True)
        parts = ["".join(stories[i::8]) for i in range(8)]
        with ProcessPoolExecutor(8) as workers:  # 8 at once, much faster
            ids = [n for part in workers.map(encode_stories, parts) for n in part]
        torch.save(torch.tensor(ids), saved)
    return torch.load(saved).to(device)


# 2. OPEN AT MANY RANDOM PLACES
def get_batch(ids, how_many):
    starts = torch.randint(len(ids) - context - 1, (how_many, 1), device=device)
    places = starts + torch.arange(context, device=device)
    return ids[places], ids[places + 1]


def get_loss(model, ids, how_many=64):
    questions, answers = get_batch(ids, how_many)
    scores = model(questions)
    return nn.functional.cross_entropy(scores.flatten(0, 1), answers.flatten())


@torch.no_grad()
def check(model, ids):
    model.eval()
    average = sum(get_loss(model, ids).item() for _ in range(20)) / 20
    model.train()
    return average


# 3. TRAIN, and keep the version that does best on unseen stories
def train():
    train_ids, test_ids = load_ids("train"), load_ids("test")
    model = MiniGPT().to(device)
    trained.parent.mkdir(exist_ok=True)
    print("weights:", f"{sum(p.numel() for p in model.parameters()):,}", "on", device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = float("inf")
    slow_down = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.1 + 0.9 * (1 + math.cos(math.pi * step / steps)) / 2
    )

    for step in range(steps + 1):
        if step % 500 == 0:
            unseen = check(model, test_ids)
            print(f"step {step}: train {check(model, train_ids):.2f}, unseen {unseen:.2f}")
            if unseen < best:
                best = unseen
                torch.save(model.state_dict(), trained)
        loss = get_loss(model, train_ids)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        slow_down.step()

    print("saved the best version, unseen loss", round(best, 2))


if __name__ == "__main__":
    train()
