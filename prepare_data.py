"""Download short stories, tidy them, and split them into train and test."""
import random
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
ALLOWED = set("abcdefghijklmnopqrstuvwxyz .,!?'\"-")
TRAIN_SIZE = 50_000_000  # characters: use every story
TEST_SIZE = 250_000

folder = Path(__file__).parent / "data"
folder.mkdir(exist_ok=True)
raw = folder / "raw_stories.txt"

# 1. DOWNLOAD (only the first time)
if not raw.exists():
    print("downloading about 19 MB...")
    part = folder / "raw_stories.part"
    urllib.request.urlretrieve(URL, part)
    part.replace(raw)

# 2. TIDY: small letters, plain quotes, one story per line
stories = []
seen = set()
skipped = 0
for story in raw.read_text(encoding="utf-8").split("<|endoftext|>"):
    story = story.lower()
    for fancy, plain in {"“": '"', "”": '"', "’": "'", "‘": "'", "–": "-", "—": "-"}.items():
        story = story.replace(fancy, plain)
    story = " ".join(story.split())
    if len(story) < 100 or story in seen or not set(story) <= ALLOWED:
        skipped += 1
        continue
    seen.add(story)
    stories.append(story)

# 3. SPLIT: no story is in both files
random.Random(0).shuffle(stories)


def take(size):
    chosen = []
    total = 0
    while stories and total < size:
        chosen.append(stories.pop())
        total += len(chosen[-1]) + 1
    return chosen


test = take(TEST_SIZE)
train = take(TRAIN_SIZE)
for name, part in (("train", train), ("test", test)):
    content = "\n".join(part) + "\n"
    (folder / f"{name}.txt").write_text(content, encoding="utf-8", newline="\n")
    print(f"{name}: {len(part)} stories, {len(content):,} characters")

print("skipped:", skipped)
print("example:", train[0][:200])
