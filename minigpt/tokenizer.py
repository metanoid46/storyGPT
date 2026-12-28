"""The story tokenizer: the BPE from bpe.py, trained on the stories."""
import json

from minigpt.bpe import add_token, count_pairs, decode, encode, find_best
from minigpt.bpe import id_to_token, merge, merges, token_to_id, tokenize
from minigpt.settings import data, tokenizer_file

how_many_pieces = 1000


def start_fresh():
    token_to_id.clear()
    id_to_token.clear()
    merges.clear()


def learn():
    """Learn the pieces from the stories (about a minute), then save them."""
    print(f"learning {how_many_pieces} pieces, only once...")
    text = (data / "train.txt").read_text(encoding="utf-8")
    start_fresh()
    for character in sorted(set(text)):  # every character gets a number
        add_token(character)
    tokens = list(text[:200_000])
    for _ in range(how_many_pieces):
        best = find_best(count_pairs(tokens))
        tokens = merge(tokens, best)
        merges.append(best)
        add_token(best[0] + best[1])
    every_token = [id_to_token[number] for number in range(len(id_to_token))]
    tokenizer_file.parent.mkdir(exist_ok=True)
    tokenizer_file.write_text(json.dumps({"tokens": every_token, "merges": merges}), encoding="utf-8")


def load():
    """Load the saved pieces, with exactly the same numbers as before."""
    tokenizer = json.loads(tokenizer_file.read_text(encoding="utf-8"))
    start_fresh()
    for token in tokenizer["tokens"]:
        add_token(token)
    merges.extend(tuple(pair) for pair in tokenizer["merges"])


if tokenizer_file.exists():
    load()
else:
    learn()


def encode_stories(text):
    """encode() for helper processes: importing this file loads the pieces first."""
    return encode(text)

if __name__ == "__main__":
    sentence = "once upon a time, there was a little girl named lily."
    ids = encode(sentence)
    print("vocab:", len(token_to_id))
    print("letters:", len(sentence), " tokens:", len(ids))
    print(tokenize(sentence))
    print("same text back:", decode(ids) == sentence)
