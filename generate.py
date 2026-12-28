"""Step 3: type how a story starts, and the model finishes it."""
import torch

from minigpt.model import MiniGPT
from minigpt.settings import device, trained
from minigpt.tokenizer import token_to_id
from minigpt.writing import default_words, fewest_words, into_paragraphs, load_names, most_words, tell_story


def load_model():
    if not trained.exists():
        raise SystemExit("No trained model yet. Run: python train.py")
    model = MiniGPT().to(device)
    model.load_state_dict(torch.load(trained, map_location=device))
    return model.eval()


def ask_words():
    while True:
        answer = input(f"How many words? (Enter = {default_words}) ").strip()
        if answer == "":
            return default_words
        if answer.isdigit() and fewest_words <= int(answer) <= most_words:
            return int(answer)
        print(f"Please type a number from {fewest_words} to {most_words}.")


def how_long(story, words):
    """Tell the user how close the story came to the length they asked for."""
    got = len(story.split())
    if got == words:
        return f"({got} words, exactly as asked)"
    side = "over" if got > words else "under"
    return f"({got} words: {abs(got - words)} {side} the {words} you asked for, so it ends on a full sentence)"


def clean_start(text):
    """Small letters and characters the tokenizer knows, single spaces."""
    text = text.lower().strip()
    return " ".join("".join(c for c in text if c in token_to_id).split())


def main():
    model = load_model()
    names = load_names()
    print("\nSTORY GENERATOR  (press Enter on an empty line to stop)")
    while True:
        start = input("\nHow does it start? ").strip()
        if start == "":
            break
        start = clean_start(start)
        if start:
            words = ask_words()
            story = tell_story(model, start, words)
            print("\n" + into_paragraphs(story, names))
            print("\n" + how_long(story, words))
        else:
            print("Please use letters.")


if __name__ == "__main__":
    main()
