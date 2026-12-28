"""Writing a story with the model, then tidying it: length, paragraphs, capitals."""
import json
import re
import textwrap
from collections import Counter

import torch

from minigpt.settings import context, data, device, names_file
from minigpt.tokenizer import decode, encode, token_to_id

temperature = 0.7  # low = safe and repetitive, high = wild
top_choices = 20  # only pick from its 20 best guesses
default_words = 150  # story length when no number is given
fewest_words, most_words = 30, 300  # past 300 it starts repeating itself
most_extra = 30  # stop writing this many words past the target, even mid-sentence
words_per_paragraph = 50

SPEECH = {"said", "says", "asked", "asks", "replied", "shouted", "cried", "whispered",
          "exclaimed", "yelled", "called", "answered", "added", "laughed", "giggled"}

# Tokens that contain a new line. A new line means "the story is over".
ending_tokens = [number for token, number in token_to_id.items() if "\n" in token]


def find_names(text):
    # A word counts as a name if it comes after "named", but hardly ever after
    # "the" or "a" (that rules out words like "red": "named red", "the red ball").
    named = Counter(re.findall(r"\bnamed ([a-z]+)", text))
    everywhere = Counter(re.findall(r"[a-z]+", text))
    after_the = Counter(re.findall(r"\b(?:the|a|an|his|her|their|my) ([a-z]+)", text))
    names = {
        name for name, count in named.items()
        if count >= 3 and count / everywhere[name] > 0.005
        and after_the[name] / everywhere[name] < 0.03
        and name not in {"her", "him", "it", "them", "me", "you", "us", "after"}
    }
    return names


def load_names():
    """Names the stories use, such as lily and max, so they get capital letters."""
    if not names_file.exists():
        text = (data / "train.txt").read_text(encoding="utf-8")
        names_file.parent.mkdir(exist_ok=True)
        names_file.write_text(json.dumps(sorted(find_names(text))), encoding="utf-8")
    return set(json.loads(names_file.read_text(encoding="utf-8")))


def sentence_ends(story, strict=True):
    """Where one sentence finishes and the next starts.

    strict: ignore full stops inside speech, so "hi!" lily said. stays one sentence.
    """
    ends = []
    in_speech = False
    for i, character in enumerate(story[:-1]):
        if character == '"':
            in_speech = not in_speech
        if story[i + 1] != " ":
            continue
        finished = character in ".!?" or (character == '"' and story[i - 1] in ".!?")
        if not finished or (strict and in_speech):
            continue
        next_words = story[i + 2 :].replace('"', "").split()[:2]
        if character == '"' and any(word.strip(".,!?") in SPEECH for word in next_words):
            continue  # "hi!" lily said.  <- not a new sentence
        ends.append(i + 1)
    return ends


def count_words(story):
    return len(story.split())


def pick_next(model, out, can_end, temperature=temperature):
    """Ask the model for its scores and pick one of its best guesses."""
    window = torch.tensor([out[-context:]], device=device)
    scores = model(window)[0, -1] / temperature
    if not can_end:
        scores[ending_tokens] = float("-inf")  # not allowed to finish yet
    cut_off = scores.topk(top_choices).values[-1]
    scores[scores < cut_off] = float("-inf")
    return torch.multinomial(scores.softmax(dim=-1), 1).item()


def leeway(words):
    """How far from the target is close enough: about 5%."""
    return max(3, words // 20)


def closest_end(story, words):
    """Cut the story at the full stop closest to `words` words, before or after."""
    for strict in (True, False):  # prefer ends outside speech, if one is close enough
        ends = sentence_ends(story, strict)
        if ends:
            best = min(ends, key=lambda end: abs(count_words(story[:end]) - words))
            if not strict or abs(count_words(story[:best]) - words) <= leeway(words):
                break
    else:
        return story
    story = story[:best]
    if story.count('"') % 2:  # someone is still talking: close the quote
        story += '"'
    return story


@torch.no_grad()
def tell_story(model, start, words=default_words, temperature=temperature):
    """Write about `words` words, ending on the full stop closest to that number."""
    out = encode(start)
    while True:
        story = decode(out)
        written = count_words(story)
        if written >= words + most_extra:
            return closest_end(story, words)  # a very long sentence: stop anyway
        if written >= words:  # past the target: has a sentence ended since?
            ends = sentence_ends(story, strict=False)
            if ends and count_words(story[: ends[-1]]) >= words:
                return closest_end(story, words)
        out.append(pick_next(model, out, written >= words - leeway(words), temperature))
        if "\n" in decode(out[-1:]):  # the model finished the story itself
            return closest_end(decode(out).split("\n")[0] + " ", words).strip()


def add_capitals(text, names):
    text = re.sub(r'^"?[a-z]', lambda m: m[0].upper(), text)
    for end in sentence_ends(text, strict=False):
        text = text[: end + 1] + re.sub(r'^"?[a-z]', lambda m: m[0].upper(), text[end + 1 :])
    text = re.sub(r'([,:] ")([a-z])', lambda m: m[1] + m[2].upper(), text)  # said, "yes
    text = re.sub(r"\bi\b", "I", text)
    if not names:
        return text
    names_pattern = r"\b(" + "|".join(sorted(names)) + r")\b"
    return re.sub(names_pattern, lambda m: m[1].capitalize(), text)


def into_paragraphs(story, names=(), paragraphs=None):
    if paragraphs is None:  # about one paragraph for every 50 words
        paragraphs = max(1, round(count_words(story) / words_per_paragraph))
    ends = sentence_ends(story) or sentence_ends(story, strict=False)
    breaks = []
    for part in range(1, paragraphs):
        target = len(story) * part / paragraphs
        options = [end for end in ends if not breaks or end > breaks[-1]]
        if options:
            breaks.append(min(options, key=lambda end: abs(end - target)))
    pieces = [story[a:b].strip() for a, b in zip([0] + breaks, breaks + [len(story)])]
    return "\n\n".join(textwrap.fill(add_capitals(p, names), width=80) for p in pieces if p)
