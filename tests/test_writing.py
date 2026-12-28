import pytest
import torch

from minigpt.settings import trained
from minigpt.writing import add_capitals, closest_end, into_paragraphs, sentence_ends, tell_story


def test_speech_does_not_start_a_new_sentence():
    assert len(sentence_ends('"hi!" lily said. "bye." the dog barked.')) == 2


def test_capitals_for_sentences_speech_and_names():
    text = 'lily ran. "hi!" lily said. tom said, "yes. i can."'
    assert add_capitals(text, {"lily", "tom"}) == 'Lily ran. "Hi!" Lily said. Tom said, "Yes. I can."'


def test_three_paragraphs():
    story = " ".join(f"this is sentence {n}." for n in range(9))
    assert len(into_paragraphs(story, paragraphs=3).split("\n\n")) == 3


def test_one_paragraph_per_fifty_words():
    story = " ".join("this is a short sentence." for _ in range(30))  # 150 words
    assert len(into_paragraphs(story).split("\n\n")) == 3


def test_cuts_at_the_closest_full_stop():
    story = "one two three. four five six seven. eight nine ten eleven twelve. "
    assert closest_end(story, 8) == "one two three. four five six seven."  # 7 words beats 12


def test_closes_an_open_quote():
    story = 'lily said, "i like it. it is red. it is big. '
    assert closest_end(story, 7) == 'lily said, "i like it. it is red."'


@pytest.mark.skipif(not trained.exists(), reason="needs the trained model")
@pytest.mark.parametrize("words", [40, 150])
def test_story_is_as_long_as_asked(words):
    from generate import load_model
    torch.manual_seed(0)
    story = tell_story(load_model(), "lily found a magic door", words)
    assert abs(len(story.split()) - words) <= words // 10 + 5
    assert story.rstrip('"')[-1] in ".!?"  # ends with a full sentence
