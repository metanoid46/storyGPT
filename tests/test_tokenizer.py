from minigpt.tokenizer import decode, encode, token_to_id


def test_text_comes_back_the_same():
    text = 'once upon a time, lily said, "hello!"\nthe end.'
    assert decode(encode(text)) == text


def test_pieces_make_text_shorter():
    text = "once upon a time, there was a little girl named lily."
    assert len(encode(text)) < len(text) / 2


def test_known_text_adds_no_new_tokens():
    size = len(token_to_id)
    encode("the cat and the dog played in the park.")
    assert len(token_to_id) == size
