import torch

from minigpt.model import MiniGPT, vocab_size


def test_one_score_per_token():
    model = MiniGPT().eval()
    questions = torch.randint(vocab_size, (2, 10))
    assert model(questions).shape == (2, 10, vocab_size)


def test_no_peeking_at_later_tokens():
    """Changing tokens 15 onwards must not change the guesses for tokens 0 to 14."""
    torch.manual_seed(0)
    model = MiniGPT().eval()
    questions = torch.randint(vocab_size, (1, 20))
    changed = questions.clone()
    changed[0, 15:] = (changed[0, 15:] + 1) % vocab_size
    with torch.no_grad():
        before, after = model(questions), model(changed)
    assert torch.allclose(before[0, :15], after[0, :15], atol=1e-5)
    assert not torch.allclose(before[0, 15:], after[0, 15:])
