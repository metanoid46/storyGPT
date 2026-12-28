# Mini GPT from scratch

A small GPT-style language model that writes children's stories, built step by
step from an empty file: tokenizer, embeddings, attention, transformer blocks,
training and text generation. Everything except PyTorch's basic building
blocks is written by hand, so every part can be read and explained.

```
How does it start? lily found a magic door

Lily found a magic door and a magic wand. Lily's mom came outside and saw the
cricket. She had some magic wand and some paper. She said, "I have a tea party!"
Lily and mom heard a loud noise. They ran to the door and saw a man with the
magic wand and some snacks. ...

From that day on, they became good friends and would often follow them together.
```

It writes fluent, simple English and finishes its stories, but it doesn't keep
track of the plot (see [Limitations](#limitations)).

## How it works

```
text --> tokenizer --> token ids --> embeddings --> 6 transformer blocks --> next-token chances --> pick one, repeat
```

| Part | File | What it does |
|---|---|---|
| Tokenizer | `minigpt/bpe.py`, `minigpt/tokenizer.py` | Byte-pair encoding written from scratch: counts neighbouring pairs, merges the most common, repeats. Trained on the stories, it learns 1,000 pieces such as `the `, `little girl named ` and `once upon a time, there was a `. |
| Model | `minigpt/model.py` | Token and position embeddings, 6 blocks of causal self-attention plus a feed-forward layer (with residual connections, layer norm and dropout), then a layer that scores every possible next token. |
| Training | `train.py` | Random batches of 128-token windows, cross-entropy loss, AdamW, a learning rate that slowly decreases, and gradient clipping. It keeps the version that does best on stories it has never seen. |
| Writing | `minigpt/writing.py`, `generate.py` | Picks the next token from the model's 20 best guesses (temperature 0.7) and ends the story at the full stop closest to the length you ask for (30 to 300 words). It then splits the story into paragraphs, about one per 50 words, and puts the capital letters back. |

## Project layout

```
StoryGPT/
├── prepare_data.py     1. download the stories and split them into train / test
├── train.py            2. train the model
├── generate.py         3. write stories in the terminal
├── app.py              or on a web page (Gradio)
├── minigpt/            the code the three scripts share
│   ├── settings.py     model size and folders
│   ├── bpe.py          byte-pair encoding
│   ├── tokenizer.py    the tokenizer, trained on the stories
│   ├── model.py        the transformer
│   └── writing.py      choosing tokens, length rules, paragraphs, capitals
├── models/             the trained model, tokenizer pieces and names
├── tests/              checks for the tokenizer, the model and the writing rules
├── learning/           the earlier steps, in the order they were built
└── data/               downloaded stories (made by prepare_data.py, not uploaded)
```

## What's written from scratch, and what comes from libraries

No pretrained weights, no ready-made tokenizer and no ready-made transformer:
the model starts from random numbers and learns everything from the stories.

**Written from scratch for this project**

| Part | Where | Notes |
|---|---|---|
| BPE tokenizer | `minigpt/bpe.py`, `minigpt/tokenizer.py` | Pair counting, merging, encoding and decoding in plain Python. No `tokenizers` or `tiktoken`. |
| Self-attention | `Block.attention` in `minigpt/model.py` | Queries, keys and values, scaling by the square root of the width, the causal mask (so it can't see the future) and the weighted blend. No `nn.MultiheadAttention` or `nn.Transformer`. It uses a single head. |
| Transformer block and model | `Block`, `MiniGPT` in `minigpt/model.py` | How the pieces are put together: layer norm before each part, residual connections, a feed-forward layer 4 times as wide, 6 blocks, token and position embeddings. |
| Training loop | `train.py` | Random 128-token windows, the learning-rate schedule (cosine, down to 10%), checks on unseen stories, keeping the best version. |
| Writing the story | `minigpt/writing.py` | Temperature, top-20 sampling, length control, choosing the closest full stop, closing open quotes, paragraphs, capital letters and finding character names. |
| Data preparation | `prepare_data.py` | Download, cleaning, removing duplicates and a fixed train / test split. |
| Gradients by hand | `learning/mini_model.py` | The early NumPy model works out its own nudges (the softmax and cross-entropy gradient) with no automatic gradients. |

**From libraries**

| Library | Used for |
|---|---|
| [PyTorch](https://pytorch.org) | Tensors and GPU maths; building blocks (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.ReLU`, `nn.Dropout`); `softmax` and `cross_entropy`; automatic gradients (`loss.backward()`); the AdamW optimiser, gradient clipping and the scheduler that applies the learning-rate rule; saving and loading the model; random sampling (`torch.multinomial`). |
| [NumPy](https://numpy.org) | Arrays and maths in the early `learning/` steps. |
| [Gradio](https://gradio.app) | The web page in `app.py`. |
| [pytest](https://pytest.org) | Running the tests. |
| Python standard library | Files and folders (`pathlib`, `json`), downloading (`urllib`), text tidying (`re`, `textwrap`), counting words (`collections.Counter`), shuffling (`random`), encoding the stories in parallel (`concurrent.futures`). |

**Data:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
downloaded as a plain text file (see [Credits](#credits)).

## Results

Trained on an RTX 3050 laptop GPU (4 GB) in about 23 minutes.

| | Version 1 | Version 2 (this one) |
|---|---|---|
| Training text | 5.0M characters | 17.5M characters |
| Tokenizer pieces | 200 | 1,000 |
| Model | 4 blocks, 192 wide, 1.7M weights | 6 blocks, 256 wide, 4.9M weights |
| Loss per character on unseen stories | 0.805 | **0.631** (22% lower) |

The loss is measured per character, not per token, because the two versions
use different tokenizers: a token in version 2 covers more text, so per-token
numbers can't be compared directly. Both versions were scored on the same 287
held-out stories, which they never trained on.
The same stories were also used to pick the best checkpoint during training, so
the score is slightly optimistic; a third, untouched set would make it exact.

## Run it

Requires Python 3.11+ and PyTorch (a GPU is optional for writing stories).

```bash
pip install -r requirements.txt
python app.py         # a web page: open the address it prints, usually http://127.0.0.1:7860
python generate.py    # or the same thing in the terminal
```

The web page has a length slider and a **creativity (temperature)** slider. Low
values give safe, repetitive stories; high values give surprising ones that
turn into nonsense, so you can see what temperature does to a language model.

It also asks how many words you'd like (30 to 300, or Enter for 150). The model
can't count, so the code around it does: it doesn't let the story end until it's
within about 5% of that length, then stops at the closest full stop, a few words
over or under, and tells you which.

The trained model is included in `models/story_gpt.pt`, so it starts writing
straight away. Write the start of a story, not a request: `max and sam went to
the beach` works better than `a story about the beach`. Use small letters; the
stories it learned from have no capitals.

To train it yourself:

```bash
python prepare_data.py   # downloads TinyStories (19 MB) and splits train / test
python train.py          # about 23 minutes on a 4 GB laptop GPU; much slower on a CPU
```

`train.py` replaces `models/story_gpt.pt`. To learn new tokenizer pieces,
delete `models/tokenizer.json` first.

To run the tests:

```bash
python -m pytest tests
```

## The learning path

The `learning/` folder keeps the earlier steps, in the order they were built.
Each one runs on its own; see [learning/README.md](learning/README.md).

## Limitations

- **No plot memory.** It knows what stories sound like, not what makes sense:
  in one story Lily "picked up" a magic door.
- **Small vocabulary.** Only small letters and basic punctuation; it has never
  seen digits or capitals.
- **Paragraphs are added afterwards.** Each training story was one line, so the
  model doesn't know about paragraphs. They are added for readability. The
  minimum length, though, really does change what it writes.
- **It continues text; it doesn't follow instructions.** That needs a further
  training stage on example requests and replies, which this project doesn't do.

## Credits

- Training data: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
  by Ronen Eldan and Yuanzhi Li ([paper](https://arxiv.org/abs/2305.07759)),
  licensed under CDLA-Sharing-1.0.
- Built while learning how language models work, with Claude (Anthropic) as a
  tutor that explained each step and helped write and test parts of the code.
