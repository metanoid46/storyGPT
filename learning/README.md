# The learning path

The steps that led to the mini GPT, in the order they were built. Run each one
from this folder, for example `python attention.py`.

| Step | File | Idea |
|---|---|---|
| 1 | `tokenizer.py` | Text to numbers and back, one character at a time. Try `python tokenizer.py hello there`. |
| 2 | `bpe.py` | Byte-pair encoding: join the most common neighbouring pair, repeat. |
| 3 | `embeddings.py` | Words as lists of numbers; similar words are close together. |
| 4 | `embedding_table.py` | A table with one row per token, looked up by token number. |
| 5 | `examples.py` | Training examples: each token, and the token that follows it. |
| 6 | `nudge.py` | The core of training: guess, measure the error, move a little closer. |
| 7 | `mini_model.py` | A first model that learns to write, in NumPy, with the maths written out. |
| 8 | `attention.py` | Attention: each word decides which other words to look at. |
| 9 | `attention_model.py` | The first model with learned attention, now in PyTorch. |

`bpe.py` here is the original version, trained on "banana bandana". The project
uses the same functions, trained on the stories (`minigpt/bpe.py`).
