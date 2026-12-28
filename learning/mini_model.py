import numpy as np
import embedding_table
from bpe import encode, decode

text = """the robot walks to the door. the robot opens the door.
the cat walks to the robot. the cat sits on the robot.
the robot likes the cat. the cat likes the warm robot. """.replace("\n", " ")

# 1. YOUR TOKENIZER AND YOUR TABLE
ids, vectors = embedding_table.get_vectors(text)
table = embedding_table.table
vocab_size, columns = table.shape

# 2. NEIGHBOURS: 5 tokens -> the next one
context = 5
questions = np.array([ids[i : i + context] for i in range(len(ids) - context)])
answers = np.array(ids[context:])

# 3. THE PART THAT GUESSES
rng = np.random.default_rng(0)
weights = rng.normal(size=(context * columns, vocab_size)) * 0.1


def predict(q):
    rows = table[q].reshape(len(q), -1)
    scores = rows @ weights
    scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    return rows, scores / scores.sum(axis=1, keepdims=True)


def write(start, length=80):
    out = encode(start)
    for _ in range(length):
        _, chances = predict(np.array([out[-context:]]))
        out.append(int(rng.choice(vocab_size, p=chances[0])))
    return decode(out)


print("BEFORE:", write("the robot"))

# 4. TRAINING: guess, check, nudge, repeat
for step in range(2001):
    rows, chances = predict(questions)
    if step % 400 == 0:
        right = chances[np.arange(len(answers)), answers].mean()
        print(f"step {step}: {right:.0%} sure of the right answer")
    error = chances
    error[np.arange(len(answers)), answers] -= 1
    row_nudge = (error @ weights.T).reshape(len(answers), context, columns)
    weights -= 0.5 * rows.T @ error / len(answers)
    np.subtract.at(table, questions, 0.5 * row_nudge / len(answers))

print("AFTER: ", write("the robot"))
