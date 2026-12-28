import torch
from torch import nn
import embedding_table
from bpe import encode, decode, id_to_token

torch.manual_seed(0)

text = """the robot walks to the door. the robot opens the door.
the cat walks to the robot. the cat sits on the robot.
the robot likes the cat. the cat likes the warm robot. """.replace("\n", " ")

# 1. YOUR TOKENIZER AND YOUR TABLE
ids, vectors = embedding_table.get_vectors(text)
table = nn.Parameter(torch.tensor(embedding_table.table, dtype=torch.float32))
vocab_size, columns = table.shape

# 2. NEIGHBOURS: 5 tokens -> the next one
context = 5
questions = torch.tensor([ids[i:i + context] for i in range(len(ids) - context)])
answers = torch.tensor(ids[context:])

# 3. ATTENTION: the newest token looks back at all 5
size = 32
place = nn.Parameter(torch.randn(context, columns))
looking_for = nn.Linear(columns, size)
offers = nn.Linear(columns, size)
passes_on = nn.Linear(columns, size)
guess = nn.Linear(size, vocab_size)


def predict(q):
    rows = table[q] + place
    want = looking_for(rows[:, -1:])
    scores = want @ offers(rows).transpose(1, 2) / size ** 0.5
    shares = scores.softmax(dim=-1)
    blend = shares @ passes_on(rows)
    return guess(blend[:, 0]), shares[:, 0]


@torch.no_grad()
def write(start, length=80):
    out = encode(start)
    for _ in range(length):
        scores, _ = predict(torch.tensor([out[-context:]]))
        chances = scores[0].softmax(dim=-1)
        out.append(torch.multinomial(chances, 1).item())
    return decode(out)


print("BEFORE:", write("the robot"))

# 4. TRAINING: PyTorch works out the nudges
numbers = [table, place]
for layer in (looking_for, offers, passes_on, guess):
    numbers += list(layer.parameters())
optimizer = torch.optim.Adam(numbers, lr=0.003)

for step in range(2001):
    scores, _ = predict(questions)
    loss = nn.functional.cross_entropy(scores, answers)
    if step % 400 == 0:
        right = scores.softmax(dim=-1)[range(len(answers)), answers].mean().item()
        print(f"step {step}: {right:.0%} sure of the right answer")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("AFTER: ", write("the robot"))

# 5. WHAT DOES IT LOOK AT?
for start in ("the r", "the c", "he ro"):
    look = encode(start)[-context:]
    scores, shares = predict(torch.tensor([look]))
    best = id_to_token[scores[0].argmax().item()]
    print(f"\nafter {start!r} it guesses {best!r}, looking at:")
    for token, share in zip(look, shares[0].tolist()):
        print(f"  {id_to_token[token]!r}: {share:.0%}")
