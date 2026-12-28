import numpy as np
from embeddings import words


def attention(looking, sentence):
    scores = []
    for word in sentence:
        scores.append(words[looking] @ words[word] / 50)

    chances = np.exp(scores) / np.exp(scores).sum()

    blend = np.zeros(3)
    for word, chance in zip(sentence, chances):
        print(f"{looking} looks at {word}: {chance:.0%}")
        blend = blend + chance * words[word]
    return blend


print()
print("blend:", attention("puppy", ["cat", "laptop", "dog"]).round(1))
print()
print("blend:", attention("phone", ["cat", "laptop", "dog"]).round(1))
print()
attention("puppy", ["laptop", "phone"])
