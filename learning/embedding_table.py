import numpy as np
from bpe import encode, token_to_id


rng = np.random.default_rng(0)
table = rng.random((len(token_to_id), 3))


def get_vectors(text):
    global table
    ids = encode(text)
    while len(table) < len(token_to_id):
        new_row = rng.random((1, 3))
        table = np.vstack([table, new_row])
    return ids, table[ids]


print("rows before:", len(table))
ids, vectors = get_vectors("bandz")
print("ids:", ids)
print(vectors)
print("rows after: ", len(table))
