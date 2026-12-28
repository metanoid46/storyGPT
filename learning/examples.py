from bpe import encode, id_to_token

ids = encode("banana bandana")

for i in range(len(ids) - 1):
    question = ids[i]
    answer = ids[i + 1]
    print(repr(id_to_token[question]), "->", repr(id_to_token[answer]))
