text = "banana bandana"
token_to_id = {}
id_to_token = {}


def count_pairs(tokens):
    """Count how often each pair of neighbours appears."""
    counts = {}
    for i in range(len(tokens) - 1):
        pair = (tokens[i], tokens[i + 1])
        if pair in counts:
            counts[pair] = counts[pair] + 1
        else:
            counts[pair] = 1
    return counts


def find_best(counts):
    """Return the pair with the highest count."""
    best_pair = None
    best_count = 0
    for pair, count in counts.items():
        if count > best_count:
            best_pair = pair
            best_count = count
    return best_pair


def merge(tokens, pair):
    """Join that pair everywhere it appears."""
    new_tokens = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
            new_tokens.append(tokens[i] + tokens[i + 1])
            i = i + 2
        else:
            new_tokens.append(tokens[i])
            i = i + 1
    return new_tokens


tokens = list(text)
merges = []

for step in range(20):
    counts = count_pairs(tokens)
    best = find_best(counts)
    if counts[best] < 2:
        break
    tokens = merge(tokens, best)
    merges.append(best)

vocab = sorted(set(text))
for pair in merges:
    vocab.append(pair[0] + pair[1])

token_to_id = {}
id_to_token = {}
for number, token in enumerate(vocab):
    token_to_id[token] = number
    id_to_token[number] = token


def tokenize(some_text):
    """Text -> pieces."""
    tokens = list(some_text)
    for pair in merges:
        tokens = merge(tokens, pair)
    return tokens


vocab = sorted(set(text))
for pair in merges:
    vocab.append(pair[0] + pair[1])


def add_token(token):
    """Return the token's number, adding it first if it's new."""
    if token not in token_to_id:
        number = len(token_to_id)
        token_to_id[token] = number
        id_to_token[number] = token
    return token_to_id[token]


for token in vocab:
    add_token(token)


def encode(some_text):
    """Text -> numbers."""
    ids = []
    for token in tokenize(some_text):
        ids.append(add_token(token))
    return ids


def decode(ids):
    """Numbers -> text."""
    result = ""
    for number in ids:
        result = result + id_to_token[number]
    return result


if __name__ == "__main__":
    ids = encode("banana bandanas")
    print("Pieces: ", tokenize("banana bandanas"))
    print("Numbers:", ids)
    print("Text:   ", decode(ids))
