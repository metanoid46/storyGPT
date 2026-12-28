import numpy as np

words = {
    "cat": np.array([10, 0, 3]),
    "dog": np.array([10, 0, 4]),
    "phone": np.array([0, 10, 1]),
    "puppy": np.array([10, 0, 2]),
    "laptop": np.array([0, 10, 3]),
}


def difference(word1, word2):
    return np.abs(words[word1] - words[word2]).sum()


def closest(word):
    best_word = None
    best_difference = 1000
    for other in words:
        if other == word:
            continue
        d = difference(word, other)
        if d < best_difference:
            best_word = other
            best_difference = d
    return best_word


print("laptop is closest to", closest("laptop"))
print("puppy is closest to", closest("puppy"))
print("cat and dog:   ", difference("cat", "dog"))
print("cat and laptop:", difference("cat", "laptop"))
