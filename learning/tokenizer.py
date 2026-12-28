text = "the robot walks to the door"
words = set(text)

characters = sorted(words)
char_to_id = {}

for number, character in enumerate(characters):
    char_to_id[character] = number

id_to_char = {}

for character, number in char_to_id.items():
    id_to_char[number] = character


def encode(some_text):
    ids = []
    for character in some_text:
        if character in char_to_id:
            if char_to_id not in ids:
                ids.append(char_to_id[character])
        else:
            char_to_id[character] = len(char_to_id)
            id_to_char[char_to_id[character]] = character
            ids.append(char_to_id[character])
    return ids


def decode(ids):
    result = ""
    for number in ids:
        if number in id_to_char:
            result = result + id_to_char[number]
        else:
            raise ValueError(f"Unknown token id: {number}")
    return result
