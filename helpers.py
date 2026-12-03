import os
import random
import string


def clean_caption(text):
    text = text.lower()
    for p in string.punctuation:
        text = text.replace(p, "")
    words = text.split()
    return " ".join(words)


def load_captions(captions_path):
    captions_dict = {}
    with open(captions_path) as f:
        lines = f.readlines()
    for line in lines[1:]:
        line = line.strip()
        if line == "":
            continue
        parts = line.split(",", 1)
        image_name = parts[0]
        caption = clean_caption(parts[1])
        if image_name not in captions_dict:
            captions_dict[image_name] = []
        captions_dict[image_name].append(caption)
    return captions_dict


def split_images(captions_dict, seed=42):
    all_images = list(captions_dict.keys())
    random.seed(seed)
    random.shuffle(all_images)
    splits = {}
    splits["train"] = all_images[:6000]
    splits["val"] = all_images[6000:7000]
    splits["test"] = all_images[7000:]
    return splits


def build_vocab(captions_dict, train_images, min_count=5):
    word_counts = {}
    for image_name in train_images:
        for caption in captions_dict[image_name]:
            for word in caption.split():
                if word in word_counts:
                    word_counts[word] += 1
                else:
                    word_counts[word] = 1
    vocab = ["<pad>", "<start>", "<end>", "<unk>"]
    for word in word_counts:
        if word_counts[word] >= min_count:
            vocab.append(word)
    return vocab


def make_word_to_index(vocab):
    word_to_index = {}
    for i in range(len(vocab)):
        word_to_index[vocab[i]] = i
    return word_to_index


def encode_caption(caption, word_to_index):
    ids = [word_to_index["<start>"]]
    for word in caption.split():
        if word in word_to_index:
            ids.append(word_to_index[word])
        else:
            ids.append(word_to_index["<unk>"])
    ids.append(word_to_index["<end>"])
    return ids


def decode_caption(ids, vocab):
    words = []
    for number in ids:
        words.append(vocab[number])
    return " ".join(words)