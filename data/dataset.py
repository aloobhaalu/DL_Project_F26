# dataset.py
# Character vocabulary, scrambling, n-gram targets, and the Dataset / collate function.
#
# Reads the files written by data/prep_data.py (data/processed/*.txt, anagram_groups.json).

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

PROC = Path(__file__).resolve().parent / "processed"   # this file lives in data/

LETTERS = "abcdefghijklmnopqrstuvwxyz"
PAD, BOS, EOS = 0, 1, 2
CHAR2ID = {c: i + 3 for i, c in enumerate(LETTERS)}
ID2CHAR = {i: c for c, i in CHAR2ID.items()}
VOCAB_SIZE = 3 + len(LETTERS)  # 29
MAX_LEN = 10

# n-gram target space: all 26^2 bigrams followed by all 26^3 trigrams
N_BI, N_TRI = 26 ** 2, 26 ** 3
NGRAM_DIM = N_BI + N_TRI


# ------------------------------------------------------------------ file loading
def read_words(name):
    """name in: train, val, test, nonwords_val, nonwords_test"""
    text = (PROC / f"{name}.txt").read_text()
    return [l.strip() for l in text.split("\n") if l.strip()]


def load_anagrams():
    """word -> list of OTHER real words with the same letters (empty for nonwords)."""
    return json.loads((PROC / "anagram_groups.json").read_text())


# ------------------------------------------------------------------ encoding
def encode(word):
    return [CHAR2ID[c] for c in word]


def decode(ids):
    """Token ids -> string. Stops at EOS/PAD, skips BOS."""
    out = []
    for i in ids:
        i = int(i)
        if i in (EOS, PAD):
            break
        if i == BOS:
            continue
        out.append(ID2CHAR[i])
    return "".join(out)


def scramble(word, rng):
    """Random permutation of the letters that is different from the word itself.
    (prep_data guarantees every word has at least 2 distinct letters, so this terminates.)"""
    chars = list(word)
    for _ in range(50):
        rng.shuffle(chars)
        s = "".join(chars)
        if s != word:
            return s
    return s


def ngram_ids(word):
    """Indices of every bigram and trigram in the word (with repeats)."""
    v = [ord(c) - 97 for c in word]
    ids = [v[i] * 26 + v[i + 1] for i in range(len(v) - 1)]
    ids += [N_BI + v[i] * 676 + v[i + 1] * 26 + v[i + 2] for i in range(len(v) - 2)]
    return ids


# ------------------------------------------------------------------ dataset
class ScrambleDataset(Dataset):
    """Each item is (word, scramble_A, scramble_B).

    train=True : fresh random scrambles on every access (data augmentation for free)
    train=False: scrambles are fixed once with `seed`, so every model is evaluated on
                 exactly the same inputs. `repeats` gives several scrambles per word.
    """

    def __init__(self, words, train, seed=0, repeats=1):
        self.words = list(words)
        self.train = train
        self.rng = random.Random(seed)
        if train:
            self.items = None
        else:
            self.items = [
                (w, scramble(w, self.rng), scramble(w, self.rng))
                for w in self.words
                for _ in range(repeats)
            ]

    def __len__(self):
        return len(self.words) if self.train else len(self.items)

    def __getitem__(self, i):
        if self.train:
            w = self.words[i]
            return w, scramble(w, self.rng), scramble(w, self.rng)
        return self.items[i]


def _pad(seqs):
    L = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (L - len(s)) for s in seqs], dtype=torch.long)


def collate(batch, with_b=False, with_ngrams=False):
    """Builds tensors.
      src      (B, L)    scramble A, padded
      tgt_in   (B, L+1)  BOS + word
      tgt_out  (B, L+1)  word + EOS
      src_b    (B, L)    scramble B (only if with_b)
      ngram    (B, NGRAM_DIM) normalised n-gram distribution of the true word (only if with_ngrams)
    """
    words = [b[0] for b in batch]
    out = {
        "words": words,
        "src": _pad([encode(b[1]) for b in batch]),
        "tgt_in": _pad([[BOS] + encode(w) for w in words]),
        "tgt_out": _pad([encode(w) + [EOS] for w in words]),
    }
    if with_b:
        out["src_b"] = _pad([encode(b[2]) for b in batch])
    if with_ngrams:
        t = torch.zeros(len(words), NGRAM_DIM)
        for r, w in enumerate(words):
            for g in ngram_ids(w):
                t[r, g] += 1.0
        out["ngram"] = t / t.sum(1, keepdim=True)
    return out