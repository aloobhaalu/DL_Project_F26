# data/prep_data.py
# Cleans the real words and nonwords, splits by anagram group, saves everything
# the model needs to data/processed/.
#
# Inputs  (data/raw/):       words.txt, dictionary.txt, NonWord.csv
# Outputs (data/processed/): train.txt, val.txt, test.txt,
#                            nonwords_val.txt, nonwords_test.txt,
#                            anagram_groups.json
#
# Run from the repo root:   python data/prep_data.py

import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

# ---- settings ----
MIN_LEN, MAX_LEN = 3, 10
SEED = 0
TRAIN_FRAC, VAL_FRAC = 0.8, 0.1          # the rest is test
NONWORD_VAL_FRAC = 0.1                   # small nonword set for tuning; rest is test
# True  = also drop nonwords that are anagrams of ANY dictionary word (stricter, fewer nonwords)
# False = drop only nonwords that are anagrams of our real (training-pool) words
STRICT_NONWORD_ANAGRAMS = False

HERE = Path(__file__).resolve().parent
RAW, OUT = HERE / "raw", HERE / "processed"
OUT.mkdir(parents=True, exist_ok=True)


def key(w):
    """Anagram key: the word's letters in sorted order ('listen' -> 'eilnst')."""
    return "".join(sorted(w))


def clean(w):
    w = str(w).strip().lower()
    return w if (w.isascii() and w.isalpha() and MIN_LEN <= len(w) <= MAX_LEN) else None


def read_lines(path):
    return [l.strip() for l in path.read_text().split("\n") if l.strip()]


# ---------------------------------------------------------------- real words
real = sorted({c for c in map(clean, read_lines(RAW / "words.txt")) if c and len(set(c)) > 1})
real_set = set(real)
dictionary = set(read_lines(RAW / "dictionary.txt"))
print(f"real words: {len(real)}")

# ------------------------------------------------------------------ nonwords
# keep_default_na=False matters: one ELP nonword is the string "nan",
# which pandas would otherwise silently turn into a missing value.
df = pd.read_csv(RAW / "NonWord.csv", keep_default_na=False)
raw_nonwords = df["Word"].tolist()
nonwords = sorted({c for c in map(clean, raw_nonwords) if c and len(set(c)) > 1})
print(f"nonwords in CSV: {len(raw_nonwords)}   "
      f"after a-z / length {MIN_LEN}-{MAX_LEN} / dedupe: {len(nonwords)}")

# drop nonwords that are actually real words
before = len(nonwords)
nonwords = [w for w in nonwords if w not in dictionary and w not in real_set]
print(f"  removed {before - len(nonwords)} that are real words")

# drop nonwords whose letters can be rearranged into a real word (ambiguous target)
anagram_keys = {key(w) for w in real}
if STRICT_NONWORD_ANAGRAMS:
    anagram_keys |= {key(w) for w in dictionary if MIN_LEN <= len(w) <= MAX_LEN}
before = len(nonwords)
nonwords = [w for w in nonwords if key(w) not in anagram_keys]
print(f"  removed {before - len(nonwords)} that are anagrams of a real word")
print(f"nonwords kept: {len(nonwords)}")

# ----------------------------------------- split real words BY ANAGRAM GROUP
groups = defaultdict(list)
for w in real:
    groups[key(w)].append(w)

keys = sorted(groups)
random.Random(SEED).shuffle(keys)
n = len(keys)
n_train, n_val = int(TRAIN_FRAC * n), int(VAL_FRAC * n)
split_keys = {
    "train": keys[:n_train],
    "val": keys[n_train:n_train + n_val],
    "test": keys[n_train + n_val:],
}
splits = {name: sorted(w for k in ks for w in groups[k]) for name, ks in split_keys.items()}

# ------------------------------------------------------------ nonword split
nw = nonwords[:]
random.Random(SEED).shuffle(nw)
n_nw_val = int(NONWORD_VAL_FRAC * len(nw))
nonword_splits = {"nonwords_val": sorted(nw[:n_nw_val]), "nonwords_test": sorted(nw[n_nw_val:])}

# ------------------------------------------------------------------- checks
ks = {name: set(map(key, ws)) for name, ws in splits.items()}
assert not (ks["train"] & ks["val"]), "anagram group in both train and val"
assert not (ks["train"] & ks["test"]), "anagram group in both train and test"
assert not (ks["val"] & ks["test"]), "anagram group in both val and test"
assert sum(len(v) for v in splits.values()) == len(real), "words lost in split"
all_nonwords = set(nonwords)
assert not (all_nonwords & real_set), "a nonword is also a real word"
assert not ({key(w) for w in all_nonwords} & {key(w) for w in real}), "nonword is an anagram of a real word"
print("\nall split checks passed")

# --------------------------------------------------------------------- save
for name, ws in {**splits, **nonword_splits}.items():
    (OUT / f"{name}.txt").write_text("\n".join(ws))

# every valid anagram for each word (used for the "any valid answer" metric)
anagram_groups = {w: sorted(x for x in groups[key(w)] if x != w) for w in real}
(OUT / "anagram_groups.json").write_text(json.dumps(anagram_groups))

# ------------------------------------------------------------------- report
print(f"\n{'split':<15}{'words':>8}" + "".join(f"{f'len{L}':>7}" for L in range(MIN_LEN, MAX_LEN + 1)))
for name, ws in {**splits, **nonword_splits}.items():
    counts = "".join(f"{sum(len(w) == L for w in ws):>7}" for L in range(MIN_LEN, MAX_LEN + 1))
    print(f"{name:<15}{len(ws):>8}{counts}")

multi = sum(1 for g in groups.values() if len(g) > 1)
print(f"\nanagram groups: {len(groups)}   groups with 2+ words: {multi}")
rng = random.Random(1)
print("\nexamples (train):      ", rng.sample(splits["train"], 8))
print("examples (test):       ", rng.sample(splits["test"], 8))
print("examples (nonwords):   ", rng.sample(nonword_splits["nonwords_test"], 8))