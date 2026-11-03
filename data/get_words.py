# data/get_words.py
# Builds the two raw word lists the pipeline needs:
#   data/raw/words.txt       real, common English words (what the model trains on)
#   data/raw/dictionary.txt  big English dictionary (only used to clean the nonwords)
#
# Run from the repo root:   python data/get_words.py

import random
from pathlib import Path

import nltk
from nltk.corpus import words as nltk_words, stopwords
from wordfreq import top_n_list

# ---- settings ----
MIN_LEN, MAX_LEN = 3, 10
TARGET = 40000             # how many real words we want (we may end up with fewer)
POOL = 300000              # how deep into the frequency ranking we're willing to look
USE_DICT_FILTER = True     # keep only words that also appear in NLTK's dictionary

RAW_DIR = Path(__file__).resolve().parent / "raw"   # works from any folder
RAW_DIR.mkdir(parents=True, exist_ok=True)


def ok(w):
    """Plain a-z letters only (no apostrophes, accents, digits, symbols)."""
    return w.isascii() and w.isalpha()


nltk.download("words", quiet=True)
nltk.download("stopwords", quiet=True)
stop = set(stopwords.words("english"))

# Big dictionary: used only to filter the nonwords later, never for training
dictionary = sorted({w.lower() for w in nltk_words.words() if ok(w)})
dict_set = set(dictionary)

# ---- walk down the frequency ranking, most common first, until we have TARGET words ----
real, seen = [], set()
for w in top_n_list("en", POOL):
    w = w.lower()
    if w in seen or not ok(w):
        continue
    if not (MIN_LEN <= len(w) <= MAX_LEN):
        continue
    if len(set(w)) == 1:                       # "www", "mmm": can't be scrambled
        continue
    if w in stop:                              # function words like "that", "with"
        continue
    if USE_DICT_FILTER and w not in dict_set:  # junk, abbreviations, web strings
        continue
    seen.add(w)
    real.append(w)
    if len(real) == TARGET:
        break

if len(real) < TARGET:
    print(f"WARNING: only found {len(real)} words (wanted {TARGET}). "
          f"That's fine for this project; report the exact count. "
          f"(USE_DICT_FILTER = False would reach {TARGET} but adds more junk.)")

last_added = real[-20:]    # the least common words that made the cut
real = sorted(real)

# ---- save ----
(RAW_DIR / "words.txt").write_text("\n".join(real))
(RAW_DIR / "dictionary.txt").write_text("\n".join(dictionary))

# ---- report ----
print(f"real words saved: {len(real)}   dictionary entries: {len(dictionary)}")
for n in range(MIN_LEN, MAX_LEN + 1):
    print(f"  length {n}: {sum(len(w) == n for w in real)}")
print("\nrandom sample:", random.Random(1).sample(real, 30))
print("\nlast 20 words that made the cut (check these for junk):", last_added)