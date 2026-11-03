# eval.py
# Metrics + a CLI to evaluate a trained model on every split.
#
#   python eval.py --name baseline                      # evaluate results/baseline/best.pt
#   python eval.py --compare baseline orth perm full    # side-by-side table from saved eval.json files
#
# Metrics (per split, and broken down by word length):
#   exact       prediction == the target word
#   any_valid   prediction is the target OR another real word with the same letters
#               (only differs from exact on real words that have anagram partners)
#   char_acc    fraction of positions where the predicted letter equals the target letter
#   perm_valid  prediction uses exactly the same multiset of letters as the input
#               (shows whether errors are "wrong order" or "wrong letters")

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import ScrambleDataset, collate, decode, load_anagrams, read_words
from models.transformer import AnagramTransformer

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def pick_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, words, anagrams, device, repeats=1, seed=123, batch_size=512):
    model.eval()
    ds = ScrambleDataset(words, train=False, seed=seed, repeats=repeats)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    tot = defaultdict(lambda: Counter())
    for batch in dl:
        pred_ids = model.generate(batch["src"].to(device)).cpu()
        for w, ids, src in zip(batch["words"], pred_ids, batch["src"]):
            pred = decode(ids)
            inp = decode(src)
            valid = {w, *anagrams.get(w, [])}
            n = len(w)
            c = sum(1 for a, b in zip(pred, w) if a == b) / n
            for key in (n, "all"):
                t = tot[key]
                t["n"] += 1
                t["exact"] += pred == w
                t["any_valid"] += pred in valid
                t["perm_valid"] += sorted(pred) == sorted(inp)
                t["char_acc"] += c
    out = {}
    for key, t in tot.items():
        out[str(key)] = {m: t[m] / t["n"] for m in ("exact", "any_valid", "char_acc", "perm_valid")}
        out[str(key)]["n"] = t["n"]
    return out


def load_model(path, device):
    ck = torch.load(path, map_location=device)
    a = ck["args"]
    model = AnagramTransformer(a["d_model"], a["nhead"], a["layers"], a["layers"], a["ff"],
                               a["dropout"], ngram_head=a["orth_weight"] > 0).to(device)
    model.load_state_dict(ck["model"])
    return model, ck


def full_eval(model, device, seed=123, train_sample=4000):
    """Evaluate on every split the report needs. Train is a fixed random subset."""
    import random
    anagrams = load_anagrams()
    train = read_words("train")
    train_sub = random.Random(0).sample(train, min(train_sample, len(train)))
    splits = {
        "train_sub": train_sub,
        "val": read_words("val"),
        "test": read_words("test"),
        "nonwords_test": read_words("nonwords_test"),
    }
    return {name: evaluate(model, ws, anagrams, device, seed=seed) for name, ws in splits.items()}


def print_table(res):
    print(f"\n{'split':<15}{'n':>7}{'exact':>9}{'any_valid':>11}{'char_acc':>10}{'perm_valid':>12}")
    for split, r in res.items():
        a = r["all"]
        print(f"{split:<15}{a['n']:>7}{a['exact']:>9.3f}{a['any_valid']:>11.3f}"
              f"{a['char_acc']:>10.3f}{a['perm_valid']:>12.3f}")
    print("\nexact match by length:")
    lengths = sorted({int(k) for r in res.values() for k in r if k != "all"})
    print(f"{'split':<15}" + "".join(f"{L:>7}" for L in lengths))
    for split, r in res.items():
        print(f"{split:<15}" + "".join(
            f"{r[str(L)]['exact']:>7.3f}" if str(L) in r else f"{'-':>7}" for L in lengths))


def compare(names):
    rows = {n: json.loads((RESULTS / n / "eval.json").read_text()) for n in names}
    splits = ["train_sub", "val", "test", "nonwords_test"]
    print(f"\n{'model':<14}" + "".join(f"{s:>16}" for s in splits) + "   (exact match)")
    for n, r in rows.items():
        print(f"{n:<14}" + "".join(f"{r[s]['all']['exact']:>16.3f}" for s in splits))
    print(f"\n{'model':<14}" + "".join(f"{s:>16}" for s in splits) + "   (char accuracy)")
    for n, r in rows.items():
        print(f"{n:<14}" + "".join(f"{r[s]['all']['char_acc']:>16.3f}" for s in splits))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="run name under results/")
    ap.add_argument("--compare", nargs="+", help="run names to compare")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.compare:
        compare(args.compare)
    else:
        device = pick_device(args.device)
        model, ck = load_model(RESULTS / args.name / "best.pt", device)
        res = full_eval(model, device)
        (RESULTS / args.name / "eval.json").write_text(json.dumps(res, indent=1))
        print_table(res)