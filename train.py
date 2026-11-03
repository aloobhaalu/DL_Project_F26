# train.py
# One script trains all four ablation models; they differ only in the loss weights.
#
#   python train.py --name baseline                                  # reconstruction only
#   python train.py --name orth  --orth_weight 0.5                   # + orthographic loss
#   python train.py --name perm  --perm_weight 1.0                   # + permutation consistency
#   python train.py --name full  --orth_weight 0.5 --perm_weight 1.0 # both
#
# Quick check that everything runs (about a minute):
#   python train.py --name smoke --epochs 2 --max_train 2000 --eval_every 1
#
# Outputs go to results/<name>/: config.json, history.json, best.pt, eval.json

import argparse
import json
import math
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import ScrambleDataset, collate, load_anagrams, read_words
from eval import evaluate, full_eval, pick_device, print_table
from models.losses import combined_loss
from models.transformer import AnagramTransformer

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--orth_weight", type=float, default=0.0)   # lambda_1
    ap.add_argument("--perm_weight", type=float, default=0.0)   # lambda_2
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=300)           # steps
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--max_train", type=int, default=None)       # subset, for smoke tests
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    out_dir = ROOT / "results" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=1))
    print(f"run '{args.name}' on {device}  orth={args.orth_weight} perm={args.perm_weight}")

    # ---- data
    train_words = read_words("train")
    if args.max_train:
        train_words = random.Random(0).sample(train_words, args.max_train)
    val_words = read_words("val")
    nonwords_val = read_words("nonwords_val")
    anagrams = load_anagrams()

    use_orth, use_perm = args.orth_weight > 0, args.perm_weight > 0
    train_dl = DataLoader(
        ScrambleDataset(train_words, train=True, seed=args.seed),
        batch_size=args.batch_size, shuffle=True, drop_last=True,
        collate_fn=partial(collate, with_b=use_perm, with_ngrams=use_orth),
    )

    # ---- model / optimiser / schedule
    model = AnagramTransformer(args.d_model, args.nhead, args.layers, args.layers, args.ff,
                               args.dropout, ngram_head=use_orth).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(train_dl)

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        p = (step - args.warmup) / max(1, total_steps - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    # ---- train
    history, best_val, step = [], -1.0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums, n = {}, 0
        for batch in train_dl:
            out = model(batch["src"].to(device), batch["tgt_in"].to(device),
                        batch["src_b"].to(device) if use_perm else None)
            loss, parts = combined_loss(out, batch["tgt_out"].to(device),
                                        batch["ngram"].to(device) if use_orth else None,
                                        args.orth_weight, args.perm_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            n += 1
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v

        row = {"epoch": epoch, **{f"train_{k}": v / n for k, v in sums.items()}}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            v = evaluate(model, val_words, anagrams, device)["all"]
            nv = evaluate(model, nonwords_val, anagrams, device)["all"]
            row.update(val_exact=v["exact"], val_char=v["char_acc"],
                       nonword_val_exact=nv["exact"], nonword_val_char=nv["char_acc"])
            if v["exact"] > best_val:
                best_val = v["exact"]
                torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch},
                           out_dir / "best.pt")
            print(f"ep {epoch:3d}  loss {row['train_total']:.3f}  "
                  f"val exact {v['exact']:.3f} char {v['char_acc']:.3f}  "
                  f"nonword-val exact {nv['exact']:.3f}  [{time.time() - t0:.0f}s]")
        else:
            print(f"ep {epoch:3d}  loss {row['train_total']:.3f}  [{time.time() - t0:.0f}s]")
        history.append(row)
        (out_dir / "history.json").write_text(json.dumps(history, indent=1))

    # ---- final evaluation with the best checkpoint (chosen on real-word validation)
    ck = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    print(f"\nbest checkpoint: epoch {ck['epoch']}")
    res = full_eval(model, device)
    (out_dir / "eval.json").write_text(json.dumps(res, indent=1))
    print_table(res)


if __name__ == "__main__":
    main()