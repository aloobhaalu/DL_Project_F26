# models/losses.py
# The three training losses. Total loss = recon + lambda_1 * orth + lambda_2 * perm.

import torch.nn.functional as F

from data.dataset import PAD, VOCAB_SIZE


def reconstruction_loss(logits, tgt_out):
    """Cross-entropy on the decoded word (padding ignored). The baseline loss."""
    return F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt_out.reshape(-1),
                           ignore_index=PAD)


def orthographic_loss(ngram_logits, ngram_target):
    """Predict the true word's bigrams+trigrams from the pooled encoder vector.
    ngram_target is a distribution over all n-grams of the word (soft-target cross-entropy),
    which keeps this loss on the same scale as the reconstruction loss."""
    return -(ngram_target * F.log_softmax(ngram_logits, dim=-1)).sum(-1).mean()


def permutation_loss(z_a, z_b):
    """Two different scrambles of the same word should encode to similar vectors."""
    return (1.0 - F.cosine_similarity(z_a, z_b, dim=-1)).mean()


def combined_loss(out, tgt_out, ngram_target, orth_weight, perm_weight):
    """out: dict from AnagramTransformer.forward. Returns (total, dict of float parts)."""
    recon = reconstruction_loss(out["logits"], tgt_out)
    total, parts = recon, {"recon": recon.item()}
    if orth_weight > 0:
        orth = orthographic_loss(out["ngram_logits"], ngram_target)
        total = total + orth_weight * orth
        parts["orth"] = orth.item()
    if perm_weight > 0:
        perm = permutation_loss(out["z_a"], out["z_b"])
        total = total + perm_weight * perm
        parts["perm"] = perm.item()
    parts["total"] = total.item()
    return total, parts