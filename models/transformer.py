# models/transformer.py
# Character-level Transformer encoder-decoder for unscrambling words.
# The losses live in models/losses.py.

import math

import torch
import torch.nn as nn

from data.dataset import BOS, MAX_LEN, NGRAM_DIM, PAD, VOCAB_SIZE


class AnagramTransformer(nn.Module):
    """Input: scrambled letters (B, L).  Output: logits over the unscrambled word.

    The encoder uses learned positional embeddings on purpose. Without them the encoder
    would already be permutation-invariant, and the permutation-consistency loss would be
    trivially zero. With them, two scrambles of one word give different inputs, and the
    loss has to pull their representations together.

    The n-gram head exists only if an orthographic loss is used (keeps the baseline clean).
    """

    def __init__(self, d_model=256, nhead=4, enc_layers=3, dec_layers=3, ff=1024,
                 dropout=0.1, ngram_head=False):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=PAD)
        self.enc_pos = nn.Embedding(MAX_LEN + 2, d_model)
        self.dec_pos = nn.Embedding(MAX_LEN + 2, d_model)

        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout,
                                               batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, enc_layers,
                                             norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)
        dec_layer = nn.TransformerDecoderLayer(d_model, nhead, ff, dropout,
                                               batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, dec_layers, norm=nn.LayerNorm(d_model))
        self.out = nn.Linear(d_model, VOCAB_SIZE)
        self.ngram_head = nn.Linear(d_model, NGRAM_DIM) if ngram_head else None

        # Embeddings: std 1/sqrt(d) so the sqrt(d) scaling in encode/decode is correct
        for e in (self.emb, self.enc_pos, self.dec_pos):
            nn.init.normal_(e.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.emb.weight[PAD].zero_()

    # ---- pieces
    def encode(self, src):
        """Returns per-letter states h (B,L,d), pad mask (B,L), pooled vector z (B,d)."""
        pad_mask = src == PAD
        pos = torch.arange(src.size(1), device=src.device)
        x = (self.emb(src) + self.enc_pos(pos)) * math.sqrt(self.d_model)
        h = self.encoder(x, src_key_padding_mask=pad_mask)
        keep = (~pad_mask).unsqueeze(-1).float()
        z = (h * keep).sum(1) / keep.sum(1)  # masked mean pool
        return h, pad_mask, z

    def decode(self, tgt_in, h, pad_mask):
        T = tgt_in.size(1)
        pos = torch.arange(T, device=tgt_in.device)
        y = (self.emb(tgt_in) + self.dec_pos(pos)) * math.sqrt(self.d_model)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device), 1)
        y = self.decoder(y, h, tgt_mask=causal,
                         tgt_key_padding_mask=(tgt_in == PAD),
                         memory_key_padding_mask=pad_mask)
        return self.out(y)

    # ---- training forward
    def forward(self, src, tgt_in, src_b=None):
        """Returns a dict: logits, z_a, plus ngram_logits (if the head exists)
        and z_b (if a second scramble src_b is given)."""
        h, pad_mask, z_a = self.encode(src)
        out = {"logits": self.decode(tgt_in, h, pad_mask), "z_a": z_a}
        if self.ngram_head is not None:
            out["ngram_logits"] = self.ngram_head(z_a)
        if src_b is not None:
            out["z_b"] = self.encode(src_b)[2]
        return out

    # ---- inference
    @torch.no_grad()
    def generate(self, src):
        """Greedy decoding. Returns (B, L+1) token ids (letters, then EOS/garbage)."""
        h, pad_mask, _ = self.encode(src)
        B = src.size(0)
        ys = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
        for _ in range(src.size(1) + 1):
            logits = self.decode(ys, h, pad_mask)[:, -1]
            logits[:, PAD] = float("-inf")
            logits[:, BOS] = float("-inf")
            ys = torch.cat([ys, logits.argmax(-1, keepdim=True)], dim=1)
        return ys[:, 1:]
