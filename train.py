"""CPU transfer experiment: 69 source intents -> 8 disjoint target intents."""
import csv
import json
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
TARGET = sorted("card_arrival card_delivery_estimate lost_or_stolen_card "
                "cancel_transfer cash_withdrawal_not_recognised activate_my_card "
                "card_acceptance apple_pay_or_google_pay".split())


def load(split):
    with (ROOT / "data" / (split + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return [(re.findall("[a-z0-9]+", row["text"].lower())[:32], row["category"])
                for row in csv.DictReader(f)]


class Adapter(nn.Module):
    def __init__(self, base, rank=4):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


class Encoder(nn.Module):
    def __init__(self, size, dim=48):
        super().__init__()
        self.embed = nn.Embedding(size, dim, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(32, dim) * .02)
        self.q, self.k, self.v = [nn.Linear(dim, dim) for _ in range(3)]
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 96), nn.GELU(), nn.Linear(96, dim))
        self.final = nn.LayerNorm(dim)

    def forward(self, ids):
        mask = ids != 0
        x = self.embed(ids) + self.pos[:ids.size(1)]
        heads = [layer(x).unflatten(-1, (4, 12)).transpose(1, 2)
                 for layer in (self.q, self.k, self.v)]
        z = F.scaled_dot_product_attention(*heads, attn_mask=mask[:, None, None, :])
        x = self.norm(x + self.out(z.transpose(1, 2).flatten(2)))
        x = self.final(x + self.ff(x))
        return (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


def adapt(base, mode):
    enc = deepcopy(base).requires_grad_(mode == "full")
    if mode == "lora":
        enc.q, enc.v = Adapter(enc.q), Adapter(enc.v)
    return nn.Sequential(enc, nn.Linear(48, len(TARGET)))


def fit(model, xy, epochs, rate, seed):
    x, y = xy
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW([{"params": model[0].parameters(), "lr": rate},
                             {"params": model[1].parameters(), "lr": .01}])
    for _ in range(epochs):
        for idx in torch.randperm(len(y), generator=rng).split(96):
            opt.zero_grad()
            loss = F.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            opt.step()


def experiment():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    train = load("train")
    source = [(x, y) for x, y in train if y not in TARGET]
    classes = sorted({y for _, y in source})
    assert len(classes) == 69
    freq = Counter(w for x, _ in source for w in x)
    vocab = {w: i + 2 for i, w in enumerate(sorted(w for w in freq if freq[w] >= 2))}

    def encode(rows, labels):
        x = [[vocab.get(w, 1) for w in words] + [0] * (32 - len(words)) for words, _ in rows]
        return torch.tensor(x), torch.tensor([labels.index(y) for _, y in rows])

    pre = nn.Sequential(Encoder(len(vocab) + 2), nn.Linear(48, 69))
    fit(pre, encode(source, classes), 7, .004, 42)
    target = [(x, y) for x, y in train if y in TARGET]
    test = [(x, y) for x, y in load("test") if y in TARGET]
    tx, ty = encode(test, TARGET)
    assert len(ty) == 320
    seen = {tuple(x) for x, _ in train}
    clean = torch.tensor([tuple(x) not in seen for x, _ in test])
    report = {"source": len(source), "target": len(target), "classes": TARGET,
              "test": len(test), "non_overlap": int(clean.sum()), "runs": {}}
    for mode, lr in [("frozen", 0), ("lora", .01), ("full", .002)]:
        runs = []
        for seed in (11, 22, 33):
            torch.manual_seed(seed)
            model = adapt(pre[0], mode)
            torch.manual_seed(seed)
            model[1].reset_parameters()
            fit(model, encode(target, TARGET), 12, lr, seed)
            with torch.no_grad():
                correct = model.eval()(tx).argmax(1) == ty
            runs.append({"seed": seed, "accuracy": correct.float().mean().item(),
                         "clean_accuracy": correct[clean].float().mean().item()})
        report["runs"][mode] = {"trainable": sum(p.numel() for p in model.parameters()
                                                 if p.requires_grad),
                                "mean": sum(r["accuracy"] for r in runs)/len(runs),
                                "scores": runs}
    out = json.dumps(report, indent=2)
    print(out)
    (ROOT / "results.json").write_text(out, encoding="utf-8")


if __name__ == "__main__":
    experiment()