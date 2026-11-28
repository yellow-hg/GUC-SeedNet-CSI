"""Fit a recording-level gate using training recordings only and export CPU inference."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from omni_csi.data import load_corpus, make_input
from omni_csi.ontology import COMMON4_IDX
from omni_csi.run_eval import corrupt, load_model


class DriftClassifier(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.gate = torch.nn.Linear(2, 1)
        self.register_buffer("classes", torch.tensor(COMMON4_IDX))

    def branches(self, x, valid):
        padded = torch.cat((x[:, :1], x, x[:, -1:]), dim=1)
        median = padded.unfold(1, 3, 1).median(-1).values
        error = (median - x).abs().mean((1, 2))
        magnitude = x.abs().mean((1, 2))
        variation = (x - x.mean(1, keepdim=True)).abs().mean((1, 2))
        features = torch.stack((error / (magnitude + 1e-6),
                                error / (variation + 1e-6)), dim=-1).mean(0)
        inputs = torch.cat((make_input(x, valid), make_input(median, valid)))
        logits = self.encoder(inputs.to(self.classes.device))["logits"][:, self.classes]
        raw, filtered = logits.chunk(2)
        return features.to(logits.device), raw.mean(0), filtered.mean(0)

    def forward(self, x, valid):
        features, raw, filtered = self.branches(x, valid)
        return torch.lerp(raw, filtered, self.gate(features).sigmoid())


def main():
    torch.manual_seed(24)
    torch.set_num_threads(3)
    rng = np.random.default_rng(24)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, ckpt = load_model("results/indomain_common4/ckpt.pt", device)
    model = DriftClassifier(encoder).to(device).eval()
    corpora = {name: load_corpus(name) for name in ("sw", "espfi")}
    labels = {n: c.seg_label() for n, c in corpora.items()}
    groups = {n: c.seg_to_idx() for n, c in corpora.items()}

    def sample(n, s, kind, level):
        c = corpora[n]
        x = torch.from_numpy(corrupt(c.X[groups[n][s]], kind, level, seed=int(s))).float()
        x[:, :, c.k_real:] = 0
        valid = torch.full((len(x),), c.k_real)
        with torch.no_grad():
            return model.branches(x, valid)

    examples, targets = [], []
    for n in corpora:
        for cls in COMMON4_IDX:
            pool = [s for s in ckpt["splits"][n][0] if labels[n][s] == cls]
            for s in rng.choice(pool, min(16, len(pool)), replace=False):
                for kind, level in (("none", 0), ("gain", 3), ("noise", 1), ("noise", 3)):
                    examples.append(sample(n, s, kind, level))
                    targets.append(COMMON4_IDX.index(cls))
    features, raw, filtered = map(torch.stack, zip(*examples))
    center, scale = features.mean(0), features.std(0).clamp_min(1e-6)
    target = torch.tensor(targets, device=device)
    opt = torch.optim.Adam(model.gate.parameters(), lr=0.03)
    for _ in range(250):
        alpha = model.gate((features - center) / scale).sigmoid()
        loss = F.cross_entropy(torch.lerp(raw, filtered, alpha), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        model.gate.weight.div_(scale)
        model.gate.bias.sub_((model.gate.weight * center).sum())
    # Jointly optimize the deployed decision on raw recordings. Keep the
    # sequence length, paired branches and segment pooling used at inference.
    balanced = [(n, [s for s in ckpt["splits"][n][0] if labels[n][s] == cls])
                for n in corpora for cls in COMMON4_IDX]
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 1e-5},
        {"params": model.gate.parameters(), "lr": 0.001},
    ], weight_decay=0.0001)
    for step in range(96):
        optimizer.zero_grad()
        for pool_id in rng.choice(len(balanced), 4, replace=False):
            n, pool = balanced[pool_id]
            s = int(rng.choice(pool))
            kind, level = (("none", 0), ("gain", 3), ("noise", 1), ("noise", 3))[rng.integers(4)]
            c = corpora[n]
            x = torch.from_numpy(corrupt(c.X[groups[n][s]], kind, level, seed=24 + step)).float()
            x[:, :, c.k_real:] = 0
            logits = model(x, torch.full((len(x),), c.k_real))
            y = torch.tensor([COMMON4_IDX.index(labels[n][s])], device=device)
            (F.cross_entropy(logits[None], y) / 4).backward()
        optimizer.step()
    out = Path("results/learned_drift_joint")
    out.mkdir(exist_ok=True)
    model.cpu()
    example = (torch.rand(2, 200, 64), torch.full((2,), 52))
    compiled = torch.jit.trace(model, example)
    compiled.save(str(out / "model.pt"))
    deployed = torch.jit.load(str(out / "model.pt")).eval()
    model.to(device)
    records = []
    for n in corpora:
        test = [s for s in ckpt["splits"][n][2] if labels[n][s] in COMMON4_IDX]
        for kind, level in ([("none", 0), ("gain", 3), ("roll", 3)] +
                            [("noise", i) for i in range(1, 6)]):
            truth, predictions, weights = [], [[], [], []], []
            for s in test:
                f, a, b = sample(n, s, kind, level)
                with torch.no_grad():
                    w = model.gate(f).sigmoid()
                    mixed = torch.lerp(a, b, w)
                    if s == test[0]:
                        c = corpora[n]
                        x = torch.from_numpy(corrupt(c.X[groups[n][s]], kind, level, seed=int(s))).float()
                        x[:, :, c.k_real:] = 0
                        actual = deployed(x, torch.full((len(x),), c.k_real))
                        torch.testing.assert_close(actual, mixed.cpu(), atol=0.002, rtol=0.002)
                truth.append(COMMON4_IDX.index(labels[n][s]))
                for pred, logits in zip(predictions, (a, b, mixed)):
                    pred.append(int(logits.argmax()))
                weights.append(float(w))
            row = dict(dataset=n, kind=kind, level=level, n=len(test), mean_gate=np.mean(weights))
            for mode, pred in zip(("raw", "median", "learned"), predictions):
                row[mode] = dict(correct=int(np.sum(np.equal(truth, pred))),
                                 macro_f1=f1_score(truth, pred, average="macro"))
            records.append(row)
            print(n, kind, level, row["learned"], flush=True)
    (out / "evaluation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

