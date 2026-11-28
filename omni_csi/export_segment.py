"""Export and evaluate one CPU model. Each call receives one recording as
[N,200,64] amplitude windows (zero padded) and its valid subcarrier count.
"""
import json
from pathlib import Path

import torch
from sklearn.metrics import f1_score

from omni_csi.data import load_corpus, make_input
from omni_csi.ontology import COMMON4_IDX
from omni_csi.run_eval import corrupt, load_model


class SegmentClassifier(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("classes", torch.tensor(COMMON4_IDX))

    def forward(self, amplitude, valid_count):
        # Estimate fast fluctuations relative to total within-window motion.
        # A three-frame median suppresses impulses while preserving edges.
        padded = torch.cat((amplitude[:, :1], amplitude, amplitude[:, -1:]), dim=1)
        smooth = padded.unfold(1, 3, 1).median(dim=-1).values
        residual = (amplitude - smooth).abs().mean(dim=1, keepdim=True)
        motion = (amplitude - amplitude.mean(dim=1, keepdim=True)).abs().mean(dim=1, keepdim=True)
        weight = (residual / (motion + 1e-6)).clamp(0, 1)
        clean = amplitude + weight * (smooth - amplitude)
        inputs = make_input(clean, valid_count)
        return self.encoder(inputs)["logits"].index_select(1, self.classes).mean(0)


def main():
    torch.set_num_threads(4)
    encoder, checkpoint = load_model("results/indomain_common4/ckpt.pt", "cpu")
    model = SegmentClassifier(encoder).eval()
    out = Path("results/common4_segment")
    out.mkdir(exist_ok=True)
    example = (torch.rand(2, 200, 64), torch.tensor([52, 52]))
    compiled = torch.jit.trace(model, example)
    compiled.save(str(out / "model.pt"))
    compiled = torch.jit.load(str(out / "model.pt")).eval()
    rows = []
    for name in ("sw", "espfi", "losnlos"):
        corpus = load_corpus(name)
        groups = corpus.seg_to_idx()
        labels = corpus.seg_label()
        segments = [s for s in checkpoint["splits"][name][2] if labels[s] in COMMON4_IDX]
        recordings = {int(s): groups[s] for s in segments}
        if name == "losnlos":
            train, val, _ = checkpoint["splits"][name]
            def source(s):
                return corpus.seg_names[s].rsplit("_w", 1)[0]
            seen = {source(s) for s in train + val}
            owners = {}
            recordings = {}
            for s in segments:
                if source(s) not in seen:
                    owner = owners.setdefault(source(s), s)
                    recordings.setdefault(owner, []).extend(groups[s])
        for kind, level in (("none", 0), ("gain", 3), ("noise", 1), ("noise", 5)):
            truth, base, adaptive = [], [], []
            for s, indices in recordings.items():
                x = torch.from_numpy(corrupt(corpus.X[indices], kind, level, seed=int(s))).float()
                x[:, :, corpus.k_real:] = 0
                counts = torch.full((len(x),), corpus.k_real)
                with torch.inference_mode():
                    logits = encoder(make_input(x, counts))["logits"][:, COMMON4_IDX].mean(0)
                    scores = compiled(x, counts)
                    if not truth:
                        torch.testing.assert_close(scores, model(x, counts))
                truth.append(COMMON4_IDX.index(labels[s]))
                base.append(int(logits.argmax()))
                adaptive.append(int(scores.argmax()))
            for mode, pred in (("baseline", base), ("adaptive", adaptive)):
                rows.append(dict(dataset=name, kind=kind, level=level, mode=mode,
                                 n=len(truth), correct=sum(a == b for a,b in zip(pred, truth)),
                                 macro_f1=f1_score(truth, pred, labels=range(4), average="macro")))
            print(rows[-2:], flush=True)
        (out / "evaluation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

