"""Classify a single 200 Hz Watchman ESP32 CSI CSV recording."""
import argparse

import torch

from omni_csi.build_cache import load_csi_csv, pad_sub, windows
from omni_csi.ontology import COMMON4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--model", default="results/learned_drift_joint/model.pt")
    args = parser.parse_args()
    _, _, amplitude, _ = load_csi_csv(args.csv)
    frames = windows(amplitude[::2])
    if frames is None:
        parser.error("recording requires at least 200 frames after downsampling")
    inputs = torch.from_numpy(pad_sub(frames)).float()
    valid = torch.full((len(inputs),), min(64, amplitude.shape[1]))
    model = torch.jit.load(args.model, map_location="cpu").eval()
    with torch.inference_mode():
        scores = model(inputs, valid)
    print(COMMON4[int(scores.argmax())])


if __name__ == "__main__":
    main()

