"""Reconstruct level GRU fits using the archived architecture and training protocol."""
import argparse
from pathlib import Path
from train_delta import fit, root, np, torch

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=root / "rerun_level")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 52)))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(root.parents[1] / "repro/validation.npz", allow_pickle=False) as data:
        ref = dict(zip(zip(data["names"], data["seeds"]), data["pred"]))
    print("PyTorch", torch.__version__)
    for seed in args.seeds:
        for name in ("M2-Q", "M1", "M2"):
            fit(seed, name, "level", args.out)
            pred = np.load(args.out / f"{name}_{seed}.npy")
            gap = abs(pred - ref[name, seed]).max()
            print(name, seed, "max absolute difference from archive", gap, flush=True)
