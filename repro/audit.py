"""Match saved development predictions, checkpoints, and supplementary controls."""
import csv
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

here = Path(__file__).resolve().parent
repo = here.parent
src = repo / "src"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def export(name, header, values):
    with (here / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(values)


def main():
    with np.load(here / "validation.npz", allow_pickle=False) as z:
        pred = {(str(g), int(s)): v for g, s, v in zip(z["names"], z["seeds"], z["pred"])}
        truth = z["Y"][z["va"]]
        for part in ["level", "trend", "qwen_delta"]:
            with np.load(src / part / "dev.npz", allow_pickle=False) as dev:
                for k in ("X", "Y", "S", "T", "tr", "va"):
                    assert np.array_equal(dev[k], z[k]), (part, k)
    meta = {}
    for part in ("level", "trend", "qwen_delta"):
        for row in rows(src / part / "results/best.csv"):
            meta[row["model"], int(row["seed"])] = row
    paths = {}
    for file in src.rglob("*.pt"):
        if file.parent.name not in {"gru", "qwen", "M4Q", "delta", "reconstructed", "results"}:
            continue
        if file.name == "resume.pt" or "rerun" in file.relative_to(src).parts:
            continue
        m, s = file.stem.rsplit("_", 1)
        key = (m, int(s))
        assert key not in paths, key
        paths[key] = file
    results, controls = [], []
    for key, target in pred.items():
        m, seed = key
        if seed == 0:
            results.append([m, seed, "基准", "公式复算", "repro/verify.py", "", "", "", ""])
            continue
        file = paths.pop(key)
        is_new = file.parent.name == "reconstructed"
        diff = np.max(np.abs(np.load(file.with_suffix(".npy"), allow_pickle=False) - target))
        if is_new:
            row = json.loads(file.with_suffix(".json").read_text(encoding="utf8"))
            assert diff < 0.01, key
        else:
            row = meta[key]
            assert diff == 0, key
        results.append([m, seed, "主表" if seed <= 44 else "十种子扩展",
                        "复现" if is_new else "原始", file.relative_to(repo).as_posix(),
                        row["best_epoch"], len(target), float(diff), sha256(file.read_bytes()).hexdigest()])
    assert len(results) == 81 and len(paths) == 30
    for model, expected in zip(["M1-R", "M2-R", "M2-Q-R"], [99.44, 97.77, 94.57]):
        scores = []
        for seed in range(42, 52):
            file = paths.pop((model, seed))
            arr = np.load(file.with_suffix(".npy"), allow_pickle=False)
            assert arr.shape == truth.shape and np.isfinite(arr).all()
            scores.append(np.abs(arr - truth).mean())
            assert abs(scores[-1] - float(meta[model, seed]["mae"])) < 1e-7
        assert round(np.mean(scores[:3]), 2) == expected
        controls.append([model, *scores, np.mean(scores[:3]), np.mean(scores)])
    assert not paths
    export("coverage.csv", ["模型","种子","范围","来源","路径","最佳轮次","条数","保存预测与论文最大绝对差","权重SHA256"], results)
    export("S3.csv", ["模型", *range(42,52), "前三种子MAE", "十种子MAE"], controls)
    print("已核对 3 项基准的索引、78 组网络预测和 30 组 R 标签尺度对照。")


if __name__ == "__main__":
    main()

