"""
2D vs 3D nnU-Net on MSD Hippocampus (Dataset004), 5-fold cross-validation.

Reads fold_0..fold_4/validation/summary.json for the 2d and 3d_fullres configurations
(nnUNetTrainer_250epochs) and prints:
  - Dice per structure (1 = anterior, 2 = posterior) and their mean, per fold
  - mean ± sample SD over the 5 folds
  - a paired per-case comparison over all 260 cases (each case is validated exactly once)

Outputs (in results/):
  fold_results.csv        one row per configuration and fold
  per_case_2d_vs_3d.csv   one row per case: mean Dice of both structures, 2d vs 3d_fullres

Usage (from D:\\hippocampus_3d):
    python compare_2d_3d.py
"""
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

RESULTS = Path(r"D:/nnUNet/nnUNet_results/Dataset004_Hippocampus")
TRAINER = "nnUNetTrainer_250epochs"
CONFIGS = ["2d", "3d_fullres"]
FOLDS = range(5)
OUT_DIR = Path(__file__).resolve().parent / "results"


def load(cfg, fold):
    path = RESULTS / f"{TRAINER}__nnUNetPlans__{cfg}" / f"fold_{fold}" / "validation" / "summary.json"
    assert path.exists(), f"Missing: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    OUT_DIR.mkdir(exist_ok=True)
    fold_rows = []
    per_case = {cfg: {} for cfg in CONFIGS}

    for cfg in CONFIGS:
        for fold in FOLDS:
            s = load(cfg, fold)
            fold_rows.append({
                "config": cfg, "fold": fold, "n_cases": len(s["metric_per_case"]),
                "dice_anterior": s["mean"]["1"]["Dice"],
                "dice_posterior": s["mean"]["2"]["Dice"],
                "dice_mean": s["foreground_mean"]["Dice"],
            })
            for c in s["metric_per_case"]:
                case = re.search(r"(hippocampus_\d+)", c["prediction_file"]).group(1)
                m = c["metrics"]
                per_case[cfg][case] = (m["1"]["Dice"] + m["2"]["Dice"]) / 2

    with open(OUT_DIR / "fold_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        w.writeheader()
        w.writerows(fold_rows)

    print(f"{'config':<12}{'fold':>5}{'anterior':>11}{'posterior':>11}{'mean':>9}")
    for r in fold_rows:
        print(f"{r['config']:<12}{r['fold']:>5}{r['dice_anterior']:>11.4f}{r['dice_posterior']:>11.4f}{r['dice_mean']:>9.4f}")

    print("\nMean ± sample SD over 5 folds")
    for cfg in CONFIGS:
        rows = [r for r in fold_rows if r["config"] == cfg]
        parts = []
        for key, name in [("dice_anterior", "anterior"), ("dice_posterior", "posterior"), ("dice_mean", "mean")]:
            v = np.array([r[key] for r in rows])
            parts.append(f"{name} {v.mean():.4f} ± {v.std(ddof=1):.4f}")
        print(f"  {cfg:<12}" + "   ".join(parts))

    d2 = np.array([r["dice_mean"] for r in fold_rows if r["config"] == "2d"])
    d3 = np.array([r["dice_mean"] for r in fold_rows if r["config"] == "3d_fullres"])
    print(f"\nPer-fold difference (3d - 2d): {np.round(d3 - d2, 4).tolist()}")

    cases = sorted(per_case["2d"])
    assert sorted(per_case["3d_fullres"]) == cases, "The two configurations cover different cases"
    a = np.array([per_case["2d"][c] for c in cases])
    b = np.array([per_case["3d_fullres"][c] for c in cases])
    p = stats.wilcoxon(b, a).pvalue
    print(f"Per case ({len(cases)} cases): 3d better on {int((b > a).sum())}, "
          f"median difference {np.median(b - a):.4f}, Wilcoxon signed-rank p = {p:.1e}")
    print(f"Cases with mean Dice < 0.80: 2d {int((a < 0.80).sum())}, 3d_fullres {int((b < 0.80).sum())}")

    with open(OUT_DIR / "per_case_2d_vs_3d.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "dice_2d", "dice_3d_fullres", "difference"])
        for c, x, y in sorted(zip(cases, a, b), key=lambda t: t[2] - t[1]):
            w.writerow([c, f"{x:.4f}", f"{y:.4f}", f"{y - x:.4f}"])
    print(f"\nSaved: {OUT_DIR / 'fold_results.csv'}\n       {OUT_DIR / 'per_case_2d_vs_3d.csv'}")


if __name__ == "__main__":
    main()
