"""Compare models from their results_<model>.csv files.

Each results file has one row per seed, with one column per yam holding the number of
that yam's photos the model got right in that seed (the format Step 6 of
three_model_comparison.ipynb writes, and the format of seed_results.csv from 6 December).

Every score is pooled over all seeds. The 95% confidence intervals come from resampling
yams (not photos): in each of 5000 repeats, the healthy yams and the rotten yams are each
drawn with replacement, keeping 10 healthy and 7 rotten. Photos of one yam are not
independent, so resampling photos would make the intervals too narrow.

Use from the notebook:
    import compare_models as cm
    tables = cm.compare({"model1": "results_model1.csv", ...}, out_dir=DATASET)
Or from a terminal:
    python compare_models.py out_folder name1=results_a.csv name2=results_b.csv ...
"""
import csv
import os
import sys

import numpy as np

N_BOOT = 5000
PHOTOS_PER_YAM = 5          # used only for yam-level accuracy (majority = 3 of 5 right)

METRICS = [
    # key, plain name, what it measures
    ("accuracy", "Accuracy", "Share of all photos called correctly"),
    ("precision", "Precision (rotten)", "Of the photos called rotten, the share that really were rotten"),
    ("recall", "Recall or sensitivity (rotten)", "Of the rotten photos, the share the model caught"),
    ("specificity", "Specificity (healthy)", "Of the healthy photos, the share the model called healthy"),
    ("f1", "F1 score", "Balance of precision and recall (their harmonic mean)"),
    ("balanced_accuracy", "Balanced accuracy", "Mean of recall and specificity, so the larger class does not dominate"),
    ("mcc", "Matthews correlation coefficient", "Agreement between calls and truth, from -1 to 1; 0 is no better than guessing"),
    ("yam_accuracy", "Yam-level accuracy", "Share of yams with at least 3 of 5 photos called correctly"),
]


def read_results(path):
    """Return seeds and a dict yam -> array of correct counts (one per seed)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    yams = [c for c in rows[0] if len(c) == 3 and c[0] in "HR" and c[1:].isdigit()]
    counts = {y: np.array([int(float(r[y])) if r[y] != "" else -1 for r in rows]) for y in yams}
    return [r["seed"] for r in rows], counts


def scores(tp, tn, fp, fn):
    """All confusion-based scores from pooled counts (arrays allowed)."""
    tp, tn, fp, fn = (np.asarray(v, dtype=float) for v in (tp, tn, fp, fn))
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        specificity = np.where(tn + fp > 0, tn / (tn + fp), 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(denom > 0, (tp * tn - fp * fn) / denom, 0.0)
    return {"accuracy": (tp + tn) / (tp + tn + fp + fn), "precision": precision, "recall": recall,
            "specificity": specificity, "f1": f1, "balanced_accuracy": (recall + specificity) / 2, "mcc": mcc}


def _metrics_for(correct, healthy_idx, rotten_idx):
    """correct: yams x seeds array of right photos. Index arrays may repeat (bootstrap)."""
    tn = correct[healthy_idx].sum()
    fp = (PHOTOS_PER_YAM - correct[healthy_idx]).sum()
    tp = correct[rotten_idx].sum()
    fn = (PHOTOS_PER_YAM - correct[rotten_idx]).sum()
    out = {k: float(v) for k, v in scores(tp, tn, fp, fn).items()}
    chosen = np.concatenate([healthy_idx, rotten_idx])
    out["yam_accuracy"] = float((correct[chosen] * 2 > PHOTOS_PER_YAM).mean())
    return out


def _matrix(counts, yams):
    return np.array([counts[y] for y in yams], dtype=float)       # yams x seeds


def compare(files, out_dir=".", baseline_pairs=None, seed=2026):
    """files: dict model name -> results csv. Writes CSVs and two charts into out_dir."""
    names = list(files)
    data = {n: read_results(p) for n, p in files.items()}
    yams = sorted(set.intersection(*[set(c) for _, c in data.values()]))
    healthy = np.array([i for i, y in enumerate(yams) if y[0] == "H"])
    rotten = np.array([i for i, y in enumerate(yams) if y[0] == "R"])
    mats = {n: _matrix(data[n][1], yams) for n in names}
    for n in names:
        if (mats[n] < 0).any():
            raise ValueError(n + ": a yam has no result (all its photos were dropped); drop that yam everywhere")

    rng = np.random.default_rng(seed)
    boot_h = rng.integers(0, len(healthy), (N_BOOT, len(healthy)))
    boot_r = rng.integers(0, len(rotten), (N_BOOT, len(rotten)))

    def boot(mat):
        out = {k: np.empty(N_BOOT) for k, _, _ in METRICS}
        for b in range(N_BOOT):
            m = _metrics_for(mat, healthy[boot_h[b]], rotten[boot_r[b]])
            for k in out:
                out[k][b] = m[k]
        return out

    rows, boots, per_seed = [], {}, {}
    for n in names:
        mat = mats[n]
        est = _metrics_for(mat, healthy, rotten)
        boots[n] = boot(mat)
        per_seed[n] = [_metrics_for(mat[:, [s]], healthy, rotten) for s in range(mat.shape[1])]
        for k, label, meaning in METRICS:
            lo, hi = np.percentile(boots[n][k], [2.5, 97.5])
            seed_vals = [ps[k] for ps in per_seed[n]]
            rows.append({"model": n, "metric": k, "name": label, "what_it_measures": meaning,
                         "estimate": round(est[k], 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                         "seed_min": round(min(seed_vals), 4), "seed_max": round(max(seed_vals), 4)})
    _write(os.path.join(out_dir, "comparison_metrics.csv"), rows)

    # confusion table: mean photos per seed
    conf = []
    for n in names:
        mat, s = mats[n], mats[n].shape[1]
        tn = mat[healthy].sum() / s
        tp = mat[rotten].sum() / s
        conf.append({"model": n, "seeds": s,
                     "healthy_called_healthy_TN": round(tn, 1),
                     "healthy_called_rotten_FP": round(len(healthy) * PHOTOS_PER_YAM - tn, 1),
                     "rotten_called_healthy_FN": round(len(rotten) * PHOTOS_PER_YAM - tp, 1),
                     "rotten_called_rotten_TP": round(tp, 1)})
    _write(os.path.join(out_dir, "comparison_confusion.csv"), conf)

    # paired differences: same resampled yams for both models
    if baseline_pairs is None:
        baseline_pairs = [(names[i], names[0]) for i in range(1, len(names))]
    diffs = []
    for new, old in baseline_pairs:
        n_seeds = min(len(per_seed[new]), len(per_seed[old]))
        for k, label, _ in METRICS:
            d = boots[new][k] - boots[old][k]
            lo, hi = np.percentile(d, [2.5, 97.5])
            est = _metrics_for(mats[new], healthy, rotten)[k] - _metrics_for(mats[old], healthy, rotten)[k]
            wins = sum(per_seed[new][s][k] > per_seed[old][s][k] for s in range(n_seeds))
            diffs.append({"new": new, "old": old, "metric": k, "name": label,
                          "difference": round(est, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                          "clear": "yes" if lo > 0 or hi < 0 else "no (interval includes 0)",
                          "seeds_new_better": "%d of %d" % (wins, n_seeds)})
    _write(os.path.join(out_dir, "comparison_differences.csv"), diffs)

    # per-yam percentage correct over all seeds
    per_yam = []
    for i, y in enumerate(yams):
        row = {"yam": y, "class": "healthy" if y[0] == "H" else "rotten"}
        for n in names:
            row[n + "_pct_correct"] = round(100 * mats[n][i].sum() / (PHOTOS_PER_YAM * mats[n].shape[1]), 1)
        per_yam.append(row)
    _write(os.path.join(out_dir, "comparison_per_yam.csv"), per_yam)

    plot(rows, per_yam, names, out_dir)
    return {"metrics": rows, "confusion": conf, "differences": diffs, "per_yam": per_yam}


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot(rows, per_yam, names, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#4C4C4C", "#2E6DB4", "#D98E04", "#7B3294", "#1B7837"]
    markers = ["o", "s", "^", "D", "v"]
    keys = [k for k, _, _ in METRICS]
    labels = {"accuracy": "Accuracy", "precision": "Precision\n(rotten)", "recall": "Recall\n(rotten)",
              "specificity": "Specificity\n(healthy)", "f1": "F1 score", "balanced_accuracy": "Balanced\naccuracy",
              "mcc": "Matthews\ncorrelation\n(x 100)", "yam_accuracy": "Yam-level\naccuracy"}

    fig, axes = plt.subplots(2, 1, figsize=(10, 9), gridspec_kw={"height_ratios": [1, 1]})
    ax = axes[0]
    width = 0.8 / len(names)
    for j, n in enumerate(names):
        for i, k in enumerate(keys):
            r = next(r for r in rows if r["model"] == n and r["metric"] == k)
            x = i + (j - (len(names) - 1) / 2) * width
            e, lo, hi = 100 * r["estimate"], 100 * r["ci95_low"], 100 * r["ci95_high"]
            ax.bar(x, e, width * 0.9, color=colors[j % 5], label=n if i == 0 else None)
            ax.errorbar(x, e, yerr=[[e - lo], [hi - e]], color="black", capsize=2, lw=0.8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([labels[k] for k in keys], fontsize=9)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.axhline(50, color="grey", ls=":", lw=0.8)
    ax.set_title("a  Scores pooled over all seeds; black lines are 95% confidence intervals (yams resampled)",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, ncol=len(names), loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    yams = [r["yam"] for r in per_yam]
    for j, n in enumerate(names):
        ax.plot(range(len(yams)), [r[n + "_pct_correct"] for r in per_yam], marker=markers[j % 5],
                color=colors[j % 5], lw=0.8, label=n)
    n_h = sum(y[0] == "H" for y in yams)
    ax.axvline(n_h - 0.5, color="grey", lw=0.8)
    ax.text(n_h / 2 - 0.5, 107, "Healthy yams", ha="center", fontsize=9)
    ax.text(n_h + (len(yams) - n_h) / 2 - 0.5, 107, "Rotten yams", ha="center", fontsize=9)
    ax.axhline(50, color="grey", ls="--", lw=0.8)
    ax.set_xticks(range(len(yams)))
    ax.set_xticklabels(yams, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Photos called correctly (%)")
    ax.set_title("b  Each yam: share of its photos called correctly, all seeds together (below the dashed line = mostly wrong)",
                 loc="left", fontsize=10, pad=18)
    ax.legend(frameon=False, ncol=len(names), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "comparison_scores_and_yams.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    files = dict(a.split("=", 1) for a in sys.argv[2:])
    t = compare(files, out_dir=out)
    for r in t["metrics"]:
        print(r["model"], r["metric"], r["estimate"], r["ci95_low"], r["ci95_high"])
