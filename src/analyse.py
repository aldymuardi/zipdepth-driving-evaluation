"""Recalculate every published number from the stored results. No GPU and no model are needed.

    python src/analyse.py --results results --out analysis

The planned analysis was fixed before any test result was seen. The function `extra_analysis`
was added afterwards and is reported separately.

Aldy Muardi, 2026. Written with AI assistance.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

import metrics

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ("TEST01", "TEST02", "TEST03")
MODELS = {"zipdepth": "ZipDepth", "vda": "VDA Small"}
TAGS = {"zipdepth": "ZIP", "vda": "VDA"}
SIZES = (256, 320, 384)
DRIVE = re.compile(r"\d{4}_\d\d_\d\d_drive_\d{4}")
# Drives that have the same number of frames as a Virtual KITTI scene (see docs/protocol.md)
VKITTI_LIKE = {"2011_09_26_drive_0009", "2011_10_03_drive_0047"}


def ordinal_accuracy(results, labels):
    """Share of labelled pairs for which a model gives the nearer point the larger value."""
    maps = {}
    for clip in CLIPS:
        for m in MODELS:
            with np.load(results / "label_depth" / f"{clip}_{m}.npz") as z:
                maps.update({(m, clip, int(f)): d for f, d in zip(z["frames"], z["depth"])})
    pairs = {m: metrics.score_pairs(labels, lambda c, f: maps[m, c, f]) for m in MODELS}
    median = {m: metrics.score_pairs(labels, lambda c, f: maps[m, c, f], "median3") for m in MODELS}

    def interval(values):
        return [round(100 * x, 1) for x in metrics.bootstrap_by_frame(values)]

    groups = {"all": lambda r: True, **{c: (lambda r, c=c: r["clip"] == c) for c in CLIPS},
              "same label in 3 of 3 rounds": lambda r: r["votes"] == "3 of 3",
              "same label in 2 of 3 rounds": lambda r: r["votes"] == "2 of 3",
              "two road users": lambda r: r["pair_type"] == "two road users",
              "includes other object": lambda r: r["pair_type"] != "two road users"}
    out = {}
    for name, keep in groups.items():
        g = out[name] = {}
        for m, rows in pairs.items():
            x = [r for r in rows if keep(r)]
            g[m] = {"correct": sum(r["correct"] for r in x), "pairs": len(x), "percent": 100 * float(np.mean([r["correct"] for r in x])),
                    "ci95": interval([(r["clip"], r["frame"], r["correct"]) for r in x])}
        both = [(a, b) for a, b in zip(pairs["zipdepth"], pairs["vda"]) if keep(a)]
        g["difference"] = {"points": g["zipdepth"]["percent"] - g["vda"]["percent"],
                           "ci95": interval([(a["clip"], a["frame"], a["correct"] - b["correct"]) for a, b in both])}
    out["median 3x3 reading, correct"] = {m: sum(r["correct"] for r in rows) for m, rows in median.items()}
    return out, pairs


def read_eigen(results, size):
    with open(results / "kitti_eigen" / f"KITTI_ZIP_{size}_per_sample.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    drives = np.array([DRIVE.search(r["filename"])[0] for r in rows])
    return np.array([[float(r[k]) for k in ("abs_rel", "delta1", "rmse")] for r in rows]), drives


def kitti_accuracy(results):
    """ZipDepth on the KITTI Eigen split, for all images and without the Virtual KITTI-like drives."""
    out = {}
    for size in SIZES:
        values, drives = read_eigen(results, size)
        like = np.isin(drives, list(VKITTI_LIKE))
        out[str(size)] = {str(int(k.sum())): dict(zip(("abs_rel", "delta1", "rmse"), values[k].mean(0).tolist()))
                          for k in (np.ones(len(like), bool), ~like, like)}
    return out


def scale_stability(results):
    out = {}
    for seq in ("SEQ01", "SEQ02"):
        for m, tag in TAGS.items():
            j = json.loads((results / "kitti_sequences" / f"{seq}_{tag}_metrics.json").read_text())
            out[f"{seq} {m}"] = {k: v for k, v in j.items() if not isinstance(v, list)}
    return out


def speed(results):
    """Pipeline speed: resize, transfer, model, alignment and return to the CPU."""
    with open(results / "runs.csv", newline="", encoding="utf-8-sig") as f:
        runs = {r["run_id"]: r for r in csv.DictReader(f)}
    out = {}
    for clip in CLIPS:
        for m, tag in TAGS.items():
            r = [runs[f"{clip}_{tag}_R{k}"] for k in (1, 2, 3)]
            fps = [float(x["pipeline_fps"]) for x in r]
            out[f"{clip} {m}"] = {"fps_median": float(np.median(fps)), "fps_min": min(fps), "fps_max": max(fps),
                                  "model_ms_median": float(np.median([float(x["model_ms_per_frame"]) for x in r])),
                                  "peak_gpu_gb": max(float(x["peak_gpu_mb"] or 0) for x in r) / 1024}
    return out


def extra_analysis(results, labels, pairs):
    """Exploratory. Added after the results were known, so it was not part of the protocol."""
    lower = {r["id"]: "a" if float(r["ay"]) > float(r["by"]) else "b" for r in labels}
    rule = {}
    for name in ("all", *CLIPS):
        x = [r for r in pairs["zipdepth"] if name in ("all", r["clip"])]
        rule[name] = [sum(lower[r["id"]] == r["label"] for r in x), len(x)]
    base, drives = read_eigen(results, 384)
    names, rng, sizes = sorted(set(drives)), np.random.default_rng(0), {}
    for size in (256, 320):
        d = read_eigen(results, size)[0][:, 0] - base[:, 0]
        total = np.array([d[drives == n].sum() for n in names])
        count = np.array([(drives == n).sum() for n in names])
        pick = rng.integers(0, len(names), (10_000, len(names)))
        sizes[f"{size} minus 384"] = {"absrel_points": 100 * float(d.mean()),
                                      "ci95_by_drive": (100 * np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])).tolist(),
                                      "drives_improved": int((total < 0).sum()), "drives": len(names)}
    return {"rule 'the lower point is nearer', [correct, pairs]": rule, "kitti input size": sizes}


def table(title, head, rows):
    text = [f"\n### {title}\n", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(text + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def report(s):
    """All main tables as Markdown."""
    ci = lambda x: f"{x[0]:.1f} to {x[1]:.1f}"
    score = lambda x: f"{x['correct']}/{x['pairs']} ({x['percent']:.1f}%)"
    o, k, z, v = s["ordinal_accuracy"], s["kitti_accuracy"], s["scale_stability"], s["speed"]
    groups = [g for g in o if "difference" in o[g]]
    parts = [
        table("Ordinal accuracy", ["Pairs", "ZipDepth", "VDA Small", "Difference (points)", "95% CI"],
              [[g, score(o[g]["zipdepth"]), score(o[g]["vda"]), f"{o[g]['difference']['points']:+.1f}", ci(o[g]["difference"]["ci95"])] for g in groups]),
        table("Speed on Tesla T4, FP32", ["Clip", "Model", "Median FPS", "Range", "Peak GPU memory (GB)"],
              [[n.split()[0], MODELS[n.split()[1]], f"{x['fps_median']:.1f}", f"{x['fps_min']:.1f}-{x['fps_max']:.1f}", f"{x['peak_gpu_gb']:.1f}"] for n, x in v.items()]),
        table("Scale stability on KITTI sequences", ["Sequence", "Model", "AbsRel, one fit per frame", "AbsRel, one fit per sequence", "Instability (points)"],
              [[n.split()[0], MODELS[n.split()[1]], f"{100 * x['absrel_per_frame']:.2f}%", f"{100 * x['absrel_sequence']:.2f}%", f"{100 * x['instability']:.2f}"] for n, x in z.items()]),
        table("ZipDepth on KITTI Eigen", ["Input short side", "Images", "AbsRel", "delta1", "RMSE (m)"],
              [[size, n, f"{100 * x['abs_rel']:.1f}%", f"{100 * x['delta1']:.1f}%", f"{x['rmse']:.2f}"] for size, sets in k.items() for n, x in sets.items()]),
    ]
    return "\n".join(parts) + "\n"


def figures(s, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#191919", "#666666", "#e4e4e4"
    colour = {"zipdepth": "#257de0", "vda": "#f47230"}
    plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": grid})
    names = {"all": "All clips", "TEST01": "City, day", "TEST02": "Dense traffic, day", "TEST03": "Motorway, night"}
    fig, ax = plt.subplots(figsize=(8, 3.9), layout="constrained")
    for j, name in enumerate(names):
        for m, dy in (("zipdepth", -0.15), ("vda", 0.15)):
            x = s["ordinal_accuracy"][name][m]
            ax.plot(x["ci95"], [j + dy] * 2, color=colour[m], lw=2, solid_capstyle="round")
            ax.plot(x["percent"], j + dy, "o", ms=9, color=colour[m], mec="white", mew=1.5, label=MODELS[m] if j == 0 else None)
            ax.text(103, j + dy, f"{x['percent']:.1f}%", va="center", color=ink)
    ax.set_yticks(range(len(names)), [f"{t}\n({s['ordinal_accuracy'][n]['zipdepth']['pairs']} pairs)" for n, t in names.items()])
    ax.set(xlim=(60, 110), ylim=(3.5, -0.5), xticks=range(60, 101, 10), xlabel="Correctly ordered pairs (%), with 95% interval")
    ax.grid(axis="x", color=grid, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    fig.legend(loc="outside upper left", ncols=2, frameon=False)
    fig.savefig(out / "ordinal_accuracy.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 2.7), layout="constrained")
    values = [100 * s["kitti_accuracy"][str(n)]["652"]["abs_rel"] for n in SIZES]
    bars = ax.barh([f"{n} px" for n in SIZES], values, height=0.5, color=colour["zipdepth"])
    ax.bar_label(bars, [f"{x:.1f}%" for x in values], padding=6, color=ink)
    ax.invert_yaxis(); ax.tick_params(length=0)
    ax.set(xlim=(0, 14), xlabel="AbsRel on 652 KITTI images (lower is better)", ylabel="Input short side")
    ax.grid(axis="x", color=grid, lw=0.8); ax.set_axisbelow(True)
    fig.savefig(out / "kitti_input_size.png", dpi=160); plt.close(fig)


def main(results=ROOT / "results", labels=ROOT / "data" / "labels.csv", out="analysis"):
    results, out = Path(results), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    labels = metrics.load_labels(labels)
    ordinal, pairs = ordinal_accuracy(results, labels)
    summary = {"ordinal_accuracy": ordinal, "kitti_accuracy": kitti_accuracy(results), "scale_stability": scale_stability(results),
               "speed": speed(results), "added_after_the_results": extra_analysis(results, labels, pairs)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "tables.md").write_text(report(summary), encoding="utf-8")
    for m, rows in pairs.items():
        with open(out / f"pairs_{m}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    figures(summary, out)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=ROOT / "results")
    p.add_argument("--labels", default=ROOT / "data" / "labels.csv")
    p.add_argument("--out", default="analysis")
    a = p.parse_args()
    print(report(main(a.results, a.labels, a.out)))
