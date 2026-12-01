#!/usr/bin/env python3
"""Generate publication-ready digital vector figures for report/report.tex from committed data and results."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import perturb_and_metrics as pm


def main():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        sys.exit(f"matplotlib is required to regenerate figures: {exc}")

    summary = json.loads((ROOT / "results" / "nous_eval" / "summary.json").read_text(encoding="utf-8"))
    icsi = [json.loads(l) for l in (ROOT / "data" / "icsi_rebuilt_snippets.jsonl").read_text(encoding="utf-8").splitlines()]
    scotus = [json.loads(l) for l in (ROOT / "data" / "scotus_ot2026" / "snippets_masked.jsonl").read_text(encoding="utf-8").splitlines()]

    icsi_heur = pm.heuristic_baselines(icsi)
    scotus_heur = pm.heuristic_baselines(scotus)
    models = summary["models"]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 1.96), gridspec_kw={"width_ratios": [1.02, 1.05]})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.81, bottom=0.23, wspace=0.24)

    # Panel A: Zero-shot accuracy transfer from ICSI-150 to post-cutoff SCOTUS-333 Masked
    cats_a = ["More words\n(heuristic)", "GPT-4o-mini", "Llama-3.3\n70B", "Gemma-4\n26B"]
    icsi_acc = [
        100 * icsi_heur["more_words"]["accuracy"],
        100 * models["gpt-4o-mini"]["arms"]["icsi_clean"]["accuracy"],
        100 * models["llama-3.3-70b"]["arms"]["icsi_clean"]["accuracy"],
        100 * models["gemma-4-26b"]["arms"]["icsi_clean"]["accuracy"],
    ]
    scotus_acc = [
        100 * scotus_heur["more_words"]["accuracy"],
        100 * models["gpt-4o-mini"]["arms"]["scotus_masked"]["accuracy"],
        100 * models["llama-3.3-70b"]["arms"]["scotus_masked"]["accuracy"],
        100 * models["gemma-4-26b"]["arms"]["scotus_masked"]["accuracy"],
    ]

    x1 = np.arange(len(cats_a))
    w1 = 0.34
    b1 = ax1.bar(x1 - w1 / 2, icsi_acc, w1, label="ICSI-150 (rebuilt)", color="#4c78a8", edgecolor="white", linewidth=0.5)
    b2 = ax1.bar(x1 + w1 / 2, scotus_acc, w1, label="SCOTUS-333 (masked)", color="#e45756", edgecolor="white", linewidth=0.5)
    ax1.axhline(50.0, color="#555555", linestyle="--", linewidth=0.85, label="50% chance", zorder=1)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6)

    ax1.set_title("(a) Post-Cutoff Domain Transfer (Accuracy %)", fontweight="bold", pad=6)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats_a)
    ax1.set_ylim(30, 88)
    ax1.set_ylabel("Accuracy (%)")
    ax1.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper left", ncol=2, columnspacing=0.9, handlelength=1.3, bbox_to_anchor=(0.0, 1.04))

    # Panel B: Decision flip rate under grammar & letter-swap perturbations
    cats_b = ["ICSI\nNo comma", "SCOTUS\nNo comma", "SCOTUS\nExtra comma", "SCOTUS\nA/B swap"]
    keys_b = ["icsi_no_commas", "scotus_masked_no_commas", "scotus_masked_extra_commas", "scotus_masked_letter_swap"]
    x2 = np.arange(len(cats_b))
    w2 = 0.255
    specs = [
        ("gemma-4-26b", "Gemma-4-26B", "#2b5c8f"),
        ("llama-3.3-70b", "Llama-3.3-70B", "#f58518"),
        ("gpt-4o-mini", "GPT-4o-mini", "#72b7b2"),
    ]
    for idx, (slug, label, color) in enumerate(specs):
        vals = [100 * models[slug]["flips"][k]["flip_rate"] for k in keys_b]
        bars = ax2.bar(x2 + (idx - 1) * w2, vals, w2, label=label, color=color, edgecolor="white", linewidth=0.5)
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=5.7)

    ax2.set_title("(b) Perturbation Decision Flip Rate (%)", fontweight="bold", pad=6)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats_b)
    ax2.set_ylim(0, 49)
    ax2.set_ylabel("Flipped Decisions (%)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper left", ncol=1, handlelength=1.2)

    out_pdf = ROOT / "report" / "fig_scotus_transfer.pdf"
    fig.savefig(out_pdf)
    print(f"wrote {out_pdf}")

    if len(sys.argv) > 2 and sys.argv[1] == "--preview":
        out_png = Path(sys.argv[2])
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=220)
        print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
