import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score

import evaluate


REPORT_PATH = "artifacts/reports/evaluation.json"

DISPLAY_NAMES = {
    "base_zero_shot": "Base\n(zero-shot)",
    "finetuned": "Fine-tuné\n(LoRA)",
}

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
BASE_COLOR = "#b5b5b5"
FINETUNED_COLOR = "#257de0"


def score(result, labels):
    samples = result["samples"]
    expected = [s["expected"] for s in samples]
    predicted = [evaluate.parse_category(s["raw_output"]) for s in samples]
    per_class = f1_score(expected, predicted, labels=labels, average=None, zero_division=0)
    ranked = sorted(zip(per_class, labels))
    return {
        "macro_f1": per_class.mean(),
        "accuracy": accuracy_score(expected, predicted),
        "correct": sum(e == p for e, p in zip(expected, predicted)),
        "total": len(samples),
        "unknown": predicted.count(evaluate.UNKNOWN),
        "good_classes": sum(f >= 0.8 for f in per_class),
        "zero_classes": sum(f == 0 for f in per_class),
        "worst": ranked[:3],
    }


def tooltip_text(name, stats, baseline):
    lines = [
        DISPLAY_NAMES[name].replace("\n", " "),
        f"F1 macro   {stats['macro_f1']:.3f}",
        f"Accuracy   {stats['accuracy']:.3f}  ({stats['correct']}/{stats['total']})",
        f"Non reconnues   {stats['unknown']}",
        f"Classes F1 ≥ 0.8   {stats['good_classes']}",
        f"Classes F1 = 0     {stats['zero_classes']}",
    ]
    if baseline is not None:
        lines.append(f"Gain vs zero-shot   {stats['macro_f1'] - baseline:+.3f}")
    lines.append("Pires classes :")
    lines += [f"  {label}  {f:.2f}" for f, label in stats["worst"]]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Graphe du F1 macro avant/après fine-tuning")
    parser.add_argument("--report", default=REPORT_PATH)
    parser.add_argument("--output", default=None, help="PNG de sortie (défaut : à côté du rapport)")
    parser.add_argument("--no-show", action="store_true", help="enregistre le PNG sans ouvrir de fenêtre")
    args = parser.parse_args()

    if args.no_show:
        matplotlib.use("Agg")

    report = json.loads(Path(args.report).read_text())
    labels = report["labels"]
    evaluate.LABELS[:] = labels

    names = [n for n in DISPLAY_NAMES if n in report["results"]]
    stats = {n: score(report["results"][n], labels) for n in names}
    baseline = stats["base_zero_shot"]["macro_f1"] if "base_zero_shot" in stats else None
    minimum_f1 = report.get("minimum_f1")

    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    fig.canvas.manager.set_window_title("Évaluation Banking77")
    ax.set_facecolor(SURFACE)

    y = list(range(len(names)))[::-1]
    values = [stats[n]["macro_f1"] for n in names]
    colors = [FINETUNED_COLOR if n == "finetuned" else BASE_COLOR for n in names]
    bars = ax.barh(y, values, height=0.55, color=colors, zorder=2)

    for yi, value in zip(y, values):
        ax.text(value + 0.012, yi, f"{value:.2f}", va="center", ha="left",
                fontsize=11, color=TEXT_PRIMARY, fontweight="bold")

    if minimum_f1 is not None:
        ax.axvline(minimum_f1, color=TEXT_SECONDARY, linestyle=(0, (4, 3)), linewidth=1.2, zorder=3)
        ax.text(minimum_f1 - 0.01, len(names) - 0.45, f"seuil {minimum_f1:.2f}", ha="right", va="bottom",
                fontsize=9, color=TEXT_SECONDARY)

    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY_NAMES[n] for n in names], fontsize=10, color=TEXT_PRIMARY)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(names) - 0.1)
    ax.set_xlabel("F1 macro", fontsize=10, color=TEXT_SECONDARY)
    ax.tick_params(axis="x", colors=TEXT_SECONDARY, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title(
        f"Banking77 ({report['test_samples']} requêtes test, {len(labels)} classes)"
        + (" · décodage contraint" if report.get("constrained") else ""),
        loc="left", fontsize=12, color=TEXT_PRIMARY, pad=18,
    )
    fig.tight_layout()

    output = Path(args.output) if args.output else Path(args.report).with_suffix(".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, facecolor=SURFACE)
    print(f"Graphe : {output}")

    if args.no_show:
        return

    tooltip = ax.annotate(
        "", xy=(0, 0), xytext=(12, 0), textcoords="offset points",
        fontsize=9, color=TEXT_PRIMARY, family="monospace", multialignment="left", zorder=10,
        bbox=dict(boxstyle="round,pad=0.6", fc=SURFACE, ec=GRID, lw=1),
    )
    tooltip.set_visible(False)
    texts = {bar: tooltip_text(n, stats[n], baseline if n != "base_zero_shot" else None)
             for bar, n in zip(bars, names)}

    def on_move(event):
        hovered = next((b for b in bars if event.inaxes == ax and b.contains(event)[0]), None)
        if hovered is None:
            if tooltip.get_visible():
                tooltip.set_visible(False)
                fig.canvas.draw_idle()
            return
        tooltip.xy = (event.xdata, event.ydata)
        left = event.xdata > 0.45
        tooltip.set_ha("right" if left else "left")
        tooltip.set_va("bottom" if event.ydata < len(names) / 2 - 0.5 else "top")
        tooltip.set_position((-12 if left else 12, 0))
        tooltip.set_text(texts[hovered])
        tooltip.set_visible(True)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_move)
    plt.show()


if __name__ == "__main__":
    main()
