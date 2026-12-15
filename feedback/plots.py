"""Static figures for the report and repository."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#15294b"
BLUE = "#3957cb"
RED = "#c74455"
TEAL = "#087e70"


def plot(result, out):
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
        }
    )
    eda = result["eda_train"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, values, title, color in zip(
        axes.flat,
        [
            result["counts"]["train"],
            eda["length_bins"],
            eda["frequent"],
            eda["negative"],
        ],
        [
            "Reviews by sentiment",
            "Review length in words",
            "Most frequent words",
            "Frequent words in negative reviews",
        ],
        [TEAL, BLUE, BLUE, RED],
    ):
        keys = list(values)[:8][::-1]
        bars = ax.barh(keys, [values[k] for k in keys], color=color, height=0.65)
        ax.set_title(title, loc="left")
        ax.bar_label(bars, padding=5)
        ax.set_xticks([])
        ax.margins(x=0.18)
        ax.tick_params(length=0)
    fig.savefig(out / "training.png", dpi=135)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), layout="constrained")
    labels = result["labels"]
    for ax, (name, report) in zip(axes.flat, result["test"].items()):
        counts = np.array(report["matrix"])
        share = counts / np.array([report[k]["support"] for k in labels])[:, None]
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_title(name)
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.tick_params(length=0)
        for (i, j), count in np.ndenumerate(counts):
            ax.text(
                j,
                i,
                str(count),
                ha="center",
                va="center",
                color="white" if share[i, j] > 0.55 else INK,
            )
    fig.savefig(out / "confusion.png", dpi=135)
    plt.close(fig)
