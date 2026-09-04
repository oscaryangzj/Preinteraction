"""跨模型、horizon 对比图。"""
import matplotlib.pyplot as plt


def plot_comparison(rows, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for task, model in sorted({(r["task"], r["model"]) for r in rows}):
        selected = sorted(
            (r for r in rows if r["task"] == task and r["model"] == model),
            key=lambda r: r["horizon"],
        )
        ax.plot(
            [r["horizon"] for r in selected], [r["f1"] for r in selected],
            marker="o", label=f"{task}/{model}",
        )
    ax.set(xlabel="Horizon (ms)", ylabel="F1", ylim=(0, 1), title="Direction model comparison")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140); plt.close(fig)
