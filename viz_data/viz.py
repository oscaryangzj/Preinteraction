"""单个实验的 PR 曲线和混淆矩阵。"""
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation import binary_metrics, pr_curve


def plot_result(y, p, threshold, path, title):
    precision, recall, _ = pr_curve(y, p)
    m = binary_metrics(y, p, threshold)
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    axes[0].plot(recall, precision)
    axes[0].set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1), title="PR curve")
    axes[0].grid(alpha=.25)
    axes[1].imshow(cm, cmap="Blues")
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="True", title="Confusion matrix")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, cm[i, j], ha="center", va="center")
    axes[2].hist(p[np.asarray(y) == 0], alpha=.6, label="negative")
    axes[2].hist(p[np.asarray(y) == 1], alpha=.6, label="positive")
    axes[2].axvline(threshold, color="black", linestyle="--")
    axes[2].set(xlabel="Probability", ylabel="Count", title="Score distribution")
    axes[2].legend()
    fig.suptitle(title); fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140); plt.close(fig)
