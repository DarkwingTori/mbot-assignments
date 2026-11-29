"""Make results/summary.png from the JSON files in results/.

    python3 -m ml_navigation.make_plots
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def main():
    bug, wall = load("tuning_bug.json"), load("tuning_wall.json")
    ev = load("perception_eval.json")["open_loop"]
    levels = list(ev)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    for data, label in ((bug, "bug navigation"), (wall, "wall following")):
        hist = np.array(data["search"]["train_reward_history"])
        ax[0].plot(np.maximum.accumulate(hist), label=label)
    ax[0].axvline(bug["search"]["n_init"] - 0.5, color="gray", ls=":", lw=1)
    ax[0].set_xlabel("evaluation number")
    ax[0].set_ylabel("best training reward so far")
    ax[0].set_title("Bayesian optimization of controller parameters")
    ax[0].legend()

    x = np.arange(len(levels))
    for k, (metric, title, ax_i) in enumerate((
            ("blocked_f1", "Is the path blocked? (F1, higher is better)", 1),
            ("nearest_dist_mae_m", "Nearest obstacle distance error (m, lower is better)", 2))):
        for method, color in (("rules", "tab:gray"), ("learned", "tab:blue")):
            ax[ax_i].plot(x, [ev[l][method][metric] for l in levels], "o-",
                          color=color, label=method)
        ax[ax_i].set_xticks(x)
        ax[ax_i].set_xticklabels(levels)
        ax[ax_i].set_xlabel("Lidar noise level (simulated)")
        ax[ax_i].set_title(title, fontsize=10)
        ax[ax_i].legend()

    fig.suptitle("All results are from simulation", fontsize=9, y=0.02)
    fig.tight_layout()
    out = os.path.join(RESULTS, "summary.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
