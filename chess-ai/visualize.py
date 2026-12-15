
import csv
from pathlib import Path

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "results" / "benchmark_results.csv"
FIGURE_DIR = BASE_DIR / "results" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_results():
    """Load benchmark data, using trial 1 for node counts."""

    with CSV_FILE.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    # Node counts are deterministic under our current search setup.
    return [r for r in rows if int(r["trial"]) == 1]


def plot_node_reduction(rows):
    """Compare pruning percentages across positions."""

    plt.figure(figsize=(9, 5))

    positions = sorted(set(r["position"] for r in rows))

    for position in positions:
        data = sorted(
            [r for r in rows if r["position"] == position],
            key=lambda r: int(r["depth"])
        )

        depths = [int(r["depth"]) for r in data]
        reductions = [
            float(r["node_reduction_pct"]) for r in data
        ]

        plt.plot(
            depths,
            reductions,
            marker="o",
            linewidth=2,
            label=position
        )

    plt.title("Alpha-Beta Pruning Efficiency")
    plt.xlabel("Search Depth (Ply)")
    plt.ylabel("Node Reduction (%)")
    plt.xticks(sorted(set(int(r["depth"]) for r in rows)))
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "node_reduction.png",
        dpi=200
    )
    plt.close()


def plot_node_comparison(rows):
    """Create one node comparison graph per position."""

    positions = sorted(set(r["position"] for r in rows))

    for position in positions:
        data = sorted(
            [r for r in rows if r["position"] == position],
            key=lambda r: int(r["depth"])
        )

        depths = [int(r["depth"]) for r in data]
        minimax_nodes = [
            int(r["minimax_nodes"]) for r in data
        ]
        alpha_nodes = [
            int(r["alpha_beta_nodes"]) for r in data
        ]

        plt.figure(figsize=(8, 5))

        plt.plot(
            depths, minimax_nodes,
            marker="o", linewidth=2, label="Minimax"
        )

        plt.plot(
            depths, alpha_nodes,
            marker="s", linewidth=2, label="Alpha-Beta"
        )

        plt.title(f"Search Tree Growth: {position}")
        plt.xlabel("Search Depth (Ply)")
        plt.ylabel("Nodes Visited")
        plt.xticks(depths)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        filename = position.lower().replace(" ", "_")

        plt.savefig(
            FIGURE_DIR / f"{filename}_nodes.png",
            dpi=200
        )
        plt.close()


def main():
    rows = load_results()

    plot_node_reduction(rows)
    plot_node_comparison(rows)

    print("Graphs generated successfully!")
    print(f"Saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
