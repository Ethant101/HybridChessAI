"""Repeatable benchmark with median wall-clock timings.

Preserves the original results/benchmark_results.csv.
Tests both material-only and lightweight positional evaluators.
"""
import csv
import statistics
import time
from pathlib import Path

import chess

from engine.alpha_beta import alpha_beta_search
from engine.evaluation import evaluate
from engine.minimax import minimax_search
from engine.positional import evaluate_position

DEPTHS = (1, 2, 3)
TRIALS = 3
EVALUATORS = {"material": evaluate, "positional": evaluate_position}
OUTPUT = Path(__file__).resolve().parent / "results"


def positions():
    developed = chess.Board()
    # Ruy Lopez, Breyer-type setup after 14 full moves (actual developed game).
    for san in (
        "e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6",
        "O-O", "Be7", "Re1", "b5", "Bb3", "d6", "c3", "O-O",
        "h3", "Nb8", "d4", "Nbd7", "Nbd2", "Bb7", "Bc2", "Re8",
        "Nf1", "Bf8", "Ng3", "g6",
    ):
        developed.push_san(san)

    return {
        "Queen Capture": chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"),
        "Opening": chess.Board(),
        "Developed Position": developed,
        "Pawn Endgame": chess.Board("8/8/4k3/8/3P4/4K3/8/8 w - - 0 1"),
    }


def time_search(algorithm, board, depth, evaluator):
    copy = board.copy(stack=True)
    before = copy.fen()
    start = time.perf_counter_ns()
    result = algorithm(copy, depth, eval_fn=evaluator)
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
    assert copy.fen() == before, "Search modified the input board"
    return result, elapsed_ms


def main():
    OUTPUT.mkdir(exist_ok=True)
    rows = []
    summary = []

    for name, board in positions().items():
        assert board.is_valid(), f"Invalid test position: {name}"
        for eval_name, evaluator in EVALUATORS.items():
            for depth in DEPTHS:
                measurements = []
                for trial in range(1, TRIALS + 1):
                    order = (("minimax", minimax_search), ("alpha_beta", alpha_beta_search))
                    if trial % 2 == 0:
                        order = tuple(reversed(order))
                    pair = {}
                    for key, algo in order:
                        pair[key] = time_search(algo, board, depth, evaluator)
                    mm, mm_ms = pair["minimax"]
                    ab, ab_ms = pair["alpha_beta"]
                    assert mm.score == ab.score, (name, eval_name, depth)
                    assert ab.nodes_visited <= mm.nodes_visited
                    measurements.append((mm_ms, ab_ms))
                    rows.append({
                        "position": name, "evaluator": eval_name, "depth": depth,
                        "trial": trial, "minimax_ms": round(mm_ms, 3),
                        "alpha_beta_ms": round(ab_ms, 3),
                        "minimax_nodes": mm.nodes_visited,
                        "alpha_beta_nodes": ab.nodes_visited,
                        "minimax_leaves": mm.leaf_evaluations,
                        "alpha_beta_leaves": ab.leaf_evaluations,
                        "alpha_beta_cutoffs": ab.cutoffs,
                        "score": mm.score,
                    })
                mm_median = statistics.median(x for x, _ in measurements)
                ab_median = statistics.median(y for _, y in measurements)
                node_reduction = 100 * (1 - ab.nodes_visited / mm.nodes_visited)
                time_reduction = 100 * (1 - ab_median / mm_median)
                summary.append({
                    "position": name, "evaluator": eval_name, "depth": depth,
                    "minimax_nodes": mm.nodes_visited,
                    "alpha_beta_nodes": ab.nodes_visited,
                    "node_reduction_pct": round(node_reduction, 2),
                    "minimax_median_ms": round(mm_median, 3),
                    "alpha_beta_median_ms": round(ab_median, 3),
                    "median_time_reduction_pct": round(time_reduction, 2),
                })
                print(f"{name:19} {eval_name:10} depth {depth} | "
                      f"nodes saved {node_reduction:6.2f}% | "
                      f"median time saved {time_reduction:6.2f}%")

    for filename, data in (("benchmark_repeated.csv", rows),
                           ("benchmark_summary.csv", summary)):
        path = OUTPUT / filename
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
        print("Saved:", path)


if __name__ == "__main__":
    main()
