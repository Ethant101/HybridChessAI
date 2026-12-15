
import csv
import time
from pathlib import Path

import chess

from engine.minimax import minimax_search
from engine.alpha_beta import alpha_beta_search


# Initial experiment settings
DEPTHS = [1, 2, 3]
TRIALS = 1


def get_positions():
    """Create the chess positions used in our experiments."""

    opening = chess.Board()

    middlegame = chess.Board()
    for move in ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"]:
        middlegame.push_san(move)

    return {
        "Queen Capture": chess.Board(
            "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"
        ),
        "Opening": opening,
        "Middlegame": middlegame,
        "Endgame": chess.Board(
            "8/8/4k3/8/3P4/4K3/8/8 w - - 0 1"
        )
    }


def timed_search(algorithm, board, depth):
    """Measure the execution time of a search."""

    start = time.perf_counter()
    result = algorithm(board, depth)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return result, elapsed_ms


def main():
    results = []

    for name, board in get_positions().items():

        assert board.is_valid(), f"Invalid position: {name}"

        original_fen = board.fen()

        for depth in DEPTHS:
            for trial in range(1, TRIALS + 1):

                # Alternate execution order on repeated trials
                if trial % 2 == 1:
                    mm, mm_time = timed_search(
                        minimax_search, board, depth
                    )
                    ab, ab_time = timed_search(
                        alpha_beta_search, board, depth
                    )
                else:
                    ab, ab_time = timed_search(
                        alpha_beta_search, board, depth
                    )
                    mm, mm_time = timed_search(
                        minimax_search, board, depth
                    )

                # Verify both searches still agree
                assert mm.score == ab.score, (
                    f"Score mismatch: {name}, depth {depth}"
                )

                # Verify the board was not modified
                assert board.fen() == original_fen

                node_reduction = (
                    (1 - ab.nodes_visited / mm.nodes_visited) * 100
                )

                time_reduction = (
                    (1 - ab_time / mm_time) * 100
                )

                row = {
                    "position": name,
                    "depth": depth,
                    "trial": trial,
                    "minimax_move": (
                        mm.best_move.uci() if mm.best_move else ""
                    ),
                    "alpha_beta_move": (
                        ab.best_move.uci() if ab.best_move else ""
                    ),
                    "score": mm.score,
                    "minimax_nodes": mm.nodes_visited,
                    "alpha_beta_nodes": ab.nodes_visited,
                    "minimax_leaves": mm.leaf_evaluations,
                    "alpha_beta_leaves": ab.leaf_evaluations,
                    "cutoffs": ab.cutoffs,
                    "minimax_ms": round(mm_time, 3),
                    "alpha_beta_ms": round(ab_time, 3),
                    "node_reduction_pct": round(node_reduction, 2),
                    "time_reduction_pct": round(time_reduction, 2)
                }

                results.append(row)

                print(
                    f"{name:15} | Depth {depth} | "
                    f"Nodes saved: {node_reduction:6.2f}% | "
                    f"Time saved: {time_reduction:6.2f}%"
                )

    # Save experimental results to CSV
    output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "benchmark_results.csv"

    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved {len(results)} results to:")
    print(output_file)


if __name__ == "__main__":
    main()
