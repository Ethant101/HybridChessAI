
import chess

from engine.minimax import minimax_search
from engine.alpha_beta import alpha_beta_search


def main():
    fen = "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"
    board = chess.Board(fen)

    assert board.is_valid()

    print("=== Minimax vs Alpha-Beta ===")

    for depth in range(1, 4):
        minimax = minimax_search(board, depth)
        alpha_beta = alpha_beta_search(board, depth)

        # Alpha-beta must preserve the minimax score.
        assert minimax.score == alpha_beta.score

        # Neither algorithm should modify the original board.
        assert board.fen() == fen

        reduction = (
            100 * (1 - alpha_beta.nodes_visited / minimax.nodes_visited)
        )

        print(f"\nDepth {depth}")
        print(f"Minimax nodes:    {minimax.nodes_visited}")
        print(f"Alpha-beta nodes: {alpha_beta.nodes_visited}")
        print(f"Cutoffs:          {alpha_beta.cutoffs}")
        print(f"Node reduction:   {reduction:.2f}%")
        print(f"Score:            {alpha_beta.score}")

    print("\nAll comparisons passed!")


if __name__ == "__main__":
    main()
