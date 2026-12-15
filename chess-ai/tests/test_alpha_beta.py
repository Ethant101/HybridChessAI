
import unittest
import chess

from engine.minimax import minimax_search
from engine.alpha_beta import alpha_beta_search


class TestAlphaBeta(unittest.TestCase):

    def test_matches_minimax(self):
        """Alpha-beta must preserve minimax's score."""

        # White can capture a queen
        queen_capture = chess.Board(
            "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"
        )

        # Black can capture a queen
        black_capture = chess.Board(
            "4k3/8/8/4p3/3Q4/8/8/4K3 b - - 0 1"
        )

        # Standard starting position
        opening = chess.Board()

        # Typical developing middlegame position
        middlegame = chess.Board()

        for move in [
            "e4", "e5", "Nf3", "Nc6",
            "Bc4", "Bc5"
        ]:
            middlegame.push_san(move)

        # Simplified pawn endgame
        endgame = chess.Board(
            "8/8/4k3/8/3P4/4K3/8/8 w - - 0 1"
        )

        positions = {
            "Queen capture": queen_capture,
            "Black capture": black_capture,
            "Opening": opening,
            "Middlegame": middlegame,
            "Endgame": endgame,
        }

        for name, board in positions.items():
            self.assertTrue(board.is_valid())
            original_fen = board.fen()

            for depth in (1, 2, 3):
                with self.subTest(position=name, depth=depth):
                    mm = minimax_search(board, depth)
                    ab = alpha_beta_search(board, depth)

                    # Both algorithms must agree on the score
                    self.assertEqual(mm.score, ab.score)

                    # Alpha-beta should not visit more nodes
                    self.assertLessEqual(
                        ab.nodes_visited,
                        mm.nodes_visited
                    )

                    # Neither search should modify the board
                    self.assertEqual(board.fen(), original_fen)

                    # For nonterminal positions, moves must be legal
                    if not board.is_game_over(claim_draw=True):
                        self.assertIn(mm.best_move, board.legal_moves)
                        self.assertIn(ab.best_move, board.legal_moves)

    def test_pruning_reduces_nodes(self):
        """Verify pruning saves work in our original example."""

        board = chess.Board(
            "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"
        )

        mm = minimax_search(board, 3)
        ab = alpha_beta_search(board, 3)

        self.assertEqual(mm.score, ab.score)
        self.assertLess(ab.nodes_visited, mm.nodes_visited)
        self.assertGreater(ab.cutoffs, 0)


if __name__ == "__main__":
    unittest.main()
