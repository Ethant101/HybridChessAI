
import unittest
import chess

from engine.evaluation import evaluate
from engine.minimax import minimax_search


class TestMinimax(unittest.TestCase):

    def test_white_captures_queen(self):
        """White should capture Black's queen."""

        fen = "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"
        board = chess.Board(fen)

        self.assertTrue(board.is_valid())

        for depth in (1, 2, 3):
            with self.subTest(depth=depth):
                result = minimax_search(board, depth)

                self.assertEqual(
                    result.best_move,
                    chess.Move.from_uci("e4d5")
                )
                self.assertEqual(result.score, 100)
                self.assertEqual(board.fen(), fen)

    def test_black_captures_queen(self):
        """Black should minimize the score by capturing White's queen."""

        fen = "4k3/8/8/4p3/3Q4/8/8/4K3 b - - 0 1"
        board = chess.Board(fen)

        self.assertTrue(board.is_valid())
        self.assertEqual(evaluate(board), 800)

        for depth in (1, 2):
            with self.subTest(depth=depth):
                result = minimax_search(board, depth)

                self.assertEqual(
                    result.best_move,
                    chess.Move.from_uci("e5d4")
                )
                self.assertEqual(result.score, -100)
                self.assertEqual(board.fen(), fen)

    def test_checkmate(self):
        """Minimax should recognize a finished game."""

        fen = "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1"
        board = chess.Board(fen)

        self.assertTrue(board.is_valid())
        self.assertTrue(board.is_checkmate())

        result = minimax_search(board, 3)

        self.assertIsNone(result.best_move)
        self.assertEqual(result.score, 100000)
        self.assertEqual(result.nodes_visited, 1)
        self.assertEqual(board.fen(), fen)


if __name__ == "__main__":
    unittest.main()
