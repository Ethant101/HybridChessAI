import unittest
import chess
from engine.evaluation import evaluate
from engine.positional import evaluate_position
from engine.minimax import minimax_search
from engine.alpha_beta import alpha_beta_search


class TestPositional(unittest.TestCase):
    def test_equal_initial_setup(self):
        board = chess.Board()
        self.assertEqual(evaluate_position(board), 0)

    def test_evaluator_does_not_change_board(self):
        board = chess.Board()
        original = board.fen()
        evaluate_position(board)
        self.assertEqual(board.fen(), original)

    def test_positional_alpha_beta_matches_minimax(self):
        board = chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
        a = minimax_search(board, 2, eval_fn=evaluate_position)
        b = alpha_beta_search(board, 2, eval_fn=evaluate_position)
        self.assertEqual(a.score, b.score)
        self.assertEqual(a.best_move, chess.Move.from_uci("e4d5"))
        self.assertEqual(evaluate(board), -800)


if __name__ == "__main__":
    unittest.main()
