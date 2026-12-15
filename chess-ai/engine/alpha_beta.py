"""Depth-limited minimax with alpha-beta pruning."""
from dataclasses import dataclass
from typing import Callable

import chess
from engine.evaluation import evaluate


@dataclass
class AlphaBetaResult:
    best_move: chess.Move | None
    score: int
    nodes_visited: int
    leaf_evaluations: int
    cutoffs: int


def alpha_beta_search(
    board: chess.Board,
    depth: int,
    eval_fn: Callable[[chess.Board], int] = evaluate,
) -> AlphaBetaResult:
    if depth < 1:
        raise ValueError("Search depth must be at least 1.")

    nodes_visited = 0
    leaf_evaluations = 0
    cutoffs = 0

    def search(remaining_depth: int, alpha: float, beta: float):
        nonlocal nodes_visited, leaf_evaluations, cutoffs
        nodes_visited += 1
        if remaining_depth == 0 or board.is_game_over(claim_draw=True):
            leaf_evaluations += 1
            return eval_fn(board), None

        maximizing = board.turn == chess.WHITE
        best_score = float("-inf") if maximizing else float("inf")
        best_move = None

        for move in list(board.legal_moves):
            board.push(move)
            try:
                score, _ = search(remaining_depth - 1, alpha, beta)
            finally:
                board.pop()

            if (maximizing and score > best_score) or (not maximizing and score < best_score):
                best_score = score
                best_move = move

            if maximizing:
                alpha = max(alpha, best_score)
            else:
                beta = min(beta, best_score)

            if alpha >= beta:
                cutoffs += 1
                break

        return int(best_score), best_move

    score, move = search(depth, float("-inf"), float("inf"))
    return AlphaBetaResult(move, score, nodes_visited, leaf_evaluations, cutoffs)
