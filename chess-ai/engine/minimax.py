"""Unpruned depth-limited minimax baseline."""
from dataclasses import dataclass
from typing import Callable

import chess
from engine.evaluation import evaluate


@dataclass
class SearchResult:
    best_move: chess.Move | None
    score: int
    nodes_visited: int
    leaf_evaluations: int


def minimax_search(
    board: chess.Board,
    depth: int,
    eval_fn: Callable[[chess.Board], int] = evaluate,
) -> SearchResult:
    """Search from a White-positive scoring perspective.

    Uses the original material evaluator unless another is provided.
    """
    if depth < 1:
        raise ValueError("Search depth must be at least 1.")

    nodes_visited = 0
    leaf_evaluations = 0

    def minimax(remaining_depth: int):
        nonlocal nodes_visited, leaf_evaluations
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
                score, _ = minimax(remaining_depth - 1)
            finally:
                board.pop()

            if (maximizing and score > best_score) or (not maximizing and score < best_score):
                best_score = score
                best_move = move

        return int(best_score), best_move

    score, move = minimax(depth)
    return SearchResult(move, score, nodes_visited, leaf_evaluations)
