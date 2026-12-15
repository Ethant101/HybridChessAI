
import chess
from dataclasses import dataclass
from engine.evaluation import evaluate


@dataclass
class AlphaBetaResult:
    best_move: chess.Move | None
    score: int
    nodes_visited: int
    leaf_evaluations: int
    cutoffs: int


def alpha_beta_search(board: chess.Board, depth: int) -> AlphaBetaResult:
    """
    Minimax with alpha-beta pruning.

    Alpha = best score White can guarantee.
    Beta = best score Black can guarantee.
    """

    if depth < 1:
        raise ValueError("Search depth must be at least 1.")

    nodes_visited = 0
    leaf_evaluations = 0
    cutoffs = 0

    def search(remaining_depth, alpha, beta):
        nonlocal nodes_visited, leaf_evaluations, cutoffs

        nodes_visited += 1

        # Base case: reached the depth limit or game ended
        if remaining_depth == 0 or board.is_game_over(claim_draw=True):
            leaf_evaluations += 1
            return evaluate(board), None

        maximizing = board.turn == chess.WHITE
        best_move = None

        if maximizing:
            best_score = float("-inf")

            for move in list(board.legal_moves):
                board.push(move)

                try:
                    score, _ = search(
                        remaining_depth - 1, alpha, beta
                    )
                finally:
                    board.pop()

                if score > best_score:
                    best_score = score
                    best_move = move

                alpha = max(alpha, best_score)

                # Prune remaining branches
                if alpha >= beta:
                    cutoffs += 1
                    break

        else:
            best_score = float("inf")

            for move in list(board.legal_moves):
                board.push(move)

                try:
                    score, _ = search(
                        remaining_depth - 1, alpha, beta
                    )
                finally:
                    board.pop()

                if score < best_score:
                    best_score = score
                    best_move = move

                beta = min(beta, best_score)

                # Prune remaining branches
                if beta <= alpha:
                    cutoffs += 1
                    break

        return best_score, best_move

    score, move = search(depth, float("-inf"), float("inf"))

    return AlphaBetaResult(
        best_move=move,
        score=int(score),
        nodes_visited=nodes_visited,
        leaf_evaluations=leaf_evaluations,
        cutoffs=cutoffs
    )
