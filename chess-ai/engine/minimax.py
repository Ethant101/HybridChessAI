import chess
from dataclasses import dataclass
from engine.evaluation import evaluate

@dataclass
class SearchResult:
    best_move: chess.Move | None
    score: int
    nodes_visited: int
    leaf_evaluations: int

def minimax_search(board: chess.Board, depth: int) -> SearchResult:
    """
    Search for the best move using the minimax algorithm.

    White maximizes score and black inversly minimizes score
    """

    if depth <1:
        raise ValueError("Search depth must be at least 1.")

    nodes_visited = 0
    leaf_evaluations = 0

    def minimax(remaining_depth: int):
        nonlocal nodes_visited, leaf_evaluations

        # Count every position reached, including this node
        nodes_visited += 1

        # Base case: maximum depth or finished game.
        if remaining_depth == 0 or board.is_game_over(claim_draw=True):
            leaf_evaluations += 1
            return evaluate(board), None

        maximizing = board.turn == chess.WHITE

        if maximizing:
            best_score = float("-inf")
        else:
            best_score = float("inf")

        best_move = None

        # recursively explore every legal move.
        for move in list(board.legal_moves):
            board.push(move)

            try:
                score, _ = minimax(remaining_depth - 1)
            finally:
                board.pop()

            # White wants the highest score.
            if maximizing and score > best_score:
                best_score = score
                best_move = move

            # Black wants the lowest score
            elif not maximizing and score < best_score:
                best_score = score
                best_move = move

        return int(best_score), best_move
    
    score, move = minimax(depth)

    return SearchResult(
        best_move=move,
        score=score,
        nodes_visited=nodes_visited,
        leaf_evaluations=leaf_evaluations
    )