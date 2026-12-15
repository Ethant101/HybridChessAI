"""A deliberately simple, deterministic positional evaluator.

Positive centipawns favor White; negative centipawns favor Black.
The benchmark's original material evaluator is left unchanged.
"""
import chess
from engine.evaluation import evaluate


def evaluate_position(board: chess.Board) -> int:
    """Material plus lightweight development/centralization bonuses."""
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        return evaluate(board)

    score = evaluate(board)
    for square, piece in board.piece_map().items():
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)
        center = 7 - (abs(file_index - 3.5) + abs(rank_index - 3.5))

        if piece.piece_type == chess.PAWN:
            advance = rank_index - 1 if piece.color == chess.WHITE else 6 - rank_index
            bonus = 2 * center + 5 * max(0, advance)
        elif piece.piece_type == chess.KNIGHT:
            bonus = 7 * center
        elif piece.piece_type == chess.BISHOP:
            bonus = 4 * center
        elif piece.piece_type == chess.ROOK:
            bonus = center
        elif piece.piece_type == chess.QUEEN:
            bonus = 2 * center
        else:
            bonus = 0

        score += round(bonus) * (1 if piece.color == chess.WHITE else -1)

    return score
