import chess
from engine.evaluation import evaluate
from engine.minimax import minimax_search

def main():
    # create a new chessboard
    fen = "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"
    board = chess.Board(fen)

    assert board.is_valid(), "Invalid chess position!"

    print("<<<< Starting Postion >>>>")
    print("<<<< Chess AI: minimax test >>>>")
    print(board)

    print(f"\nInitial Evaluation: {evaluate(board)}")

    original_position = board.fen()
    for depth in range(1,4):
        result = minimax_search(board, depth)

        move = (
            board.san(result.best_move)
            if result.best_move is not None
            else "None"
        )

        print(f"\n=== Depth {depth} ===")
        print(f"Best move: {move}")
        print(f"Score: {result.score}")
        print(f"Nodes visited: {result.nodes_visited}")
        print(f"Leaf evaluations: {result.leaf_evaluations}")

        assert result.best_move == chess.Move.from_uci("e4d5")
        assert board.fen() == original_position
        
    print("\nAll minimax tests passed!")
    

if __name__ == "__main__":
    main()