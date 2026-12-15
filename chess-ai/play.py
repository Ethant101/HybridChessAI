"""Human (White) vs our chess AI (Black), with live positional scoring.

Run from the chess-ai root with: python play.py
Tkinter is part of most standard Windows Python installations.
"""
from __future__ import annotations

from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import chess

from engine.alpha_beta import alpha_beta_search
from engine.evaluation import evaluate
from engine.minimax import minimax_search
from engine.positional import evaluate_position

SQUARE = 70
BOARD_SIZE = SQUARE * 8
LIGHT, DARK = "#f0d9b5", "#b58863"
SELECTED, LAST_MOVE = "#e9d56a", "#c4d487"
PIECES = {
    "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
    "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟",
}


class ChessApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Chess AI | Minimax vs Alpha-Beta")
        root.configure(bg="#edf0f2")
        root.resizable(False, False)

        self.board = chess.Board()
        self.selected: int | None = None
        self.busy = False
        self.generation = 0
        self.move_log: list[str] = []
        self.results: Queue = Queue()

        self.algorithm = tk.StringVar(value="Alpha-Beta")
        self.eval_mode = tk.StringVar(value="Positional")
        self.depth = tk.IntVar(value=2)
        self.status = tk.StringVar(value="Your turn — White")
        self.eval_label = tk.StringVar(value="0.00 (equal)")
        self.material_label = tk.StringVar(value="Material: +0.00")
        self.stats_label = tk.StringVar(value="AI search statistics will appear here.")

        content = ttk.Frame(root, padding=14)
        content.grid(row=0, column=0)
        self.canvas = tk.Canvas(content, width=BOARD_SIZE, height=BOARD_SIZE,
                                highlightthickness=0)
        self.canvas.grid(row=0, column=0, rowspan=2, sticky="n")
        self.canvas.bind("<Button-1>", self.click_square)

        eval_panel = ttk.Frame(content, padding=(12, 0, 12, 0))
        eval_panel.grid(row=0, column=1, sticky="n")
        ttk.Label(eval_panel, text="Evaluation", font=("Segoe UI", 11, "bold")).pack()
        self.eval_bar = tk.Canvas(eval_panel, width=40, height=BOARD_SIZE-44,
                                  highlightthickness=1, highlightbackground="#888")
        self.eval_bar.pack(pady=(8, 6))
        ttk.Label(eval_panel, textvariable=self.eval_label, font=("Segoe UI", 10),
                  wraplength=112, justify="center").pack()
        ttk.Label(eval_panel, textvariable=self.material_label, font=("Segoe UI", 9),
                  wraplength=112, justify="center").pack(pady=8)

        sidebar = ttk.Frame(content, padding=(4, 0, 0, 0), width=280)
        sidebar.grid(row=0, column=2, sticky="new")
        ttk.Label(sidebar, text="Play against your AI", font=("Segoe UI", 16, "bold")).pack(anchor="w")
        ttk.Label(sidebar, text="You play White · AI plays Black").pack(anchor="w", pady=(2, 14))
        ttk.Label(sidebar, text="Search algorithm").pack(anchor="w")
        ttk.Combobox(sidebar, textvariable=self.algorithm,
                     values=("Alpha-Beta", "Minimax"), state="readonly", width=25).pack(fill="x", pady=(4, 10))
        ttk.Label(sidebar, text="Search depth (plies)").pack(anchor="w")
        ttk.Combobox(sidebar, textvariable=self.depth, values=(1, 2, 3),
                     state="readonly", width=25).pack(fill="x", pady=(4, 10))
        ttk.Label(sidebar, text="AI evaluation").pack(anchor="w")
        mode = ttk.Combobox(sidebar, textvariable=self.eval_mode,
                            values=("Positional", "Material"), state="readonly", width=25)
        mode.pack(fill="x", pady=(4, 10))
        mode.bind("<<ComboboxSelected>>", lambda _e: self.redraw())

        buttons = ttk.Frame(sidebar)
        buttons.pack(fill="x", pady=(4, 12))
        ttk.Button(buttons, text="New Game", command=self.new_game).pack(side="left", padx=(0, 6))
        ttk.Button(buttons, text="Undo Turn", command=self.undo_turn).pack(side="left")

        ttk.Label(sidebar, textvariable=self.status, font=("Segoe UI", 10, "bold"),
                  wraplength=265).pack(anchor="w", pady=(2, 10))
        ttk.Label(sidebar, text="Move history", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.moves_text = tk.Text(sidebar, height=11, width=30, wrap="word",
                                  font=("Consolas", 10), state="disabled")
        self.moves_text.pack(fill="x", pady=(4, 10))
        ttk.Label(sidebar, text="Last AI search", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        ttk.Label(sidebar, textvariable=self.stats_label, wraplength=265,
                  justify="left").pack(anchor="w", pady=4)

        footer = ttk.Label(content,
            text="Select a White piece, then a highlighted square. "+
                 "Scores are in pawns; positive favors White.",
            wraplength=BOARD_SIZE+140)
        footer.grid(row=1, column=1, columnspan=2, sticky="sw", pady=(10, 0))

        self.redraw()
        self.root.after(100, self.poll_results)

    def current_evaluator(self):
        return evaluate_position if self.eval_mode.get() == "Positional" else evaluate

    def redraw(self):
        self.canvas.delete("all")
        last = self.board.peek() if self.board.move_stack else None
        destinations = set()
        if self.selected is not None:
            destinations = {m.to_square for m in self.board.legal_moves
                            if m.from_square == self.selected}

        for row in range(8):
            for file_index in range(8):
                rank_index = 7 - row
                square = chess.square(file_index, rank_index)
                x, y = file_index * SQUARE, row * SQUARE
                color = DARK if (file_index + rank_index) % 2 == 0 else LIGHT
                if last is not None and square in (last.from_square, last.to_square):
                    color = LAST_MOVE
                if square == self.selected:
                    color = SELECTED
                self.canvas.create_rectangle(x, y, x+SQUARE, y+SQUARE,
                                             fill=color, outline=color)
                if square in destinations:
                    self.canvas.create_oval(x+28, y+28, x+42, y+42,
                                            fill="#347d55", outline="")
                piece = self.board.piece_at(square)
                if piece is not None:
                    symbol = PIECES[piece.symbol()]
                    # Shadow/outline helps the White glyphs on light squares.
                    self.canvas.create_text(x+36, y+37, text=symbol,
                        font=("Segoe UI Symbol", 49), fill="#292929")
                    self.canvas.create_text(x+35, y+35, text=symbol,
                        font=("Segoe UI Symbol", 49),
                        fill="#fffdfa" if piece.color == chess.WHITE else "#202329")
                if file_index == 0:
                    self.canvas.create_text(x+9, y+10, text=str(8-row),
                                            font=("Segoe UI", 9), fill="#525252")
                if row == 7:
                    self.canvas.create_text(x+SQUARE-9, y+SQUARE-10,
                                            text=chess.FILE_NAMES[file_index],
                                            font=("Segoe UI", 9), fill="#525252")

        self.redraw_evaluation()
        self.redraw_moves()

    def redraw_evaluation(self):
        score = self.current_evaluator()(self.board)
        material = evaluate(self.board)
        self.material_label.set(f"Material: {material / 100:+.2f}")
        if abs(score) >= 100000:
            self.eval_label.set("White wins" if score > 0 else "Black wins")
        else:
            self.eval_label.set(f"{score / 100:+.2f}  (White + / Black −)")
        # Evaluation display saturates at +/-10 pawns.
        capped = max(-1000, min(1000, score))
        black_height = int((1000 - capped) / 2000 * (BOARD_SIZE - 44))
        height = BOARD_SIZE - 44
        self.eval_bar.delete("all")
        self.eval_bar.create_rectangle(0, 0, 40, height, fill="#fafafa", outline="")
        self.eval_bar.create_rectangle(0, 0, 40, black_height, fill="#282b31", outline="")
        self.eval_bar.create_line(0, height // 2, 40, height // 2, fill="#888")

    def redraw_moves(self):
        paired = []
        for i in range(0, len(self.move_log), 2):
            white = self.move_log[i]
            black = self.move_log[i+1] if i+1 < len(self.move_log) else ""
            paired.append(f"{i//2+1}. {white}  {black}")
        self.moves_text.configure(state="normal")
        self.moves_text.delete("1.0", "end")
        self.moves_text.insert("1.0", "\n".join(paired))
        self.moves_text.configure(state="disabled")
        self.moves_text.see("end")

    def update_status(self):
        outcome = self.board.outcome(claim_draw=True)
        if outcome is not None:
            if outcome.winner is None:
                self.status.set(f"Game over — draw ({outcome.termination.name}).")
            else:
                self.status.set("Game over — White wins!" if outcome.winner else "Game over — AI wins!")
        elif self.busy:
            self.status.set("AI thinking…")
        elif self.board.turn == chess.WHITE:
            self.status.set("Your turn — White" + (" (check!)" if self.board.is_check() else ""))
        else:
            self.status.set("AI ready to move")

    def click_square(self, event):
        if self.busy or self.board.turn != chess.WHITE or self.board.is_game_over(claim_draw=True):
            return
        file_index, row = event.x // SQUARE, event.y // SQUARE
        if not (0 <= file_index < 8 and 0 <= row < 8):
            return
        square = chess.square(file_index, 7-row)
        piece = self.board.piece_at(square)
        if piece is not None and piece.color == chess.WHITE:
            self.selected = None if self.selected == square else square
            self.redraw()
            return
        if self.selected is None:
            return

        moves = [m for m in self.board.legal_moves
                 if m.from_square == self.selected and m.to_square == square]
        if not moves:
            self.selected = None
            self.redraw()
            return
        if len(moves) == 1:
            move = moves[0]
        else:
            value = simpledialog.askstring("Pawn promotion",
                "Promote to queen (q), rook (r), bishop (b), or knight (n):",
                initialvalue="q", parent=self.root)
            if value is None:
                return
            letter = value.strip().lower()[:1]
            choice = {"q": chess.QUEEN, "r": chess.ROOK,
                      "b": chess.BISHOP, "n": chess.KNIGHT}.get(letter)
            move = next((m for m in moves if m.promotion == choice), None)
            if move is None:
                messagebox.showwarning("Invalid promotion", "Choose q, r, b, or n.")
                return

        self.make_move(move)
        self.selected = None
        self.redraw()
        if not self.board.is_game_over(claim_draw=True):
            self.start_ai()
        else:
            self.update_status()

    def make_move(self, move: chess.Move):
        san = self.board.san(move)
        self.board.push(move)
        self.move_log.append(san)

    def start_ai(self):
        self.busy = True
        self.update_status()
        generation = self.generation
        board_copy = self.board.copy(stack=True)
        depth = int(self.depth.get())
        search = alpha_beta_search if self.algorithm.get() == "Alpha-Beta" else minimax_search
        evaluator = self.current_evaluator()
        algorithm_name = self.algorithm.get()
        evaluation_name = self.eval_mode.get()

        def work():
            try:
                result = search(board_copy, depth, eval_fn=evaluator)
                self.results.put((generation, result, None, algorithm_name,
                                  evaluation_name, depth))
            except Exception as exc:
                self.results.put((generation, None, exc, algorithm_name,
                                  evaluation_name, depth))

        Thread(target=work, daemon=True).start()

    def poll_results(self):
        try:
            while True:
                generation, result, error, algorithm_name, evaluation_name, depth = self.results.get_nowait()
                if generation != self.generation:
                    continue  # A new game or undo made this search obsolete.
                self.busy = False
                if error is not None:
                    self.status.set("AI search failed")
                    messagebox.showerror("AI error", str(error))
                    continue
                if result.best_move is not None and result.best_move in self.board.legal_moves:
                    self.make_move(result.best_move)
                cutoffs = getattr(result, "cutoffs", 0)
                self.stats_label.set(
                    f"{algorithm_name} · depth {depth} · {evaluation_name}\n"
                    f"Nodes: {result.nodes_visited:,} | Leaves: {result.leaf_evaluations:,}\n"
                    f"Cutoffs: {cutoffs:,} | Search score: {result.score/100:+.2f}"
                )
                self.selected = None
                self.redraw()
                self.update_status()
        except Empty:
            pass
        self.root.after(100, self.poll_results)

    def new_game(self):
        self.generation += 1
        self.busy = False
        self.board.reset()
        self.selected = None
        self.move_log.clear()
        self.stats_label.set("AI search statistics will appear here.")
        self.update_status()
        self.redraw()

    def undo_turn(self):
        if not self.board.move_stack:
            return
        self.generation += 1
        self.busy = False
        self.selected = None
        # After an AI move, undo both the AI reply and the human move.
        # If still thinking, undo the human move only.
        count = 2 if self.board.turn == chess.WHITE else 1
        for _ in range(min(count, len(self.board.move_stack))):
            self.board.pop()
            if self.move_log:
                self.move_log.pop()
        self.stats_label.set("Position restored. Previous search results cleared.")
        self.update_status()
        self.redraw()


def main():
    root = tk.Tk()
    ChessApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
