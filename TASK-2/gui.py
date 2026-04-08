"""
gui.py
------
Tkinter-based graphical interface for the Tic-Tac-Toe AI.

Features:
  - Interactive 3×3 clickable grid
  - Animated winning-line highlight
  - Difficulty selector (Easy / Medium / Hard)
  - First-player selector (Human / AI)
  - Score tracker across sessions
  - Restart / New Game button
  - Status bar with live game messages
"""

import tkinter as tk
from tkinter import font as tkfont
import threading
import time

from minimax import (
    check_winner, get_winning_line, get_ai_move,
    AI_PLAYER, HUMAN_PLAYER, EMPTY,
)
from utils import create_board



COLORS = {
    'bg':           '#1a1a2e',   # deep navy background
    'panel':        '#16213e',   # slightly lighter panel
    'cell_idle':    '#0f3460',   # cell resting state
    'cell_hover':   '#1a4a7a',   # cell hover highlight
    'cell_win':     '#e94560',   # winning cell accent
    'x_color':      '#e2b96f',   # warm gold for X
    'o_color':      '#64c8e8',   # icy blue for O
    'text_main':    '#eaeaea',
    'text_dim':     '#7a8ba0',
    'btn_active':   '#e94560',
    'btn_idle':     '#0f3460',
    'score_human':  '#e2b96f',
    'score_ai':     '#64c8e8',
    'score_draw':   '#7a8ba0',
}


class TicTacToeGUI:
    """Main application window for the Tic-Tac-Toe AI game."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Tic-Tac-Toe AI")
        self.root.configure(bg=COLORS['bg'])
        self.root.resizable(False, False)

        # ── Game state ──
        self.board: list[str] = create_board()
        self.game_active: bool = False
        self.human_turn: bool = True          # True → human moves next
        self.difficulty: str  = 'hard'
        self.first_player: str = 'human'      # 'human' or 'ai'

        self.scores = {'human': 0, 'ai': 0, 'draw': 0}

        self.font_title  = tkfont.Font(family='Helvetica', size=18, weight='bold')
        self.font_cell   = tkfont.Font(family='Helvetica', size=40, weight='bold')
        self.font_status = tkfont.Font(family='Helvetica', size=12)
        self.font_score  = tkfont.Font(family='Helvetica', size=11, weight='bold')
        self.font_btn    = tkfont.Font(family='Helvetica', size=11, weight='bold')
        self.font_label  = tkfont.Font(family='Helvetica', size=10)

        self._build_ui()
        self._new_game()


    def _build_ui(self):
        """Assemble all UI widgets."""
        # Title
        tk.Label(
            self.root, text="TIC-TAC-TOE AI",
            font=self.font_title, bg=COLORS['bg'], fg=COLORS['text_main'],
            pady=14,
        ).grid(row=0, column=0, columnspan=2)

        # ── Left panel: game board + status ──
        board_frame = tk.Frame(self.root, bg=COLORS['bg'], padx=20)
        board_frame.grid(row=1, column=0)

        self.buttons: list[tk.Button] = []
        grid_frame = tk.Frame(board_frame, bg='#0a1628', bd=3, relief='solid')
        grid_frame.pack()

        for i in range(9):
            btn = tk.Button(
                grid_frame, text='',
                font=self.font_cell,
                width=3, height=1,
                bg=COLORS['cell_idle'],
                fg=COLORS['text_main'],
                activebackground=COLORS['cell_hover'],
                relief='flat', bd=0,
                cursor='hand2',
                command=lambda idx=i: self._on_cell_click(idx),
            )
            btn.grid(row=i // 3, column=i % 3, padx=3, pady=3)
            btn.bind('<Enter>', lambda e, b=btn: self._on_hover(b, True))
            btn.bind('<Leave>', lambda e, b=btn: self._on_hover(b, False))
            self.buttons.append(btn)

        self.status_var = tk.StringVar(value="")
        tk.Label(
            board_frame, textvariable=self.status_var,
            font=self.font_status, bg=COLORS['bg'], fg=COLORS['text_main'],
            pady=10, wraplength=280,
        ).pack()

        ctrl_frame = tk.Frame(self.root, bg=COLORS['panel'], padx=24, pady=18)
        ctrl_frame.grid(row=1, column=1, sticky='ns', padx=(0, 20))

        tk.Label(
            ctrl_frame, text="DIFFICULTY",
            font=self.font_label, bg=COLORS['panel'], fg=COLORS['text_dim'],
        ).pack(anchor='w')

        self.diff_var = tk.StringVar(value='hard')
        for label, val in [('Easy', 'easy'), ('Medium', 'medium'), ('Hard', 'hard')]:
            rb = tk.Radiobutton(
                ctrl_frame, text=label, variable=self.diff_var, value=val,
                font=self.font_label,
                bg=COLORS['panel'], fg=COLORS['text_main'],
                selectcolor=COLORS['bg'],
                activebackground=COLORS['panel'],
                activeforeground=COLORS['text_main'],
                command=self._on_setting_change,
            )
            rb.pack(anchor='w')

        tk.Frame(ctrl_frame, bg=COLORS['text_dim'], height=1).pack(fill='x', pady=10)

        tk.Label(
            ctrl_frame, text="FIRST PLAYER",
            font=self.font_label, bg=COLORS['panel'], fg=COLORS['text_dim'],
        ).pack(anchor='w')

        self.first_var = tk.StringVar(value='human')
        for label, val in [('You (X)', 'human'), ('AI (O)', 'ai')]:
            rb = tk.Radiobutton(
                ctrl_frame, text=label, variable=self.first_var, value=val,
                font=self.font_label,
                bg=COLORS['panel'], fg=COLORS['text_main'],
                selectcolor=COLORS['bg'],
                activebackground=COLORS['panel'],
                activeforeground=COLORS['text_main'],
                command=self._on_setting_change,
            )
            rb.pack(anchor='w')

        tk.Frame(ctrl_frame, bg=COLORS['text_dim'], height=1).pack(fill='x', pady=10)

        self.new_btn = tk.Button(
            ctrl_frame, text="▶  NEW GAME",
            font=self.font_btn,
            bg=COLORS['btn_active'], fg='white',
            activebackground='#c73550',
            relief='flat', bd=0, padx=14, pady=8,
            cursor='hand2',
            command=self._new_game,
        )
        self.new_btn.pack(fill='x', pady=(0, 12))

        tk.Frame(ctrl_frame, bg=COLORS['text_dim'], height=1).pack(fill='x', pady=(0, 10))

        tk.Label(
            ctrl_frame, text="SCOREBOARD",
            font=self.font_label, bg=COLORS['panel'], fg=COLORS['text_dim'],
        ).pack(anchor='w')

        score_grid = tk.Frame(ctrl_frame, bg=COLORS['panel'])
        score_grid.pack(fill='x', pady=6)

        self.score_labels: dict[str, tk.Label] = {}
        score_data = [
            ('YOU', 'human', COLORS['score_human']),
            ('AI',  'ai',    COLORS['score_ai']),
            ('DRAW','draw',  COLORS['score_draw']),
        ]
        for i, (text, key, color) in enumerate(score_data):
            tk.Label(score_grid, text=text, font=self.font_label,
                     bg=COLORS['panel'], fg=color).grid(row=0, column=i, padx=8)
            lbl = tk.Label(score_grid, text='0', font=self.font_score,
                           bg=COLORS['panel'], fg=color)
            lbl.grid(row=1, column=i, padx=8)
            self.score_labels[key] = lbl

        tk.Frame(ctrl_frame, bg=COLORS['text_dim'], height=1).pack(fill='x', pady=10)
        legend = tk.Label(
            ctrl_frame,
            text="X = You   O = AI\nCell indices 0-8\n(top-left → bottom-right)",
            font=self.font_label, bg=COLORS['panel'], fg=COLORS['text_dim'],
            justify='left',
        )
        legend.pack(anchor='w')


    def _new_game(self):
        """Reset the board and start a fresh game."""
        self.board = create_board()
        self.game_active = True
        self.difficulty  = self.diff_var.get()
        self.first_player = self.first_var.get()
        self.human_turn  = (self.first_player == 'human')

        for btn in self.buttons:
            btn.config(
                text='', bg=COLORS['cell_idle'],
                fg=COLORS['text_main'], state='normal',
            )

        if self.human_turn:
            self.status_var.set("Your turn! (X)")
        else:
            self.status_var.set("AI is thinking…")
            self.root.after(400, self._ai_move)

    def _on_setting_change(self):
        """Called when difficulty or first-player radio buttons change."""
        pass

    def _on_cell_click(self, idx: int):
        """Handle a human player's cell click."""
        if not self.game_active:
            return
        if not self.human_turn:
            return
        if self.board[idx] != EMPTY:
            return

        self._place_move(idx, HUMAN_PLAYER)

        if self._check_end():
            return

        self.human_turn = False
        self.status_var.set("AI is thinking…")
        self.root.after(350, self._ai_move)

    def _ai_move(self):
        """Compute and apply the AI's move (runs on main thread via after())."""
        if not self.game_active:
            return

        move = get_ai_move(self.board, self.difficulty)
        self._place_move(move, AI_PLAYER)

        if self._check_end():
            return

        self.human_turn = True
        self.status_var.set("Your turn! (X)")

    def _place_move(self, idx: int, player: str):
        """Update board state and button text/color for a move."""
        self.board[idx] = player
        color = COLORS['x_color'] if player == HUMAN_PLAYER else COLORS['o_color']
        self.buttons[idx].config(text=player, fg=color, state='disabled')

    def _check_end(self) -> bool:
        """
        Check if the game is over after the latest move.
        Handles highlighting and score update.
        Returns True if the game ended, False otherwise.
        """
        winner = check_winner(self.board)
        if winner is None:
            return False

        self.game_active = False

        if winner == 'draw':
            self.status_var.set("It's a draw! 🤝")
            self.scores['draw'] += 1
            self._flash_all_cells()
        elif winner == HUMAN_PLAYER:
            self.status_var.set("You win! 🎉 Congratulations!")
            self.scores['human'] += 1
            self._highlight_winner()
        else:
            self.status_var.set("AI wins! 🤖 Better luck next time.")
            self.scores['ai'] += 1
            self._highlight_winner()

        self._update_scoreboard()
        # Disable all remaining cells
        for btn in self.buttons:
            btn.config(state='disabled')

        return True


    def _on_hover(self, btn: tk.Button, entering: bool):
        """Highlight a cell on hover (only if empty and game active)."""
        if not self.game_active or not self.human_turn:
            return
        idx = self.buttons.index(btn)
        if self.board[idx] != EMPTY:
            return
        btn.config(bg=COLORS['cell_hover'] if entering else COLORS['cell_idle'])

    def _highlight_winner(self):
        """Flash and recolor the three winning cells."""
        line = get_winning_line(self.board)
        if not line:
            return
        for idx in line:
            self.buttons[idx].config(bg=COLORS['cell_win'], fg='white')
        # Animate a brief pulse
        self._pulse_cells(list(line), flashes=4)

    def _pulse_cells(self, indices: list[int], flashes: int):
        """Toggle background color to create a pulse effect on winning cells."""
        if flashes <= 0:
            for idx in indices:
                self.buttons[idx].config(bg=COLORS['cell_win'])
            return
        alt_color = '#c73550' if flashes % 2 == 0 else COLORS['cell_win']
        for idx in indices:
            self.buttons[idx].config(bg=alt_color)
        self.root.after(200, lambda: self._pulse_cells(indices, flashes - 1))

    def _flash_all_cells(self):
        """Subtle flash of all cells on a draw."""
        for btn in self.buttons:
            btn.config(bg='#1e3a5f')
        self.root.after(400, lambda: [
            btn.config(bg=COLORS['cell_idle']) for btn in self.buttons
        ])

    def _update_scoreboard(self):
        """Refresh the score labels in the sidebar."""
        for key, lbl in self.score_labels.items():
            lbl.config(text=str(self.scores[key]))



def launch_gui():
    """Create and run the Tkinter GUI application."""
    root = tk.Tk()
    app  = TicTacToeGUI(root)
    root.mainloop()


if __name__ == '__main__':
    launch_gui()
