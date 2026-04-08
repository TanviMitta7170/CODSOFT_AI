"""
utils.py
--------
Shared utility functions for the Tic-Tac-Toe AI project.

Covers:
  - Board creation and printing (terminal)
  - Input validation helpers
  - Score display
  - Board-state serialization (for debug/logging)
"""

from minimax import check_winner, get_winning_line, EMPTY


# ─── Board Helpers ─────────────────────────────────────────────────────────────

def create_board() -> list[str]:
    """Return a fresh, empty 3×3 board as a flat list of 9 strings."""
    return [EMPTY] * 9


def print_board(board: list[str], show_indices: bool = False) -> None:
    """
    Pretty-print the board to the terminal.

    Example output (show_indices=False):
        X | O |
       ---+---+---
          | X | O
       ---+---+---
          |   | X

    With show_indices=True, empty cells show their 0-8 index instead of a space.
    """
    rows = []
    for row_start in range(0, 9, 3):
        row_cells = []
        for idx in range(row_start, row_start + 3):
            cell = board[idx]
            if cell == EMPTY and show_indices:
                cell = str(idx)
            row_cells.append(f" {cell} ")
        rows.append("|".join(row_cells))

    separator = "---+---+---"
    print(f"\n{rows[0]}\n{separator}\n{rows[1]}\n{separator}\n{rows[2]}\n")


def board_to_string(board: list[str]) -> str:
    """Compact single-line representation of the board (for logging)."""
    return "".join(cell if cell != EMPTY else '.' for cell in board)


# ─── Input Validation ──────────────────────────────────────────────────────────

def get_valid_move(board: list[str]) -> int:
    """
    Prompt the human player for a valid move (0-8).
    Re-prompts on invalid input or occupied cells.
    Returns the validated move index.
    """
    while True:
        try:
            raw = input("Your move (0-8): ").strip()
            move = int(raw)
            if move < 0 or move > 8:
                print("  ⚠  Please enter a number between 0 and 8.")
                continue
            if board[move] != EMPTY:
                print("  ⚠  That cell is already occupied. Try again.")
                continue
            return move
        except ValueError:
            print("  ⚠  Invalid input. Enter a single digit (0-8).")


def get_difficulty_choice() -> str:
    """Prompt the user to choose a difficulty level. Returns 'easy', 'medium', or 'hard'."""
    options = {'1': 'easy', '2': 'medium', '3': 'hard'}
    print("\nSelect difficulty:")
    print("  [1] Easy   — AI plays randomly")
    print("  [2] Medium — AI uses limited Minimax (beatable)")
    print("  [3] Hard   — Full Minimax + Alpha-Beta (unbeatable)")
    while True:
        choice = input("Enter 1 / 2 / 3: ").strip()
        if choice in options:
            return options[choice]
        print("  ⚠  Please enter 1, 2, or 3.")


def get_first_player_choice() -> str:
    """Ask who goes first. Returns 'human' or 'ai'."""
    print("\nWho goes first?")
    print("  [1] You (Human – plays X)")
    print("  [2] AI   (plays O)")
    while True:
        choice = input("Enter 1 or 2: ").strip()
        if choice == '1':
            return 'human'
        if choice == '2':
            return 'ai'
        print("  ⚠  Please enter 1 or 2.")


# ─── Display Helpers ───────────────────────────────────────────────────────────

def print_header() -> None:
    """Print a styled ASCII header for the terminal game."""
    print("\n" + "═" * 36)
    print("   🎮  TIC-TAC-TOE  AI  CHALLENGE  🤖")
    print("═" * 36)
    print("  You are X.  AI is O.")
    print("  Cell layout:")
    print_board([str(i) for i in range(9)])


def print_result(winner: str) -> None:
    """Print a styled result message after the game ends."""
    print("\n" + "─" * 36)
    if winner == 'X':
        print("  🎉  Congratulations! You WIN!")
    elif winner == 'O':
        print("  🤖  The AI wins! Better luck next time.")
    else:
        print("  🤝  It's a DRAW! Well played.")
    print("─" * 36 + "\n")


def ask_play_again() -> bool:
    """Ask if the user wants to play again. Returns True/False."""
    while True:
        ans = input("Play again? (y/n): ").strip().lower()
        if ans in ('y', 'yes'):
            return True
        if ans in ('n', 'no'):
            return False
        print("  ⚠  Please enter y or n.")
