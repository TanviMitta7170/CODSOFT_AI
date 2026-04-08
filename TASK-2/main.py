import sys
import argparse

from minimax import (
    check_winner, get_ai_move, evaluate_all_moves,
    AI_PLAYER, HUMAN_PLAYER, EMPTY,
)
from utils import (
    create_board, print_board, print_header, print_result,
    get_valid_move, get_difficulty_choice, get_first_player_choice,
    ask_play_again,
)



def play_terminal_game(difficulty: str, human_first: bool) -> None:
    """
    Run a single game in the terminal.

    Parameters
    ----------
    difficulty  : 'easy' | 'medium' | 'hard'
    human_first : True → human (X) moves first
    """
    board = create_board()
    human_turn = human_first

    while True:
        print_board(board)

        winner = check_winner(board)
        if winner is not None:
            print_result(winner)
            return

        if human_turn:
            print("Available cells:")
            print_board(board, show_indices=True)
            move = get_valid_move(board)
            board[move] = HUMAN_PLAYER
        else:
            print(f"🤖  AI ({difficulty.upper()}) is thinking…")
            move = get_ai_move(board, difficulty)
            print(f"    AI chose cell {move}")
            board[move] = AI_PLAYER

        human_turn = not human_turn


def run_cli() -> None:
    """Full CLI game session with restart support."""
    print_header()

    while True:
        difficulty  = get_difficulty_choice()
        first       = get_first_player_choice()
        human_first = (first == 'human')

        play_terminal_game(difficulty, human_first)

        if not ask_play_again():
            print("\n👋  Thanks for playing! See you next time.\n")
            break



def run_demo() -> None:
    """
    Let the AI play against itself (Hard vs Hard).
    Useful for verifying that the Minimax algorithm always produces a draw
    when both sides play optimally — a mathematical certainty for Tic-Tac-Toe.
    """
    print("\n" + "═" * 36)
    print("   🤖 vs 🤖  AI SELF-PLAY DEMO (Hard)")
    print("═" * 36)
    print("Two perfect Minimax agents will always draw.\n")

    board = create_board()
    # In self-play: we alternate by temporarily swapping who is AI_PLAYER.
    # Simplest approach: call minimax directly for both sides.
    from minimax import minimax as _minimax
    import math as _math

    move_num = 0

    while True:
        winner = check_winner(board)
        if winner is not None:
            print_board(board)
            if winner == 'draw':
                print("  ✅  DRAW — as expected from optimal play.")
            else:
                print(f"  ⚠  {winner} wins?! That shouldn't happen — check the algorithm.")
            break

        is_o_turn = (move_num % 2 == 0)   # O (AI_PLAYER) moves on even turns
        current   = AI_PLAYER if is_o_turn else HUMAN_PLAYER

        scores = evaluate_all_moves(board) if is_o_turn else {}

        if is_o_turn:
            # Maximizer's turn (O)
            _, move = _minimax(board, 0, True, use_pruning=True)
        else:
            # Minimizer's turn (X) — pick the move that *minimizes* the score
            _, move = _minimax(board, 0, False, use_pruning=True)

        if move is None:
            from minimax import get_available_moves as _gam
            move = _gam(board)[0]

        score_str = f"   (move scores: {scores})" if scores else ""
        print(f"  {current} plays cell {move}{score_str}")
        board[move] = current
        print_board(board)
        move_num += 1



def run_gui() -> None:
    """Launch the Tkinter GUI. Falls back gracefully if Tkinter is unavailable."""
    try:
        from gui import launch_gui
        launch_gui()
    except ImportError as exc:
        print(f"⚠  Could not load Tkinter GUI: {exc}")
        print("   Falling back to CLI mode. Run:  python main.py --cli")
        run_cli()



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tic-Tac-Toe AI — Minimax + Alpha-Beta Pruning",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        '--cli',  action='store_true',
        help='Play in the terminal (no GUI required)',
    )
    group.add_argument(
        '--demo', action='store_true',
        help='Watch AI vs AI self-play demo in the terminal',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.cli:
        run_cli()
    elif args.demo:
        run_demo()
    else:
        run_gui()


if __name__ == '__main__':
    main()
