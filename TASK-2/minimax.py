"""
minimax.py
----------
Core AI engine for the Tic-Tac-Toe agent.

Implements:
  - Minimax algorithm (full depth for Hard mode)
  - Alpha-Beta Pruning (Hard mode optimization)
  - Depth-limited Minimax (Medium mode)
  - Random move selection (Easy mode)

The AI always plays as 'O', the human as 'X'.
"""

import random
import math


# ─── Constants ────────────────────────────────────────────────────────────────

AI_PLAYER   = 'O'
HUMAN_PLAYER = 'X'
EMPTY        = ' '

# Score map: terminal state → heuristic value
SCORES = {
    AI_PLAYER:    +10,
    HUMAN_PLAYER: -10,
    'draw':         0,
}


# ─── Board Utilities (pure functions, no side effects) ─────────────────────────

def get_available_moves(board: list[str]) -> list[int]:
    """Return indices of all empty cells on the board."""
    return [i for i, cell in enumerate(board) if cell == EMPTY]


def check_winner(board: list[str]) -> str | None:
    """
    Check all winning lines.
    Returns: 'X', 'O', 'draw', or None (game still ongoing).
    """
    WIN_LINES = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
        (0, 3, 6), (1, 4, 7), (2, 5, 8),  # cols
        (0, 4, 8), (2, 4, 6),              # diagonals
    ]
    for a, b, c in WIN_LINES:
        if board[a] == board[b] == board[c] and board[a] != EMPTY:
            return board[a]  # 'X' or 'O'

    if not get_available_moves(board):
        return 'draw'

    return None  # Game still in progress


def get_winning_line(board: list[str]) -> tuple[int, int, int] | None:
    """Return the winning triple of indices, or None if no winner yet."""
    WIN_LINES = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6),
    ]
    for a, b, c in WIN_LINES:
        if board[a] == board[b] == board[c] and board[a] != EMPTY:
            return (a, b, c)
    return None


def is_terminal(board: list[str]) -> bool:
    """Return True if the game is over (win or draw)."""
    return check_winner(board) is not None


# ─── Minimax with Alpha-Beta Pruning ──────────────────────────────────────────

def minimax(
    board: list[str],
    depth: int,
    is_maximizing: bool,
    alpha: float = -math.inf,
    beta: float  =  math.inf,
    max_depth: int | None = None,
    use_pruning: bool = True,
) -> tuple[int, int | None]:
    """
    Minimax algorithm with optional Alpha-Beta Pruning.

    Parameters
    ----------
    board         : current board state (list of 9 strings)
    depth         : current recursion depth (starts at 0)
    is_maximizing : True → AI's turn (maximize score), False → Human's turn
    alpha         : best score the maximizer can guarantee so far
    beta          : best score the minimizer can guarantee so far
    max_depth     : if set, search is limited to this depth (Medium mode)
    use_pruning   : if True, alpha-beta cuts are applied (Hard mode)

    Returns
    -------
    (score, best_move_index)  — best_move_index is None for terminal nodes
    """
    winner = check_winner(board)

    # ── Terminal state: return score adjusted for depth (prefer faster wins) ──
    if winner is not None:
        if winner == 'draw':
            return 0, None
        base_score = SCORES[winner]
        # Reward/penalize based on depth so AI prefers quicker wins
        adjusted = base_score - depth if winner == AI_PLAYER else base_score + depth
        return adjusted, None

    # ── Depth limit reached (Medium mode heuristic) ──
    if max_depth is not None and depth >= max_depth:
        return 0, None

    moves = get_available_moves(board)
    best_move = None

    if is_maximizing:
        best_score = -math.inf
        for move in moves:
            board[move] = AI_PLAYER
            score, _ = minimax(board, depth + 1, False, alpha, beta, max_depth, use_pruning)
            board[move] = EMPTY

            if score > best_score:
                best_score = score
                best_move  = move

            if use_pruning:
                alpha = max(alpha, best_score)
                if beta <= alpha:
                    break  # ✂ Beta cut-off
        return best_score, best_move

    else:  # minimizing (human's turn)
        best_score = math.inf
        for move in moves:
            board[move] = HUMAN_PLAYER
            score, _ = minimax(board, depth + 1, True, alpha, beta, max_depth, use_pruning)
            board[move] = EMPTY

            if score < best_score:
                best_score = score
                best_move  = move

            if use_pruning:
                beta = min(beta, best_score)
                if beta <= alpha:
                    break  # ✂ Alpha cut-off
        return best_score, best_move


# ─── Difficulty-Aware Move Selector ───────────────────────────────────────────

def get_ai_move(board: list[str], difficulty: str = 'hard') -> int:
    """
    Choose the AI's next move according to difficulty level.

    Difficulty levels:
      'easy'   → Fully random move selection
      'medium' → Minimax with depth limit of 3 (makes occasional mistakes)
      'hard'   → Full Minimax + Alpha-Beta Pruning (unbeatable)

    Returns the board index (0-8) of the chosen move.
    """
    moves = get_available_moves(board)

    if not moves:
        raise ValueError("No available moves — board is full.")

    if difficulty == 'easy':
        # Pure random — no lookahead at all
        return random.choice(moves)

    elif difficulty == 'medium':
        # Depth-limited Minimax: looks ahead 3 plies, no pruning needed at this depth
        # Mix in ~30 % random chance to make it beatable
        if random.random() < 0.30:
            return random.choice(moves)
        _, move = minimax(board, 0, True, max_depth=3, use_pruning=False)
        return move if move is not None else random.choice(moves)

    else:  # 'hard' — default
        # Full Minimax with Alpha-Beta Pruning: provably optimal play
        _, move = minimax(board, 0, True, use_pruning=True)
        return move if move is not None else random.choice(moves)


# ─── Move Evaluation Reporter (for debugging / README demo) ───────────────────

def evaluate_all_moves(board: list[str]) -> dict[int, int]:
    """
    Evaluate every available move and return a dict of {move_index: score}.
    Useful for debugging and understanding the AI's reasoning.
    """
    scores = {}
    for move in get_available_moves(board):
        board[move] = AI_PLAYER
        score, _ = minimax(board, 0, False, use_pruning=True)
        board[move] = EMPTY
        scores[move] = score
    return scores
