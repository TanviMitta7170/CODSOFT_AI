# 🎮 Tic-Tac-Toe AI — Minimax + Alpha-Beta Pruning

> A fully **unbeatable** Tic-Tac-Toe AI agent built with the classic **Minimax algorithm** and optimized using **Alpha-Beta Pruning**. Includes both a polished **Tkinter GUI** and a rich **terminal (CLI)** interface.

---

## 📁 Project Structure

```
tic_tac_toe_ai/
├── main.py        ← Entry point: launches GUI (default) or CLI / demo
├── minimax.py     ← Core AI engine: Minimax + Alpha-Beta Pruning
├── gui.py         ← Tkinter GUI with animated win highlights
├── utils.py       ← Terminal helpers: printing, input validation, prompts
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Tkinter (ships with CPython — no separate install needed on most systems)

### Install & Run

```bash
# Clone the repo
git clone https://github.com/yourname/tic-tac-toe-ai.git
cd tic_tac_toe_ai

# Launch the GUI (default)
python main.py

# Play in the terminal
python main.py --cli

# Watch AI vs AI self-play demo
python main.py --demo
```

No external pip packages required for core gameplay.

---

## 🎯 Difficulty Levels

| Level   | Strategy                                           | Beatable? |
|---------|----------------------------------------------------|-----------|
| Easy    | Fully random move selection                        | Yes ✅     |
| Medium  | Minimax depth-limited to 3 + 30 % random blunders | Yes ✅     |
| Hard    | Full Minimax + Alpha-Beta Pruning                  | **Never** ❌ |

---

## 🧠 How Minimax Works

Minimax is a **recursive adversarial search algorithm** used in two-player zero-sum games. It explores all possible future game states and selects the move that **maximizes the AI's outcome** while assuming the opponent plays optimally.

### Core Idea

```
                     AI (maximize)
                    /      |      \
             [cell 0]  [cell 4]  [cell 8]
              Human      Human      Human
            (minimize) (minimize) (minimize)
             /   \       /  \       /   \
           ...   ...   ...  ...   ...   ...
```

- **Maximizer (AI / 'O')** — chooses the move with the **highest** score.
- **Minimizer (Human / 'X')** — chooses the move with the **lowest** score.
- Scores propagate up the tree: `+10` for AI win, `-10` for human win, `0` for draw.
- Depth adjustment: wins/losses that are reached sooner are scored more/less favourably, so the AI prefers **faster victories** and **longer fights** when losing is inevitable.

### Pseudocode

```python
def minimax(board, is_maximizing):
    if game_over(board):
        return score(board)

    if is_maximizing:
        best = -∞
        for move in available_moves(board):
            board[move] = AI
            best = max(best, minimax(board, False))
            board[move] = EMPTY
        return best
    else:
        best = +∞
        for move in available_moves(board):
            board[move] = HUMAN
            best = min(best, minimax(board, True))
            board[move] = EMPTY
        return best
```

---

## ✂️ How Alpha-Beta Pruning Improves Performance

Alpha-Beta Pruning is an enhancement that **prunes branches** of the search tree that cannot possibly affect the final decision, dramatically reducing the number of nodes evaluated.

### Complexity Comparison

| Algorithm               | Nodes evaluated (worst case) |
|-------------------------|------------------------------|
| Pure Minimax            | O(b^d) = 9! = **362,880**    |
| Minimax + Alpha-Beta    | O(b^(d/2)) ≈ **9! / ~30×** = ~6,000 |

Where `b` = branching factor (≈ 9), `d` = depth (≈ 9).

### How It Works

```
Alpha (α) = best score the MAXIMIZER can guarantee so far  (starts at -∞)
Beta  (β) = best score the MINIMIZER can guarantee so far  (starts at +∞)
```

- **Beta cut-off**: If the maximizer finds a move that gives `score ≥ β`, the minimizer will never choose this branch — **prune**.
- **Alpha cut-off**: If the minimizer finds a move that gives `score ≤ α`, the maximizer will never choose this branch — **prune**.

### Visual Example

```
Maximizer at root:
    α = -∞
    Evaluates left branch → score = 3  → α = 3
    Evaluates right branch:
        Minimizer at right:
            β = +∞
            Evaluates first child → score = 2  → β = 2
            Now β (2) ≤ α (3)  ✂ PRUNE rest of right branch
```

---

## 🖥️ Screenshots

> *Replace with actual screenshots after running the project.*

| GUI — Mid Game | GUI — AI Wins (highlighted) |
|---|---|
| `[screenshot_midgame.png]` | `[screenshot_ai_wins.png]` |

**Terminal mode:**
```
===================================
   🎮  TIC-TAC-TOE  AI  CHALLENGE  🤖
===================================
  You are X.  AI is O.

  0 | 1 | 2
 ---+---+---
  3 | 4 | 5
 ---+---+---
  6 | 7 | 8

Your move (0-8): 4

  X | O | 
 ---+---+---
    | X |  
 ---+---+---
    |   | O

🤖  AI (HARD) is thinking…
    AI chose cell 2
```

---

## 🏗️ Design Decisions

- **Flat board representation**: A `list[str]` of 9 elements is used instead of a 2-D array for simplicity and fast indexing.
- **No global mutable state**: All game state is passed explicitly, making the minimax function a pure function (safe to call recursively without side effects).
- **Depth-adjusted scoring**: `score - depth` for AI wins ensures the AI picks the *fastest* winning path, not just any winning path.
- **Alpha-Beta on by default in Hard mode**: Reduces evaluated nodes by ~30× with no change in output quality.

---

## 📦 requirements.txt

```
# No external dependencies — uses Python standard library only
# Python 3.10+ required for `list[str]` and `X | Y` type hint syntax
```

---

## 🤝 Contributing

Pull requests welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## 📄 License

MIT License — free to use, modify, and distribute.
