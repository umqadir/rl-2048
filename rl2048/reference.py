"""Slow, obviously-correct single-board 2048, used only to test the fast env.

Boards here are plain Python lists of four lists of four ints (tile exponents,
0 for empty). Moves use an explicit slide-and-merge loop with no lookup tables,
so this file is easy to read and audit against the rules of 2048. It shares the
env's semantics: action order (0 up, 1 down, 2 left, 3 right), standard merge
scoring, and the exponent cap.
"""

CAP = 15

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3


def move_line_left(line):
    """Slide and merge a single line of four exponents toward index 0.

    Returns (new_line, reward). reward is the sum of face values of tiles created
    by merges. Each tile takes part in at most one merge per move.
    """
    tiles = [x for x in line if x != 0]
    result = []
    reward = 0
    i = 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1] and tiles[i] < CAP:
            merged = tiles[i] + 1
            result.append(merged)
            reward += 1 << merged
            i += 2
        else:
            result.append(tiles[i])
            i += 1
    result += [0] * (4 - len(result))
    return result, reward


def _lines(board, action):
    """Yield the four lines of the board in the direction of travel.

    Each line is a list of four exponents whose index 0 is the leading cell that
    tiles slide toward, so every direction reduces to move_line_left.
    """
    if action == LEFT:
        return [list(board[r]) for r in range(4)]
    if action == RIGHT:
        return [list(reversed(board[r])) for r in range(4)]
    if action == UP:
        return [[board[r][c] for r in range(4)] for c in range(4)]
    if action == DOWN:
        return [[board[r][c] for r in range(3, -1, -1)] for c in range(4)]
    raise ValueError("action must be 0 (up), 1 (down), 2 (left), or 3 (right)")


def _write_lines(lines, action):
    """Rebuild a board from moved lines, inverting the extraction in _lines."""
    board = [[0, 0, 0, 0] for _ in range(4)]
    if action == LEFT:
        for r in range(4):
            board[r] = list(lines[r])
    elif action == RIGHT:
        for r in range(4):
            board[r] = list(reversed(lines[r]))
    elif action == UP:
        for c in range(4):
            for r in range(4):
                board[r][c] = lines[c][r]
    elif action == DOWN:
        for c in range(4):
            for r in range(4):
                board[r][c] = lines[c][3 - r]
    return board


def move(board, action):
    """Deterministic move without spawning. Returns (new_board, reward, changed)."""
    lines = _lines(board, action)
    reward = 0
    moved_lines = []
    for line in lines:
        new_line, r = move_line_left(line)
        moved_lines.append(new_line)
        reward += r
    new_board = _write_lines(moved_lines, action)
    changed = new_board != [list(row) for row in board]
    return new_board, reward, changed


def legal_moves(board):
    """Return a list of four bools: whether each action changes the board."""
    return [move(board, a)[2] for a in range(4)]
