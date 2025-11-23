import numpy as np
import torch

def check_winner(board: np.ndarray):
    n_rows, n_cols = board.shape
    
    # Rows and columns
    row_sums = board.sum(axis=1)
    col_sums = board.sum(axis=0)
    
    # Diagonals
    main_diag_sum = np.trace(board)
    anti_diag_sum = np.trace(np.fliplr(board))
    
    # Combine all sums
    all_sums = np.concatenate([row_sums, col_sums, [main_diag_sum, anti_diag_sum]])
    
    # Determine winner
    if n_rows == n_cols:  # only check diagonals if square
        all_sums = np.concatenate([row_sums, col_sums, [main_diag_sum, anti_diag_sum]])
    else:
        all_sums = np.concatenate([row_sums, col_sums])

    if np.any(all_sums == n_cols):
        return "X"
    elif np.any(all_sums == -n_cols):
        return "O"
    elif not np.any(board == 0):
        return "Draw"
    else:
        return None


charmap = {
    "-": 0.0,
    "o": -1.0,
    "x": 1.0
}
def player_number(n: str):
    return charmap[n.lower()]

nummap = {
    player_number("X"): "X",
    player_number("O"): "O",
    0: "-"
}
def number_to_player(num: float):
    return nummap[num]

def parse_row(row: str):
    return [player_number(c) for c in row]

def parse_board(board: str):
    rows = [parse_row(row) for row in board.split("_")]
    return np.array(rows)

def board_to_string(board: torch.Tensor):
    revmap = {
        0.0: "-",
        1.0: "x",
        -1.0: "o",
    }

    flat = board.detach().cpu().flatten()
    rows = []
    for i in range(0, flat.numel(), 3):
        rows.append("".join(revmap[float(cell)] for cell in flat[i:i+3]))
    return "_".join(rows)

def format_board_tensor(board: torch.Tensor):
    s = ""
    for i in range(3):
        row = board[i*3 : (i+1) * 3]
        s += "|"
        for j in range(3):
            s += nummap[float(row[j])] + "|"
        s+="\n"
    return s[0:-1]
