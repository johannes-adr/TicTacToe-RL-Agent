import tictactoe as TicTacToe

import torch.nn as nn
import torch

def play_against_bot(model: nn.Module):
    print("\n=== Play Tic-Tac-Toe vs AI ===\n")
    board = TicTacToe.parse_board("---_---_---")
    X = torch.tensor(board, dtype=torch.float32).flatten()

    human = TicTacToe.player_number("X")   # human plays X
    bot = TicTacToe.player_number("O")

    starter = int(input(f"You (0) or AI (1) should start: "))
    current_player = human if starter == 0 else bot

    while True:
        print(TicTacToe.format_board_tensor(X))

        if current_player == human:
            while True:
                try:
                    move = int(input("Your move (0-8): "))
                    if move < 0 or move > 8:
                        raise ValueError
                    if X[move] != 0:
                        print("Cell taken, try again.")
                        continue
                    break
                except ValueError:
                    print("Invalid input. Enter number 0-8.")

        else:
            with torch.no_grad():
                # give the network a board from the active player's perspective
                pboard = X.clone() if current_player == human else X * -1
                q = model(pboard)
                q -= (X != 0) * 10
                print(q)
                move = int(q.argmax().item())
                if X[move] != 0:                  # fallback if illegal
                    print(f"Illegal move {move} by bot!!")
                    legal = (X == 0).nonzero().flatten().tolist()
                    move = legal[0]
            print(f"Bot plays: {move}")

        X[move] = current_player

        result = TicTacToe.check_winner(X.numpy().reshape(board.shape))
        if result is not None:
            print(TicTacToe.format_board_tensor(X))
            print(f"\nGame over: {result}\n")
            break

        current_player *= -1
