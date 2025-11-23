from flask import Flask, render_template
import tictactoe as TicTacToe

import torch
from board import get_trained_model

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

model = get_trained_model()

# the board needs to look live the bot is alway X and the player is O. handle this by frontend
@app.route("/predict/<string:boardraw>")
def predict(boardraw: str):
    board = TicTacToe.parse_board(boardraw)
    X = torch.tensor(board, dtype=torch.float32).flatten()
    with torch.no_grad():
        q = model(X)
        q -= (X != 0) * 1e9 # mask away illegal moves
        move = int(q.argmax().item())
        if X[move] != 0:                  # fallback if illegal
            return {"error": "illegal move by bot!"}
        X[move] = TicTacToe.player_number("X") 

    return {
        "board": TicTacToe.board_to_string(X),
    }




if __name__ == "__main__":
    app.run(debug=True)