from random import random
from typing import TypedDict

import os

from play_against_bot import play_against_bot
import tictactoe as TicTacToe
import torch
import neuralnet
import torch.nn as nn


class Move(TypedDict):
    current_board: torch.Tensor
    action: int
    reward: float
    skip_propagation: bool

def train_game(model: nn.Module, epsilon: float):
    board = TicTacToe.parse_board("---_---_---")
    X = torch.tensor(board, dtype=torch.float32).flatten()
    #                           X   O
    memory: list[list[Move]] = [[], []]

    current_player = TicTacToe.player_number("X")
    for _ in range(100):
        if current_player == TicTacToe.player_number("X"):
            pboard = X.clone()
        else:
            pboard = X * -1
        pmemidx = 0 if current_player == 1 else 1
        pmem = memory[pmemidx]


        if random() < epsilon:
            
            chosen_cell_idx = int(random() * 9)
            while pboard[chosen_cell_idx] != 0:
                chosen_cell_idx = int(random() * 9)
        else:
            with torch.no_grad():
                y_pred: torch.Tensor = model(pboard)
                chosen_cell_idx = int(y_pred.argmax().item())

        if pboard[chosen_cell_idx] != 0:
            pmem.append({
                "reward": -1.0,
                "action": chosen_cell_idx,
                "current_board": pboard,
                "skip_propagation": True
            })
            break
        else:
            X[chosen_cell_idx] = current_player

            result = TicTacToe.check_winner(X.numpy().reshape(board.shape))
            if result == "Draw":
                reward = 0.2
            elif result == None:
                reward = 0
            else:
                reward = 2.0


            pmem.append({
                "reward": reward,
                "action": chosen_cell_idx,
                "current_board": pboard,
                "skip_propagation": False
            })

            if result is not None:
                if result == "Draw":
                    other_reward = 0.2
                else:
                    other_reward = -2.0
                memory[1-pmemidx][-1]["reward"] = other_reward
                break

        # change player
        current_player *= -1
        
    return memory


    

def pretty_print_memory(mem: list[Move]):
    for move in mem:
        print(TicTacToe.format_board_tensor(move["current_board"]))
        print(f"Doing move {move['action']} - reward: {move['reward']}")


def optimize(model: nn.Module, loss_fn: nn.MSELoss, optimizer: torch.optim.Optimizer, memories: list[list[Move]]):
    total_loss = torch.tensor(0.0)
    
    for gamemem in memories:
        for move in gamemem:
            q_values: torch.Tensor = model(move["current_board"])
            
            target = q_values.clone().detach()
            target[move["action"]] = move["reward"]

            total_loss += loss_fn(q_values, target)

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    memories.clear()
    pass

def reward_steps(memory: list[Move], gamma=0.95):
    G = 0
    for move in reversed(memory):
        # if move["skip_propagation"] == True:
        #     continue
        G = move["reward"] + gamma * G
        move["reward"] = G
       

def train(model: nn.Module, loss_fn, optimizer, epochs = 100_000):
    memories: list[list[Move]] = []

    for i in range(0, epochs):    
        memory_x, memory_o = train_game(model, max(1.0 - (1.0 / epochs) * i,0))
        memories.extend([memory_x, memory_o])
    
        [reward_steps(mem) for mem in memories]

        # if(len(memory_x) >= 50):
        #     pretty_print_memory(memory_x)
        #     return
        if i % 100 == 0:
            print(f"{i}/{epochs} {len(memory_x)}")

        optimize(model, loss_fn, optimizer, memories)


def get_trained_model():
    model = neuralnet.create_model()

    weights_path = "model_weights.pth"

    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path))
        model.eval() 
    else:
        loss_fn = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        train(model, loss_fn, optimizer)

        torch.save(model.state_dict(), weights_path)
    
    return model

def start_game():
    model = get_trained_model()
    play_against_bot(model)


# start_game()