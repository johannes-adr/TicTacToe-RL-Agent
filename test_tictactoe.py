import unittest
import numpy as np
from tictactoe import parse_board, check_winner

class TestTicTacToe(unittest.TestCase):

    def test_parse_board(self):
        board = parse_board("x--_o--_---")
        expected = np.array([
            [1., 0., 0.],
            [-1., 0., 0.],
            [0., 0., 0.]
        ])
        np.testing.assert_array_equal(board, expected)

    def test_x_row_win(self):
        board = np.array([
            [1., 1., 1.],
            [0., -1., 0.],
            [-1., 0., -1.]
        ])
        self.assertEqual(check_winner(board), "X")

    def test_o_col_win(self):
        board = np.array([
            [-1.,  1.,  0.],
            [-1.,  0.,  1.],
            [-1.,  0.,  0.]
        ])
        self.assertEqual(check_winner(board), "O")

    def test_x_diagonal_win(self):
        board = np.array([
            [ 1.,  0., -1.],
            [ 0.,  1.,  0.],
            [-1.,  0.,  1.]
        ])
        self.assertEqual(check_winner(board), "X")

    def test_no_winner(self):
        board = np.array([
            [ 1., -1.,  0.],
            [-1.,  1., -1.],
            [ 0.,  1., -1.]
        ])
        self.assertIsNone(check_winner(board))

    def test_draw(self):
        board = np.array([
            [ 1., -1.,  1.],
            [-1.,  1., -1.],
            [-1.,  1., -1.]
        ])
        self.assertEqual(check_winner(board), "Draw")

    def test_larger_board_o_win(self):
        board = np.array([
            [ 0.,  1.,  0.,  1.],
            [-1., -1., -1., -1.],
            [ 1.,  0.,  0.,  1.],
            [ 0.,  0.,  0.,  0.]
        ])
        self.assertEqual(check_winner(board), "O")


if __name__ == "__main__":
    unittest.main()
