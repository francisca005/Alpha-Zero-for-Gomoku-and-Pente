import random

class Player:
    """
    Implementação simples de um jogador que escolhe
    movimentos válidos uniformemente ao acaso.
    """
    def __init__(self, rules, board_size):
        self.board_size = board_size
    
    def play(self, board, turn_number, last_opponent_move):
        """
        Retorna um movimento válido aleatório.

        Args:
            board: matriz NxN com estado atual.
            turn_number: número do turno atual.
            last_opponent_move: último movimento adversário.

        Returns:
            (r, c): coordenadas de uma jogada válida.
        """
        valid_moves = []
        for r in range(self.board_size):
            for c in range(self.board_size):
                if board[r][c] == 0:
                    valid_moves.append((r, c))
        if not valid_moves: return 0, 0
        return random.choice(valid_moves)