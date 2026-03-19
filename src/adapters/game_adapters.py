import numpy as np
from src.games.rules import empty_state, is_draw, legal_moves, has_five_in_a_row
from src.games.gomoku_pente import apply_move_gomoku, apply_move_pente, winner as pente_winner


class GomokuGame:
    """
    Adaptador para o jogo Gomoku.
    Fornece interface unificada para AlphaZero.
    """
    def __init__(self, n=15):
        self.n = n
        self.name = "gomoku"

    def start_state(self):
        return empty_state(self.n, self.n, pente=False)

    def legal_moves(self, state):
        return legal_moves(state.board)  

    def apply_move(self, state, move):
        return apply_move_gomoku(state, move)

    def winner(self, state):
        for p in (1, 2):
            if has_five_in_a_row(state.board, p):
                return p
        return None

    def is_draw(self, state):
        return is_draw(state)



class PenteGame:
    """
    Adaptador para o jogo Pente.
    Inclui lógica de capturas e vitória alternativa.
    """
    def __init__(self, n=15):
        self.n = n
        self.name = "pente"

    def start_state(self):
        return empty_state(self.n, self.n, pente=True)

    def legal_moves(self, state):
        return legal_moves(state.board)   

    def apply_move(self, state, move):
        return apply_move_pente(state, move)

    def winner(self, state):
        return pente_winner(state)

    def is_draw(self, state):
        return is_draw(state)
