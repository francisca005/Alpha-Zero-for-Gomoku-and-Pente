from typing import Tuple, Optional, Dict, List
import numpy as np

from src.games.rules import (
    GameState, opponent, has_five_in_a_row, is_draw, 
    DIRECTIONS, legal_moves
)

Move = Tuple[int, int]

# ============================================================
#                    GOMOKU — APPLY MOVE
# ============================================================
def apply_move_gomoku(state: GameState, move: Move):
    """
    Executa um movimento no Gomoku e retorna o novo estado
    e informação sobre o jogo (vitória/empate).
    """
    board = state.board.copy()
    r, c = move
    board[r, c] = state.player

    winner_player = state.player if has_five_in_a_row(board, state.player) else None
    draw = False
    if winner_player is None:
        draw = np.all(board != 0)

    new_state = GameState(
        board=board,
        player=opponent(state.player),
        captures=None
    )
    info = {"winner": winner_player, "draw": draw}
    return new_state, info

# ============================================================
#                    PENTE — LÓGICA COMPLETA
# ============================================================
def _captures_from_move(board: np.ndarray, move: Move, player: int) -> List[Move]:
    """
    Retorna a lista de coordenadas que devem ser removidas devido
    a capturas do Pente.
    """
    H, W = board.shape
    r, c = move
    opp = opponent(player)
    removed = []

    for dr, dc in DIRECTIONS:
        # Frente
        r1, c1 = r+dr, c+dc
        r2, c2 = r+2*dr, c+2*dc
        r3, c3 = r+3*dr, c+3*dc

        if (0 <= r3 < H and 0 <= c3 < W and
            board[r1, c1] == opp and board[r2, c2] == opp and board[r3, c3] == player):
            removed.extend([(r1, c1), (r2, c2)])
        # Trás
        rb1, cb1 = r-dr, c-dc
        rb2, cb2 = r-2*dr, c-2*dc
        rb3, cb3 = r-3*dr, c-3*dc

        if (0 <= rb3 < H and 0 <= cb3 < W and
            board[rb1, cb1] == opp and board[rb2, cb2] == opp and board[rb3, cb3] == player):
            removed.extend([(rb1, cb1), (rb2, cb2)])

    # Elimina duplicados mantendo ordem
    return list(dict.fromkeys(removed))

# ======================================================================
#                         PENTE — APPLY MOVE
# ======================================================================

def apply_move_pente(state: GameState, move: Move):
    """
    Executa um movimento segundo as regras do Pente, incluindo:
    - captura de pares inimigos
    - vitória por 5 em linha
    - vitória por capturas
    """
    current_captures = state.captures if state.captures is not None else {1: 0, 2: 0}

    board = state.board.copy()
    r, c = move
    board[r, c] = state.player

    removed = _captures_from_move(board, move, state.player)
    for (rr, cc) in removed:
        board[rr, cc] = 0

    new_captures = dict(current_captures)
    if removed:
        new_captures[state.player] += len(removed) // 2

    winner_player = None
    if has_five_in_a_row(board, state.player):
        winner_player = state.player
    elif new_captures[state.player] >= 5:
        winner_player = state.player

    draw = False
    if winner_player is None:
        draw = np.all(board != 0)

    new_state = GameState(
        board=board,
        player=opponent(state.player),
        captures=new_captures
    )

    info = {
        "winner": winner_player,
        "draw": draw,
        "removed": removed,
        "captures": new_captures,
    }
    return new_state, info

# ============================================================
#                     FUNÇÃO WINNER 
# ============================================================
def winner(state: GameState) -> Optional[int]:
    """
    Determina o vencedor:
    - 5 em linha
    - condição de capturas (Pente)
    """
    for p in (1, 2):
        if has_five_in_a_row(state.board, p):
            return p

    
    if hasattr(state, 'captures') and state.captures is not None:
        for p in (1, 2):
            if state.captures.get(p, 0) >= 5:
                return p
    return None

# Alias para movimentos legais em Pente
legal_moves_pente = legal_moves


# ======================================================================
#                           DISPLAY DO TABULEIRO
# ======================================================================

def display(board: np.ndarray):
    """
    Mostra o tabuleiro no terminal para debugging.
    """
    size = board.shape[0]
    print("\n   " + " ".join(f"{i:2}" for i in range(size)))
    for i, row in enumerate(board):
        line = " ".join("●" if x == 1 else "○" if x == 2 else "·" for x in row)
        print(f"{i:2} {line}")
    print()

