from typing import List, Tuple, Optional, Dict
import numpy as np

Move = Tuple[int, int]

# Direções básicas (8 direções)
DIRECTIONS = [
    (-1, 0), (1, 0),    # vertical
    (0, -1), (0, 1),    # horizontal
    (-1, -1), (1, 1),   # diagonal principal
    (-1, 1), (1, -1)    # diagonal secundária
]

# Pares de direções para varredura eficiente
CORE_DIRECTIONS = [
    (1, 0),    # vertical 
    (0, 1),    # horizontal 
    (1, 1),    # diagonal principal 
    (1, -1)    # diagonal secundária 
]

# -----------------------------------------------------------
#               UTILIDADES E ESTRURA DO ESTADO
# -----------------------------------------------------------

def opponent(player: int) -> int:
    return 2 if player == 1 else 1

def in_bounds(H: int, W: int, r: int, c: int) -> bool:
    return 0 <= r < H and 0 <= c < W

class GameState:
    """
    Representa um estado de jogo genérico (Gomoku ou Pente).
    """
    def __init__(self, board: np.ndarray, player: int, captures=None):
        self.board = board       
        self.player = player     
        self.captures = captures # None em Gomoku, dict em Pente

def empty_state(H: int, W: int, pente: bool = False) -> GameState:
    board = np.zeros((H, W), dtype=np.int8)
    if pente:
        return GameState(board=board, player=1, captures={1: 0, 2: 0})
    else:
        return GameState(board=board, player=1, captures=None)

def place_stone(board: np.ndarray, move: Move, player: int) -> np.ndarray:
    r, c = move
    newb = board.copy()
    newb[r, c] = player
    return newb

# ===========================================================
#            DETEÇÃO DE VITORIA (5-EM-LINHA) 
# ===========================================================

def has_five_in_a_row(board: np.ndarray, player: int) -> bool:
    H, W = board.shape
    
    # Horizontal
    for r in range(H):
        cnt = 0
        for c in range(W):
            if board[r, c] == player:
                cnt += 1
                if cnt >= 5: return True
            else: cnt = 0

    # Vertical
    for c in range(W):
        cnt = 0
        for r in range(H):
            if board[r, c] == player:
                cnt += 1
                if cnt >= 5: return True
            else: cnt = 0

    # Diagonal principal 
    for r in range(H - 4):
        for c in range(W - 4):
            if np.all(board[[r,r+1,r+2,r+3,r+4], [c,c+1,c+2,c+3,c+4]] == player):
                return True

    # Diagonal secundária 
    for r in range(4, H):
        for c in range(W - 4):
            if np.all(board[[r,r-1,r-2,r-3,r-4], [c,c+1,c+2,c+3,c+4]] == player):
                return True

    return False
    

def is_draw(state: GameState) -> bool:
    return np.all(state.board != 0)

def legal_moves(board: np.ndarray) -> List[Move]:
    H, W = board.shape
    return [(r, c) for r in range(H) for c in range(W) if board[r, c] == 0]

# ===========================================================
#           HEURÍSTICAS AVANÇADAS (TÁTICAS)
# ===========================================================

def get_line_info(board: np.ndarray, r: int, c: int, dr: int, dc: int, player: int) -> Tuple[int, int, int]:
    """
    Mede o comprimento da linha gerada por colocar uma peça em (r,c)
    e indica se as extremidades estão abertas.
    """
    H, W = board.shape
    opponent_player = opponent(player)
    
    # Extensão positiva
    length = 0
    open_p = 0
    for i in range(1, 6):
        rr, cc = r + dr * i, c + dc * i
        if not in_bounds(H, W, rr, cc) or board[rr, cc] == opponent_player:
            break
        if board[rr, cc] == player:
            length += 1
        elif board[rr, cc] == 0:
            open_p = 1
            break
            
    # Extensão negativa
    length_n = 0
    open_n = 0
    for i in range(1, 6):
        rr, cc = r - dr * i, c - dc * i
        if not in_bounds(H, W, rr, cc) or board[rr, cc] == opponent_player:
            break
        if board[rr, cc] == player:
            length_n += 1
        elif board[rr, cc] == 0:
            open_n = 1
            break

    return (length + length_n + 1, open_p, open_n)


def find_n_in_a_row(board: np.ndarray, player: int, length: int) -> List[Move]:
    """
    Procura movimentos que criam uma linha aberta de tamanho `length`.
    """
    H, W = board.shape
    critical_moves = []
    
    for r in range(H):
        for c in range(W):
            if board[r, c] == 0:
                
                for dr, dc in CORE_DIRECTIONS:
                    line_length, open_p, open_n = get_line_info(board, r, c, dr, dc, player)
                    
                    board[r, c] = 0
                    
                    if line_length == length and open_p == 1 and open_n == 1:
                        critical_moves.append((r, c))

    return list(set(critical_moves))

# ===========================================================
#               PENTE — DETEÇÃO DE CAPTURAS
# ===========================================================

def find_capture_moves(board: np.ndarray, player: int) -> Dict[str, List[Move]]:
    """
    Retorna:
    - capture: movimentos que capturam imediatamente duas peças do oponente.
    - block: movimentos que impedem que o oponente capture duas peças.
    """
    H, W = board.shape
    opp = opponent(player)
    capture_moves = []
    block_moves = []
    
    for r in range(H):
        for c in range(W):
            if board[r, c] == 0:
                
                for dr, dc in DIRECTIONS:
                    # Captura: P O O P
                    if (in_bounds(H, W, r + 3*dr, c + 3*dc) and
                        board[r + dr, c + dc] == opp and 
                        board[r + 2*dr, c + 2*dc] == opp and 
                        board[r + 3*dr, c + 3*dc] == player):
                        capture_moves.append((r, c))
                        
                    # Bloqueio: O S S O
                    if (in_bounds(H, W, r + 3*dr, c + 3*dc) and
                        board[r + dr, c + dc] == player and 
                        board[r + 2*dr, c + 2*dc] == player and 
                        board[r + 3*dr, c + 3*dc] == opp):
                        block_moves.append((r, c))
                        
    return {
        "capture": list(set(capture_moves)),
        "block": list(set(block_moves))
    }
