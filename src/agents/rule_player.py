from typing import Tuple, Optional, List, Dict
import numpy as np

from src.games.rules import legal_moves, opponent, DIRECTIONS, CORE_DIRECTIONS, in_bounds

Move = Tuple[int, int]

# ======================================================================
#               1. DETECÇÃO DE VITÓRIA IMEDIATA 
# ======================================================================
def find_five_in_a_row_move(board: np.ndarray, player: int) -> Optional[Move]:
    """
    Analisa todas as casas vazias e verifica se alguma delas,
    ao colocar o jogador, produz 5 em linha.
    """
    size = board.shape[0]
    
    empty_rows, empty_cols = np.where(board == 0)
    
    for r, c in zip(empty_rows, empty_cols):
        for dr, dc in [(0,1), (1,0), (1,1), (1,-1)]: # 4 direções
            count = 1
            # Frente
            for k in range(1, 5):
                nr, nc = r + dr*k, c + dc*k
                if 0 <= nr < size and 0 <= nc < size and board[nr][nc] == player:
                    count += 1
                else: break
            # Trás
            for k in range(1, 5):
                nr, nc = r - dr*k, c - dc*k
                if 0 <= nr < size and 0 <= nc < size and board[nr][nc] == player:
                    count += 1
                else: break
            
            if count >= 5:
                return (int(r), int(c))
    return None

# ======================================================================
#               2. DETECÇÃO DE CAPTURAS (PENTE)
# ======================================================================
def find_capture_moves_pente(board: np.ndarray, player: int) -> Dict[str, List[Move]]:
    """
    Deteta oportunidades de captura e de bloqueio segundo as regras do Pente.
    
    Returns:
        {
            "capture": [moves],
            "block":   [moves]
        }
    """
    size = board.shape[0]
    opp = opponent(player)
    captures = []
    blocks = []
    
    directions = [(0,1), (1,0), (1,1), (1,-1)]

    # Avaliação de padrões de captura
    for r in range(size):
        for c in range(size):
            if board[r, c] != player: continue
            
            for dr, dc in directions:
                r1, c1 = r + dr, c + dc
                r2, c2 = r + 2*dr, c + 2*dc
                r3, c3 = r + 3*dr, c + 3*dc
                
                if not in_bounds(size, size, r3, c3): continue
                
                 # Ataque: X O O _
                if (board[r1, c1] == opp and 
                    board[r2, c2] == opp and 
                    board[r3, c3] == 0):
                    captures.append((r3, c3))
                
    
                pass

    # Avaliação de bloqueios
    for r in range(size):
        for c in range(size):
            if board[r, c] != player: continue # Uma pedra minha
            
            for dr, dc in directions:
                r_next, c_next = r + dr, c + dc
                if in_bounds(size, size, r_next, c_next) and board[r_next, c_next] == player:
                    # Pontas
                    ra, ca = r - dr, c - dc       # Trás
                    rb, cb = r + 2*dr, c + 2*dc   # Frente
                    
                    # Perigo: OPP atrás, VAZIO à frente
                    if (in_bounds(size, size, ra, ca) and board[ra, ca] == opp and
                        in_bounds(size, size, rb, cb) and board[rb, cb] == 0):
                        blocks.append((rb, cb))
                        
                    # Perigo: VAZIO atrás, OPP à frente
                    if (in_bounds(size, size, ra, ca) and board[ra, ca] == 0 and
                        in_bounds(size, size, rb, cb) and board[rb, cb] == opp):
                        blocks.append((ra, ca))

    return {"capture": list(set(captures)), "block": list(set(blocks))}

# ======================================================================
#           3. DETECÇÃO DE FORKS (AMEAÇAS DUPLAS)
# ======================================================================


def get_best_tactical_move(board: np.ndarray, player: int, ruleset: str) -> Optional[Move]:
    """
    Retorna um movimento tático imediato (se existir).
    Prioridades:
      1. Vitória imediata (mate em 1)
      2. Bloquear derrota imediata
      3. Táticas de Pente (capturas e bloqueios)
    """
    opp = opponent(player)
    
   # Vitória imediata
    win_move = find_five_in_a_row_move(board, player)
    if win_move:
        return win_move

    # Bloquear derrota imediata
    block_win = find_five_in_a_row_move(board, opp)
    if block_win:
        return block_win

    # Táticas de Pente
    if ruleset == 'pente':
        pente_moves = find_capture_moves_pente(board, player)
        
        if pente_moves['capture']:
            return pente_moves['capture'][0]
            
        if pente_moves['block']:
            return pente_moves['block'][0]

 
    
    return None
