
"""
=============================================================
  Narabe Games - Official Play Script
  Motor de Jogo para Competição e Testes Locais
  Permite executar partidas entre dois jogadores (bots).
=============================================================

Uso:
  $env:PYTHONPATH="."; python scripts/play.py player src.agents.random_player gomoku 15
  $env:PYTHONPATH="."; python scripts/play.py player src.agents.random_player pente 15
  $env:PYTHONPATH="."; python scripts/play.py player player gomoku 15
  $env:PYTHONPATH="."; python scripts/play.py player player pente 15

Notas:
  - O ficheiro "player.py" é o bot.
  - "random_player.py" é um bot de jogadas aleatórias.
  - Ambos devem conter a classe Player(rules, board_size)
    com o método play(board, turn_number, last_opponent_move).
=============================================================
"""

import importlib
import sys
import numpy as np
from src.games.gomoku_pente import apply_move_gomoku, apply_move_pente, display
from src.games.rules import empty_state

# ============================================================
#                    EXECUÇÃO DE UM JOGO
# ============================================================

def run_game(player1_module, player2_module, rules="gomoku", board_size=15):
    """
    Executa um jogo entre dois jogadores definidos por módulos externos.
    """
    print(f"\n Jogo: {rules.upper()}  |  Tabuleiro: {board_size}x{board_size}")
    print(f" Player 1: {player1_module}")
    print(f" Player 2: {player2_module}\n")

    # Importação dinâmica dos jogadores
    try:
        Player1 = importlib.import_module(player1_module).Player
        Player2 = importlib.import_module(player2_module).Player
    except ModuleNotFoundError as e:
        print(f" Erro ao importar módulos: {e}")
        sys.exit(1)

    # Instancia os jogadores
    p1 = Player1(rules, board_size)
    p2 = Player2(rules, board_size)

    # Estado inicial
    state = empty_state(board_size, board_size)
    turn = 0
    last_move = None
    apply_move = apply_move_gomoku if rules == "gomoku" else apply_move_pente

    # Loop principal de jogadas
    while True:
        current_player = 1 if turn % 2 == 0 else 2
        player = p1 if current_player == 1 else p2

        
        move = player.play(state.board.tolist(), turn, last_move)

        # Validação da jogada
        if (
            not isinstance(move, tuple)
            or len(move) != 2
            or move[0] < 0
            or move[1] < 0
            or move[0] >= board_size
            or move[1] >= board_size
            or state.board[move] != 0
        ):
            print(f" Jogada inválida do Player {current_player}: {move}")
            print(" Vitória automática do adversário.\n")
            break

        # Aplica a jogada
        state, info = apply_move(state, move)
        last_move = move

        print(f" Turno {turn:02d}: Player {current_player} joga em {move}")
        display(state.board)

        # Verifica fim de jogo
        if info["winner"]:
            print(f" Vitória do Player {info['winner']}!\n")
            break
        if info.get("draw"):
            print(" Empate!\n")
            break

        turn += 1

# ============================================================
#                   EXECUÇÃO VIA CLI
# ============================================================

if __name__ == "__main__":
    
    if len(sys.argv) < 3:
        print("Uso correto: python3 play.py <player1> <player2> [rules] [board_size]")
        print("Exemplo: python3 play.py player random gomoku 15")
        sys.exit(0)

    player1 = sys.argv[1].replace(".py", "")
    player2 = sys.argv[2].replace(".py", "")
    rules = sys.argv[3].lower() if len(sys.argv) > 3 else "gomoku"
    board_size = int(sys.argv[4]) if len(sys.argv) > 4 else 15

    run_game(player1, player2, rules, board_size)
