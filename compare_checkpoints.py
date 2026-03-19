import os
import sys
import numpy as np

from src.games.rules import empty_state, GameState
from src.games.gomoku_pente import apply_move_gomoku, apply_move_pente

from src.agents.mcts import MCTS
from src.net.NeuralNetResNet import NeuralNetResNet
from src.adapters.game_adapters import GomokuGame, PenteGame
from src.agents.rule_player import get_best_tactical_move


# ======================================================================
# CONFIGURAÇÃO
# ======================================================================

BOARD_SIZE = 15
GAMES_PER_MATCH = 20  # Número de jogos por modalidade

# Ajusta estes nomes se o Windows tiver criado cópias com outro padrão
CKPT_NEW_GOMOKU = "alphazero_resnet_gomoku.pth.tar"
CKPT_OLD_GOMOKU = "alphazero_resnet_gomoku.pth - Cópia.tar"

CKPT_NEW_PENTE = "alphazero_resnet_pente.pth.tar"
CKPT_OLD_PENTE = "alphazero_resnet_pente.pth - Cópia.tar"

NAME_NEW = "NOVO (Checkpoint actual)"
NAME_OLD = "ANTIGO (Checkpoint cópia)"


# ======================================================================
# CLASSE DE JOGADOR PARAMETRIZADA POR CHECKPOINT
# ======================================================================

class EvaluatedPlayer:
    """
    Versão do Player que permite escolher explicitamente o ficheiro de checkpoint.
    A lógica interna (estado, fallback táctico, MCTS) replica a do player.py.
    """
    def __init__(self, rules, board_size, ckpt_file):
        self.rules = rules.lower()
        self.board_size = board_size

        # Escolher jogo
        if self.rules == "gomoku":
            self.game = GomokuGame(board_size)
        else:
            self.game = PenteGame(board_size)

        # Estado interno (com capturas em Pente)
        self.current_state = GameState(
            board=np.zeros((board_size, board_size), dtype=np.int8),
            player=1,
            captures={1: 0, 2: 0} if self.rules == "pente" else None
        )

        # Rede neural
        self.net = NeuralNetResNet(game=self.game, n_channels=64)

        ckpt_path = os.path.join("checkpoints", ckpt_file)
        if os.path.exists(ckpt_path):
            try:
                self.net.load_checkpoint("checkpoints", ckpt_file)
                print(f"[PLAYER {ckpt_file}] Modelo carregado.")
            except Exception as e:
                print(f"[PLAYER {ckpt_file}] Erro ao carregar checkpoint: {e}")
                print("    -> A usar pesos aleatórios.")
        else:
            print(f"[PLAYER {ckpt_file}] Checkpoint não encontrado em {ckpt_path}.")

        self.mcts = MCTS(self.game, self.net, n_simulations=2000, c_puct=1.0)
        self.net.pred_cache = {}

        self.ckpt_file = ckpt_file

    def play(self, board, turn_number, last_opponent_move):
        board_np = np.array(board, dtype=np.int8)

        # 1. Sincronizar estado interno com jogada do oponente
        if last_opponent_move is not None:
            try:
                self.current_state, _ = self.game.apply_move(self.current_state, last_opponent_move)
            except Exception:
                # Se algo correr mal, forçamos o tabuleiro interno a coincidir
                self.current_state.board = board_np

        if not np.array_equal(self.current_state.board, board_np):
            self.current_state.board = board_np

        # 2. Abertura: jogar ao centro se o tabuleiro estiver vazio
        if turn_number == 0 and np.sum(board_np) == 0:
            center = self.board_size // 2
            move = (center, center)
            self.current_state, _ = self.game.apply_move(self.current_state, move)
            return move

        # 3. Táticas hardcoded (RulePlayer)
        tactical = get_best_tactical_move(board_np, 1, self.rules)
        if tactical:
            print(f"[{self.ckpt_file}][TÁTICA] Jogada forçada: {tactical}")
            self.current_state, _ = self.game.apply_move(self.current_state, tactical)
            return tactical

        # 4. MCTS normal
        try:
            probs = self.mcts.get_action_prob(
                self.current_state,
                temp=0,
                add_root_noise=False,
                time_limit=4.5
            )

            best_move = None
            best_prob = -1.0
            for r in range(self.board_size):
                for c in range(self.board_size):
                    idx = r * self.board_size + c
                    if board_np[r][c] == 0 and probs[idx] > best_prob:
                        best_prob = probs[idx]
                        best_move = (r, c)

            if best_move is None:
                legal = self.game.legal_moves(self.current_state)
                best_move = legal[0] if legal else (0, 0)

            self.current_state, _ = self.game.apply_move(self.current_state, best_move)
            return best_move

        except Exception as e:
            print(f"[{self.ckpt_file}][CRITICAL] Erro MCTS: {e}")
            if tactical:
                return tactical
            legal = self.game.legal_moves(self.current_state)
            return legal[0] if legal else (0, 0)


# ======================================================================
# TORNEIO NOVO vs ANTIGO
# ======================================================================

def run_match(game_type, n_games):
    print(f"\n{'='*60}")
    print(f"   TORNEIO: {game_type.upper()} (Novo vs Antigo) — {n_games} Jogos")
    print(f"{'='*60}")

    stats = {NAME_NEW: 0, NAME_OLD: 0, "Draws": 0}
    apply_move = apply_move_gomoku if game_type == "gomoku" else apply_move_pente

    for i in range(n_games):
        # Alternar quem começa (Preto)
        if i % 2 == 0:
            p1_name, p2_name = NAME_NEW, NAME_OLD
            ckpt_p1 = CKPT_NEW_GOMOKU if game_type == "gomoku" else CKPT_NEW_PENTE
            ckpt_p2 = CKPT_OLD_GOMOKU if game_type == "gomoku" else CKPT_OLD_PENTE
        else:
            p1_name, p2_name = NAME_OLD, NAME_NEW
            ckpt_p1 = CKPT_OLD_GOMOKU if game_type == "gomoku" else CKPT_OLD_PENTE
            ckpt_p2 = CKPT_NEW_GOMOKU if game_type == "gomoku" else CKPT_NEW_PENTE

        print(f"\nJogo {i+1}/{n_games}: {p1_name} (Preto) vs {p2_name} (Branco)")

        try:
            p1 = EvaluatedPlayer(game_type, BOARD_SIZE, ckpt_p1)
            p2 = EvaluatedPlayer(game_type, BOARD_SIZE, ckpt_p2)
        except Exception as e:
            print(f"Erro ao iniciar jogadores: {e}")
            continue

        state = empty_state(BOARD_SIZE, BOARD_SIZE, pente=(game_type == "pente"))
        turn = 0
        last_move = None

        while True:
            current_agent = p1 if turn % 2 == 0 else p2
            current_name = p1_name if turn % 2 == 0 else p2_name

            try:
                move = current_agent.play(state.board.tolist(), turn, last_move)
            except Exception as e:
                print(f"   [CRASH] {current_name} crashou: {e}")
                winner = p2_name if turn % 2 == 0 else p1_name
                stats[winner] += 1
                break

            # Validação simples: casa vazia
            if state.board[move[0], move[1]] != 0:
                print(f"   [ILEGAL] {current_name} jogou em casa ocupada {move}")
                winner = p2_name if turn % 2 == 0 else p1_name
                stats[winner] += 1
                break

            state, info = apply_move(state, move)
            last_move = move

            if info["winner"]:
                winner_idx = info["winner"]
                real_winner = p1_name if winner_idx == 1 else p2_name
                print(f"   -> Vencedor: {real_winner} (em {turn} jogadas)")
                stats[real_winner] += 1
                break

            if info.get("draw") or turn > 200:
                print(f"   -> Empate (em {turn} jogadas)")
                stats["Draws"] += 1
                break

            turn += 1

    return stats


# ======================================================================
# MAIN
# ======================================================================

if __name__ == "__main__":
    results_gomoku = run_match("gomoku", GAMES_PER_MATCH)
    results_pente = run_match("pente", GAMES_PER_MATCH)

    print(f"\n\n{'#'*60}")
    print(f"{'RESULTADOS FINAIS — NOVO vs ANTIGO':^60}")
    print(f"{'#'*60}")

    def print_res(title, s):
        total = s[NAME_NEW] + s[NAME_OLD] + s["Draws"]
        if total == 0:
            total = 1

        winrate_new = (s[NAME_NEW] / total) * 100

        print(f"\n--- {title} ---")
        print(f"{NAME_NEW} venceu : {s[NAME_NEW]}")
        print(f"{NAME_OLD} venceu : {s[NAME_OLD]}")
        print(f"Empates            : {s['Draws']}")
        print(f"TaxaVit. {NAME_NEW}: {winrate_new:.1f}%")

        if s[NAME_NEW] > s[NAME_OLD]:
            print(">> CONCLUSÃO: O checkpoint NOVO é superior ao ANTIGO. ✅")
        elif s[NAME_NEW] < s[NAME_OLD]:
            print(">> CONCLUSÃO: O checkpoint ANTIGO está a ganhar. ❌")
        else:
            print(">> CONCLUSÃO: Desempenho equivalente. ⚠️")

    print_res("GOMOKU", results_gomoku)
    print_res("PENTE", results_pente)
    print("\n")
