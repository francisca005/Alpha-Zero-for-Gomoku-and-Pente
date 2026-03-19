import os
import numpy as np
from src.agents.mcts import MCTS
from src.net.NeuralNetResNet import NeuralNetResNet
from src.adapters.game_adapters import GomokuGame, PenteGame
from src.games.rules import GameState
from src.agents.rule_player import get_best_tactical_move 

class Player:
    """
    Jogador AlphaZero com ResNet + MCTS.
    Inclui:
    - sincronização com estado externo
    - aplicador de última jogada do adversário
    - abertura otimizada
    - heurísticas táticas
    - MCTS com limite de tempo
    """
    def __init__(self, rules, board_size):
        self.rules = rules.lower()
        self.board_size = board_size

        # Seleção de jogo e checkpoint
        if self.rules == "gomoku":
            self.game = GomokuGame(board_size)
            self.ckpt = "alphazero_resnet_gomoku.pth.tar"
        else:
            self.game = PenteGame(board_size)
            self.ckpt = "alphazero_resnet_pente.pth.tar"
        
        # Estado interno
        self.current_state = GameState(
            board=np.zeros((board_size, board_size), dtype=np.int8),
            player=1, 
            captures={1: 0, 2: 0} if self.rules == "pente" else None
        )
        # Rede neural
        self.net = NeuralNetResNet(game=self.game, n_channels=64)
        ckpt_path = os.path.join("checkpoints", self.ckpt)
        
        if os.path.exists(ckpt_path):
            try:
                self.net.load_checkpoint("checkpoints", self.ckpt)
                print(f"[PLAYER] Modelo carregado: {self.ckpt}")
            except: print("[PLAYER] Erro load. Pesos aleatórios.")
        else: print("[PLAYER] Checkpoint não encontrado.")

        self.mcts = MCTS(self.game, self.net, n_simulations=2000, c_puct=1.0)
        self.net.pred_cache = {} 

    # ==================================================================
    #                               DECISÃO
    # ==================================================================

    def play(self, board, turn_number, last_opponent_move):
        """
        Escolhe uma jogada com:
        - sincronização de estado
        - abertura
        - heurísticas táticas
        - MCTS (temp=0)
        """
        board_np = np.array(board, dtype=np.int8)
        # 1. Sincronização da jogada do adversário
        if last_opponent_move is not None:
            try:
                self.current_state, _ = self.game.apply_move(self.current_state, last_opponent_move)
            except: self.current_state.board = board_np
        
        if not np.array_equal(self.current_state.board, board_np):
            self.current_state.board = board_np

        # 2. Abertura
        if turn_number == 0 and np.sum(board_np) == 0:
            center = self.board_size // 2
            move = (center, center)
            self.current_state, _ = self.game.apply_move(self.current_state, move)
            return move

        # 3. Táticas Hardcoded (RulePlayer)
        tactical = get_best_tactical_move(board_np, 1, self.rules)
        if tactical:
            print(f"[TÁTICA] Jogada forçada: {tactical}")
            self.current_state, _ = self.game.apply_move(self.current_state, tactical)
            return tactical

        # 4. MCTS
        try:
            probs = self.mcts.get_action_prob(self.current_state, temp=0, add_root_noise=False, time_limit=4.5)
            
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
                best_move = legal[0] if legal else (0,0)

            self.current_state, _ = self.game.apply_move(self.current_state, best_move)
            return best_move

        except Exception as e:
            print(f"[CRITICAL] Erro MCTS: {e}")
            if tactical: return tactical
            legal = self.game.legal_moves(self.current_state)
            return legal[0] if legal else (0,0)