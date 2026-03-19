from src.agents.mcts import MCTS
from src.net.NeuralNet import NeuralNet
from src.adapters.game_adapters import GomokuGame, PenteGame


class AZPlayer:
    """
    Jogador AlphaZero:
    - MCTS com reutilização da árvore
    - Rede Neural otimizada (JIT + FP16)
    - Pesquisa baseada em limite de tempo
    """

    def __init__(self, rules: str, board_size: int):
        """
        Args:
            rules: "gomoku" ou "pente"
            board_size: dimensão do tabuleiro (ex.: 15)
        """
        self.rules = rules
        self.board_size = board_size

        # Seletor de jogo
        if rules == "gomoku":
            self.game = GomokuGame(board_size)
        else:
            self.game = PenteGame(board_size)

        # Rede neural
        self.net = NeuralNet(game=self.game)

        # MCTS optimizado (n_simulations é fallback)
        self.mcts = MCTS(
            game=self.game,
            nnet=self.net,
            n_simulations=1000,  
            c_puct=1.2
        )

    def choose_move(self, state, time_budget_sec: float = 5.0):
        """
        Seleciona a melhor jogada usando MCTS
        com limite de tempo por jogada.
        """
        try:
            return self.mcts.search(state, time_budget_sec=time_budget_sec)
        except Exception as e:
            print("[ERRO] Aconteceu algo no MCTS:", e)
            print("[INFO] A jogar movimento aleatório de fallback.")

            legal = self.game.legal_moves(state)
            if not legal:
                return None
            return legal[0]
