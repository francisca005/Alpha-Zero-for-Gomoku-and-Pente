import math
import time
import numpy as np
from collections import defaultdict
from typing import Tuple, Dict, Any


StateKey = Tuple[bytes, int, Tuple[int, int]] 

class MCTS:
    """
    Implementação do Monte Carlo Tree Search com PUCT,
    suporte a jogabilidade AlphaZero e compatível com Pente/Gomoku.
    """
    def __init__(self, game, nnet, c_puct=1.2, n_simulations=200,
                 dirichlet_alpha=0.03, epsilon=0.25):
        self.game = game
        self.nnet = nnet
        self.c_puct = c_puct
        self.n_sim = n_simulations 
        self.dirichlet_alpha = dirichlet_alpha
        self.epsilon = epsilon

        # Estatísticas MCTS:
        self.Nsa: Dict[Tuple[StateKey, int], int] = defaultdict(int)
        self.Ns: Dict[StateKey, int] = defaultdict(int)
        self.Wsa: Dict[Tuple[StateKey, int], float] = defaultdict(float)
        self.Qsa: Dict[Tuple[StateKey, int], float] = defaultdict(float)
        self.Ps: Dict[StateKey, np.ndarray] = {}

    # ==================================================================
    #                           UTILIDADES
    # ==================================================================

    def _key(self, state) -> StateKey:
        """
        Gera uma chave única para o estado,
        incluindo capturas no caso do Pente.
        """
        caps = (0,0)
        if hasattr(state, 'captures') and state.captures:
            caps = (state.captures.get(1, 0), state.captures.get(2, 0))
            
        return (state.board.tobytes(), state.player, caps)
    
    # ==================================================================
    #                       DISTRIBUIÇÃO DE AÇÕES
    # ==================================================================
    def get_action_prob(self, state, temp=1.0, add_root_noise=True, time_limit=4.5):
        """
        Executa MCTS por limite de tempo e retorna distribuição de ações.
        """
        s = self._key(state)
        
        start_time = time.time()
        sim_count = 0
        
        while time.time() - start_time < time_limit:
            self._search(state)
            sim_count += 1
            if sim_count > 20000: 
                break
        
        if sim_count == 0:
            self._search(state)

        n = state.board.shape[0]
        legal = self.game.legal_moves(state)
        counts = np.zeros(n*n, dtype=np.float32)

        for (r, c) in legal:
            a = r*n + c
            counts[a] = self.Nsa.get((s, a), 0)

        # Determinístico para temp = 0
        if temp == 0:
            best = np.argmax(counts)
            probs = np.zeros(n*n, dtype=np.float32)
            probs[best] = 1
            return probs

        # Suavização para treino
        counts = counts ** (1.0 / temp)
        total = counts.sum()
        
        if total == 0:
            counts = np.ones_like(counts)
            total = counts.sum()
            
        probs = counts / total

        # Ruído Dirichlet na raiz
        if add_root_noise:
            legal_idx = [r*n + c for (r,c) in legal]
            if legal_idx:
                noise = np.random.dirichlet([self.dirichlet_alpha] * len(legal_idx))
                
                noise_probs = np.zeros_like(probs)
                noise_probs[legal_idx] = noise

                probs = (1 - self.epsilon) * probs + self.epsilon * noise_probs

        return probs
    # ==================================================================
    #                             MCTS
    # ==================================================================

    def _search(self, state):
        s = self._key(state)

        # Estado terminal
        w = self.game.winner(state)
        if w is not None:
            return 1 if w == state.player else -1
        if self.game.is_draw(state):
            return 0

        # Expansão
        if s not in self.Ps:
            legal = self.game.legal_moves(state)
            pi, v = self.nnet.predict(state, legal) 
            self.Ps[s] = pi
            self.Ns[s] = 0
            return v

        # Seleção
        ns_val = self.Ns[s]
        sqrt_ns = math.sqrt(ns_val + 1e-8) 
        
        legal = self.game.legal_moves(state)
        n = state.board.shape[0]
        
        best_score = -1e9
        best_a = -1

        for (r, c) in legal:
            a = r*n + c
            
            q = self.Qsa.get((s, a), 0.0)
            nsa = self.Nsa.get((s, a), 0)
            
            u = self.c_puct * self.Ps[s][a] * sqrt_ns / (1 + nsa)
            score = q + u 

            if score > best_score:
                best_score = score
                best_a = a

        if best_a == -1: 
             return 0

        # Simulação (Recursão)
        r, c = divmod(best_a, n)
        next_state, _ = self.game.apply_move(state, (r, c))
        v = -self._search(next_state)

        # Backpropagation
        self.Wsa[(s, best_a)] = self.Wsa.get((s, best_a), 0.0) + v
        self.Nsa[(s, best_a)] += 1
        self.Ns[s] += 1
        self.Qsa[(s, best_a)] = self.Wsa[(s, best_a)] / self.Nsa[(s, best_a)]

        return v