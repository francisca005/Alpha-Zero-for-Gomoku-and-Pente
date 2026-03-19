import numpy as np
from collections import deque
from src.agents.mcts import MCTS
from src.games.rules import GameState

# ======================================================================
#                        DATA AUGMENTATION 
# ======================================================================
def get_symmetries(board, pi):
    """
    Gera 8 simetrias do estado: 4 rotações e espelhamento horizontal.
    
    Returns:
        Lista de tuplos (board_sym, pi_sym).
    """
    n = board.shape[0]
    pi_board = np.reshape(pi, (n, n))
    l = []

    for i in range(4): # rotações de 0º, 90º, 180º, 270º
        for flip in [False, True]:
            newB = np.rot90(board, i)
            newPi = np.rot90(pi_board, i)
            
            if flip:
                newB = np.fliplr(newB)
                newPi = np.fliplr(newPi)
            
            l.append((newB, newPi.ravel()))
    return l

# ======================================================================
#                       SELF-PLAY 
# ======================================================================

def play_one_game(game, nnet, sim_per_move=400, temperature_moves=10, start_board=None):
    """
    Executa um jogo completo via self-play com MCTS.
    
    Returns:
        Lista de tuplos (board, pi, value, captures).
    """
    mcts = MCTS(game, nnet, n_simulations=sim_per_move)
    D = []
    
    # Estado inicial: tabuleiro manual ou jogo novo
    if start_board is not None:
        c1 = np.sum(start_board == 1)
        c2 = np.sum(start_board == 2)
        player = 1 if c1 == c2 else 2
        
        dummy = game.start_state()
        captures = None
        if hasattr(dummy, 'captures') and dummy.captures is not None:
             captures = {1: 0, 2: 0}

        state = GameState(start_board.copy(), player, captures)
        move_count = c1 + c2
    else:
        state = game.start_state()
        move_count = 0

    # Loop principal do jogo
    while True:
        if start_board is not None:
            temp = 0.1 
        else:
            temp = 1.0 if move_count < temperature_moves else 0.0
            
        add_noise = (move_count < 3)

        pi = mcts.get_action_prob(state, temp=temp, add_root_noise=add_noise)

        # Guarda informação para treino
        current_captures = None
        if hasattr(state, 'captures') and state.captures:
             current_captures = dict(state.captures) 
        
        
        D.append((state.board.copy(), pi, state.player, current_captures))

        # Escolha da ação
        n = state.board.shape[0]
        action = np.random.choice(n * n, p=pi)
        r, c = divmod(action, n)

        state, info = game.apply_move(state, (r, c))
        move_count += 1

        # Fim do jogo: vitória, empate ou estagnação
        w = game.winner(state)
        if w is not None:
            z = 1 if w == 1 else -1
            break
        if game.is_draw(state):
            z = 0
            break
            
        if move_count > (n*n + 50):
            z = 0
            break

    # Construção do dataset final
    examples = []
    for (board, pi, p_to_move, captures) in D:
        value = z if p_to_move == 1 else -z

        sym = get_symmetries(board, pi)
        for s_board, s_pi in sym:
            examples.append((s_board, s_pi, value, captures))

    return examples

# ======================================================================
#                                 TREINO
# ======================================================================

def train_loop(
    game, nnet, iters=15, games_per_iter=20, sim_per_move=400,
    temperature_moves=10, epochs=5, batch_size=64, replay_size=20000,
    ckpt_filename="checkpoint.pth.tar"
):
    """
    Ciclo principal de treino AlphaZero:
    - gera jogos por self-play
    - acumula experiências num replay buffer
    - treina a rede
    - guarda checkpoints
    """
    replay = deque(maxlen=replay_size)
    
    try:
        gname = game.name 
    except:
        gname = "JOGO"

    print("\n=====================================================")
    print(f"   Início do treino AlphaZero — {gname} ({game.n}x{game.n})")
    print("=====================================================\n")

    for it in range(1, iters + 1):
        print(f"\n Iteração {it}/{iters}: Gerar self-play...")

        for g in range(games_per_iter):
            print(f"   • Jogo {g+1}/{games_per_iter}")
            episode_data = play_one_game(game, nnet, sim_per_move, temperature_moves)
            replay.extend(episode_data)

        print(f"\n Iteração {it} — Treinando rede (Total: {len(replay)})...")
        
        # O nnet.train agora vai receber a lista com 4 elementos e funcionar
        nnet.train(list(replay), batch_size=batch_size, epochs=epochs)
        
        nnet.save_checkpoint("checkpoints", ckpt_filename)
        print(f"   • Checkpoint salvo: {ckpt_filename}")
        print(f" Iteração {it} concluída!\n")

