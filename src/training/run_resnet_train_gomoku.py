import os
from src.adapters.game_adapters import GomokuGame 
from src.net.NeuralNetResNet import NeuralNetResNet
from src.training.selfplay import train_loop

# Configuração do jogo
game = GomokuGame(n=15)
ckpt = "alphazero_resnet_gomoku.pth.tar"


print(f"\n=== Treino RESNET — {game.name.upper()} ===")
# Inicialização da rede
nnet = NeuralNetResNet(game=game, n_channels=64) 
ckpt_path = f"checkpoints/{ckpt}"

# Carregamento de checkpoint, se existir
if os.path.exists(ckpt_path):
    try:
        nnet.load_checkpoint("checkpoints", ckpt)
        print(f"[INFO] Carregado: {ckpt}")
    except: print("[INFO] Novo treino.")
else: print("[INFO] Novo treino.")

# Loop principal de treino
train_loop(
    game, nnet,
    iters=30,
    games_per_iter=30,
    sim_per_move=400,
    epochs=10,
    ckpt_filename=ckpt  
)

# Guardar rede treinada
nnet.save_checkpoint("checkpoints", ckpt)
print("\n🔥 Concluído!")