import numpy as np
from collections import deque

from src.adapters.game_adapters import GomokuGame
from src.net.NeuralNetResNet import NeuralNetResNet
from src.training.selfplay import play_one_game

try:
    from scenarios_data import get_real_mistakes
except ImportError:
    print("Erro: Corre primeiro o extract_mistakes.py para gerar o scenarios_data.py!")
    exit()


def run_recovery_training_gomoku():
    print("\n=== TREINO DE RECUPERAÇÃO – GOMOKU (HARD CASES) ===")

    all_scenarios = get_real_mistakes()
    scenarios = [s for s in all_scenarios if s.get("game") == "gomoku"]

    if not scenarios:
        print("Nenhum cenário de Gomoku encontrado em scenarios_data.py.")
        return

    print(f"Encontrados {len(scenarios)} cenários de derrota em GOMOKU.")

    game = GomokuGame(15)
    net = NeuralNetResNet(game, n_channels=64)

    try:
        net.load_checkpoint("checkpoints", "alphazero_resnet_gomoku.pth.tar")
        print("[INFO] Gomoku Net carregada de checkpoints/alphazero_resnet_gomoku.pth.tar")
    except Exception as e:
        print(f"[AVISO] Não foi possível carregar checkpoint existente de Gomoku: {e}")
        print("        Vai treinar a partir de pesos iniciais.")

    replay_buffer = deque(maxlen=20000)

    for epoch in range(5):
        print(f"\n--- Época de Correção GOMOKU {epoch+1}/5 ---")

        for i, scen in enumerate(scenarios):
            print(f" > [GOMOKU] A resolver Erro {i+1}/{len(scenarios)}...")
            board = scen["board"]

            for _ in range(20):
                data = play_one_game(
                    game,
                    net,
                    sim_per_move=600,
                    temperature_moves=0,
                    start_board=board,
                )
                replay_buffer.extend(data)

        if len(replay_buffer) == 0:
            print("   [GOMOKU] Sem dados no replay buffer, a saltar treino.")
            continue

        print(f"   [GOMOKU] A treinar com {len(replay_buffer)} exemplos específicos...")
        net.train(list(replay_buffer), epochs=3)
        net.save_checkpoint("checkpoints", "alphazero_resnet_gomoku.pth.tar")
        print("   [GOMOKU] Checkpoint atualizado.")

    print("\nTreino de Recuperação GOMOKU concluído!")


if __name__ == "__main__":
    run_recovery_training_gomoku()
