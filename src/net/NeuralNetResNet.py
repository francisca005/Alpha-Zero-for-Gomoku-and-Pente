import os
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from torch import optim
from src.net.model_resnet import AlphaZeroResNet 

class NeuralNetResNet:
    """
    Classe wrapper da arquitetura AlphaZero baseada em ResNet.
    Responsável pela codificação do tabuleiro, gestão do dispositivo
    (CPU/GPU) e execução das operações essenciais da rede: treino, 
    previsão e persistência em disco.
    """
    def __init__(self, game=None, board_size=15, lr=1e-3, n_channels=64): 
        """
        Inicializa a rede, definindo o dispositivo, parâmetros estruturais
        e otimizador.
        
        Args:
            game: objeto do jogo para leitura dinâmica do tamanho do tabuleiro.
            board_size: dimensão do tabuleiro (default: 15).
            lr: taxa de aprendizagem do otimizador.
            n_channels: número de canais internos da ResNet.
        """

        # Seleção automática de GPU/CPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[INFO] Device usado para NN: {self.device}")
        
        board_size = game.n if game else board_size
        self.board_size = board_size

        # Inicialização da ResNet (entrada de 5 canais)
        self.nnet = AlphaZeroResNet(board_size=board_size, n_channels=n_channels).to(self.device)

        # Utilização de meia precisão em GPU
        if self.device.type == "cuda":
            self.nnet.half()

        # Definição do otimizador (Adam)
        self.optimizer = optim.Adam(
            self.nnet.parameters(), 
            lr=lr,
            weight_decay=1e-4 # regularização L2
        )

        # Cache para previsões repetidas em estados idênticos
        self.pred_cache = {}

    def encode_board(self, board, captures=None):
        """
        Codifica o tabuleiro para o formato esperado pela rede: (5, N, N).

        Canais:
        0 - Peças do jogador atual
        1 - Peças do adversário
        2 - Casas vazias
        3 - Contagem de capturas do jogador atual
        4 - Contagem de capturas do adversário
        
        Args:
            board: matriz NxN contendo {0,1,2}.
            captures: dicionário opcional com capturas por jogador.

        Returns:
            Tensor numpy de shape (5, N, N).
        """
        # Determinação do jogador atual com base no número de peças
        count1 = np.sum(board == 1)
        count2 = np.sum(board == 2)
        
        current_player = 1 if count1 == count2 else 2
        opponent = 2 if current_player == 1 else 1

        # Codificação dos 3 canais base
        my_stones = (board == current_player).astype(np.float32)
        opp_stones = (board == opponent).astype(np.float32)
        empty_spots = (board == 0).astype(np.float32)

        # Valores de captura (compatível com Pente e Gomoku)
        if captures and isinstance(captures, dict):
            my_captures_count = captures.get(current_player, 0)
            opp_captures_count = captures.get(opponent, 0)
        else:
            my_captures_count = 0 
            opp_captures_count = 0

        # Canais de informação constante (broadcast)
        my_captures_channel = np.ones_like(my_stones) * my_captures_count
        opp_captures_channel = np.ones_like(my_stones) * opp_captures_count


        return np.stack([
            my_stones, 
            opp_stones, 
            empty_spots, 
            my_captures_channel,      
            opp_captures_channel      
        ])

    def train(self, examples, batch_size=64, epochs=5):
        """
        Treina a rede neural utilizando batches de experiências (self-play).
        
        Args:
            examples: lista de tuplos (board, pi, v, captures).
            batch_size: tamanho do batch para SGD.
            epochs: número de épocas de treino.
        """
        # Separação explícita dos elementos fornecidos pelo MCTS
        boards, pis, vs, captures = zip(*examples)

        # Codificação dos tabuleiros para 5 canais
        encoded_boards = [self.encode_board(b, c) for b, c in zip(boards, captures)]
        boards = np.array(encoded_boards, dtype=np.float32)
        
        pis = np.array(pis, dtype=np.float32)
        vs = np.array(vs, dtype=np.float32)

        # Conversão para tensores PyTorch
        boards = torch.from_numpy(boards) 
        target_pis = torch.from_numpy(pis)
        target_vs = torch.from_numpy(vs).unsqueeze(1)

        dataset = TensorDataset(boards, target_pis, target_vs)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.nnet.train()
        for epoch in range(epochs):
            total = 0
            for b, tpi, tv in dataloader:
                # Envio para GPU/CPU
                b = b.to(self.device)
                tpi = tpi.to(self.device)
                tv = tv.to(self.device)

                if self.device.type == "cuda":
                    b = b.half()

                self.optimizer.zero_grad()
                
                # Forward Pass
                out_pi, out_v = self.nnet(b)

                # Loss de política (cross-entropy negativa)
                loss_p = -(tpi * torch.log(out_pi + 1e-8)).sum(dim=1).mean()

                # Loss de valor (MSE)
                loss_v = F.mse_loss(out_v, tv)
                loss = loss_p + loss_v

                loss.backward()
                self.optimizer.step()
                total += loss.item()

            print(f"Epoch {epoch+1}/{epochs} — Loss: {total:.4f}")

        self.nnet.eval()

    
    def predict(self, state, legal_moves=None):
        """
        Realiza a previsão (pi, v) para um único estado de jogo.

        Args:
            state: objeto contendo o tabuleiro e as capturas.
            legal_moves: lista opcional de movimentos válidos.

        Returns:
            pi: distribuição de probabilidades sobre ações.
            v: valor escalar do estado.
        """

        # Cache por estado codificado como bytes
        board = state.board
        
        key = board.tobytes() 
        if key in self.pred_cache:
            return self.pred_cache[key]

        self.nnet.eval()
        
        # Codificação para tensores
        encoded_board = self.encode_board(board, state.captures)
        
        bt = torch.FloatTensor(encoded_board).unsqueeze(0).to(self.device)

        if self.device.type == "cuda":
            bt = bt.half()

        with torch.no_grad():
            pi, v = self.nnet(bt)

        pi = pi.squeeze(0).cpu().numpy()
        v = float(v.item())

        # Criação da máscara de movimentos legais
        n = board.shape[0]
        if legal_moves is None:
            legal_moves = list(zip(*np.where(board == 0)))

        mask = np.zeros(n*n, dtype=np.float32)
        for (r,c) in legal_moves:
            mask[r*n + c] = 1

        # Aplicação da máscara e normalização
        pi = pi * mask
        s = pi.sum()

        if s == 0:
            pi = mask / (mask.sum() + 1e-8)
        else:
            pi /= s

        self.pred_cache[key] = (pi, v)
        return pi, v

    def save_checkpoint(self, folder="checkpoints", filename="checkpoint.pth.tar"):
        """
        Guarda o estado da rede no disco.
        Args:
            folder: diretório de destino.
            filename: nome do ficheiro.
        """
        os.makedirs(folder, exist_ok=True)
        torch.save({'state_dict': self.nnet.state_dict()}, f"{folder}/{filename}")

    def load_checkpoint(self, folder="checkpoints", filename="checkpoint.pth.tar"):
        """
        Carrega um estado previamente guardado.
        """
        cp = torch.load(f"{folder}/{filename}", map_location=self.device)
        self.nnet.load_state_dict(cp['state_dict'])
        self.nnet.eval()