import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    """Bloco convolucional simples: Conv2D → BatchNorm → ReLU."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, s):
        return F.relu(self.bn(self.conv(s)))

class ResBlock(nn.Module):
    """Bloco residual padrão: duas convoluções + ligação residual."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, s):
        residual = s
        out = F.relu(self.bn1(self.conv1(s)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)

class AlphaZeroResNet(nn.Module):
    """
    Arquitetura ResNet para AlphaZero.
    Inclui:
    - bloco de entrada com 5 canais
    - torre residual
    - policy head
    - value head
    """
    def __init__(self, board_size=15, n_channels=64, n_res_blocks=4):
        super().__init__()
        
        # Input: 5 canais (my stones, opponent stones, empty, my captures, opp captures)
        self.conv_input = ConvBlock(5, n_channels) # <-- VALOR ALTERADO DE 3 PARA 5
        
        # Torre Residual
        self.res_blocks = nn.ModuleList([ResBlock(n_channels, n_channels) for _ in range(n_res_blocks)])
        
        # Policy Head
        self.policy_conv = nn.Conv2d(n_channels, 2, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * board_size * board_size, board_size * board_size)

        # Value Head
        self.value_conv = nn.Conv2d(n_channels, 1, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(board_size * board_size, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, s):
        # Torre inicial + residual
        s = self.conv_input(s)
        for block in self.res_blocks:
            s = block(s)

        # Policy
        p = F.relu(self.policy_bn(self.policy_conv(s)))
        p = p.view(p.size(0), -1)
        p = F.log_softmax(self.policy_fc(p), dim=1) 

        # Value
        v = F.relu(self.value_bn(self.value_conv(s)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v))

        return torch.exp(p), v