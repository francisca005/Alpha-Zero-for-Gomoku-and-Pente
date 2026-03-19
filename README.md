# Pink: Agente AlphaZero para Gomoku e Pente

## Visão Geral do Projeto

Este projeto implementa um agente de jogo completo, inspirado no **AlphaZero**, para dominar os jogos **Gomoku** e **Pente** num tabuleiro de 15*15. O agente, nomeado `Player`, é baseado numa arquitetura de **Rede Neural Residual (ResNet)** otimizada e no algoritmo **Monte Carlo Tree Search (MCTS)**.

O desenvolvimento focou-se em:
* **Representação Aprofundada:** A rede final utiliza uma entrada de **5 canais** para representar o estado do tabuleiro, incluindo as contagens de capturas, o que é crucial para o raciocínio tático no Pente.
* **MCTS Híbrido:** O MCTS integra um **módulo tático *hardcoded*** como *fallback* (implementado em `src/agents/rule_player.py`) para identificar e executar jogadas forçadas (como vitórias imediatas e bloqueios) em situações críticas.
* **Treino com Correção de Erros:** O ciclo de *self-play* é complementado pela incorporação de **cenários de derrotas** (definidos em `src/training/scenarios_data.py`) para acelerar a correção de erros táticos raros mas decisivos da rede neural.

## Instalação e Requisitos

O projeto requer Python e as dependências listadas no ficheiro `requirements.txt`.

1. **Criar (opcional) e activar um ambiente virtual**  
   Exemplo em Windows PowerShell, na pasta raiz do projecto:

   ```bash
   python -m venv venv
   .\venv\Scripts\Activate.ps1
    ````

2. **Instalar as dependências**

   Na pasta raiz do projecto (onde está o `requirements.txt`):

   ```bash
   pip install -r requirements.txt
   ```

Certifica-te também de que os ficheiros de pesos se encontram na pasta `checkpoints/`:

* `checkpoints/alphazero_resnet_gomoku.pth.tar`
* `checkpoints/alphazero_resnet_pente.pth.tar`

## Arquitetura e Organização do Código

* `src/games/` – **Motor de jogo**
  Lógica de regras (condições de vitória, empate, legalidade de jogadas, capturas em Pente).

* `src/adapters/` – **Adaptadores de jogo**
  Classes `GomokuGame` / `PenteGame`, que expõem uma interface unificada entre o motor de jogo, o MCTS e a rede neural.

* `src/net/` – **Rede Neural**
  Definição da arquitetura ResNet *policy-value* (`model_resnet.py`) e *wrapper* de treino/previsão (`NeuralNetResNet.py`).

* `src/agents/` – **Agentes**
  Implementações de jogadores, incluindo:

  * MCTS (`mcts.py`),
  * tácticas hardcoded (`rule_player.py`),
  * outros agentes auxiliares (por exemplo,`player_random.py` ).

* `src/training/` – **Pipeline AlphaZero**
  Scripts para o ciclo de *self-play*, *data augmentation* por simetrias e treino da rede (`selfplay.py`).

* `app.py` / `index.html` – **Interface Web**
  Servidor Flask (`app.py`) e interface em HTML/JS/CSS (`index.html`) para jogar via navegador (Narabe Web).

* `player.py` – **Agente principal**
  Agente AlphaZero utilizado tanto pelo servidor web como pelos scripts de *play* em linha de comandos, integrando MCTS, rede neural e tácticas `rule_player`.


## Visualização e Execução de Jogos

Existem duas formas principais de visualizar e interagir com o agente.

### 1. Interface Web (Navegador)

1. Iniciar o servidor Flask na pasta raiz do projeto:

   ```bash
   python app.py
   ```

2. Aceder no navegador ao endereço:

   ```text
   http://127.0.0.1:5000/
   ```

Na interface web é possível:

* escolher o modo de jogo (Humano vs AI ou AI vs AI),
* seleccionar o jogo (Gomoku ou Pente),
* escolher o lado do humano (preto ou branco),
* iniciar novas partidas e acompanhar o estado do tabuleiro em tempo real.


### 2. Linha de Comandos (Terminal)

Também é possível correr jogos directamente no terminal usando o script de *play*.

A partir da pasta raiz do projecto:

```bash
# Gomoku 15×15: Player vs Player (ambos AlphaZero)
python scripts/play.py player player gomoku 15

# Pente 15×15: Player vs Player (ambos AlphaZero)
python scripts/play.py player player pente 15
```

Outras combinações (por exemplo, `player` vs `player_random`) podem ser usadas alterando os argumentos do comando.
