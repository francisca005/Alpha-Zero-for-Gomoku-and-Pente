import json
import numpy as np

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import uuid

from player import Player  
from src.games.gomoku_pente import apply_move_gomoku, apply_move_pente
from src.games.rules import empty_state

app = Flask(__name__)
CORS(app)  

def make_json_safe(obj):
    """
    Converte objetos potencialmente marados (numpy, sets, etc.)
    em tipos básicos que o json sabe serializar.
    """
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple, set)):
        return [make_json_safe(v) for v in obj]

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, (np.bool_,)):
        return bool(obj)

    if isinstance(obj, (np.integer,)):
        return int(obj)

    if isinstance(obj, (np.floating,)):
        return float(obj)

    try:
        json.dumps(obj)
        return obj
    except TypeError:
        return str(obj)


# -------------------------------
#   Estrutura interna do jogo
# -------------------------------

class GameSession:
    def __init__(self, mode, rules, board_size, human_player=None):
        """
        mode: "human-vs-ai" ou "ai-vs-ai"
        rules: "gomoku" ou "pente"
        human_player: 1 ou 2 (apenas para human-vs-ai)
        """
        self.id = str(uuid.uuid4())
        self.mode = mode
        self.rules = rules
        self.board_size = board_size
        self.human_player = human_player  

        pente = (rules == "pente")
        self.state = empty_state(board_size, board_size, pente=pente)
        self.turn = 0
        self.last_move = None

        self.apply_move = apply_move_gomoku if rules == "gomoku" else apply_move_pente

        self.p1 = Player(rules, board_size)
        self.p2 = Player(rules, board_size)

    @property
    def current_player(self):
        return 1 if self.turn % 2 == 0 else 2

    def _make_ai_move(self):
        """Executa um movimento do AI que estiver de turno."""
        current = self.current_player
        player_obj = self.p1 if current == 1 else self.p2

        move = player_obj.play(
            self.state.board.tolist(),
            self.turn,
            self.last_move,
        )

        r, c = move
        if (
            not isinstance(move, tuple)
            or len(move) != 2
            or r < 0 or c < 0
            or r >= self.board_size or c >= self.board_size
            or self.state.board[r, c] != 0
        ):
            return None, {"error": f"Jogada inválida do AI: {move}"}

        self.state, info = self.apply_move(self.state, move)
        self.last_move = move
        self.turn += 1
        return move, info

    def to_dict(self, extra_info=None):
        extra_info = extra_info or {}
        safe_info = make_json_safe(extra_info)

        return {
            "gameId": self.id,
            "mode": self.mode,
            "rules": self.rules,
            "boardSize": self.board_size,
            "humanPlayer": self.human_player,
            "turn": self.turn,
            "currentPlayer": self.current_player,
            "lastMove": self.last_move,
            "board": self.state.board.tolist(),
            **safe_info,
        }


GAMES = {}


# -------------------------------
#         Endpoints API
# -------------------------------

@app.route("/api/new-game", methods=["POST"])
def new_game():
    data = request.get_json(force=True)
    mode = data.get("mode", "human-vs-ai")           # "human-vs-ai" ou "ai-vs-ai"
    rules = data.get("rules", "gomoku").lower()      # "gomoku" ou "pente"
    board_size = int(data.get("boardSize", 15))
    human_player = data.get("humanPlayer", 1)        # 1 ou 2 (apenas para human-vs-ai)

    session = GameSession(mode, rules, board_size, human_player if mode == "human-vs-ai" else None)
    GAMES[session.id] = session

    info = {"winner": None, "draw": False}

    if mode == "human-vs-ai" and session.current_player != human_player:
        _, info = session._make_ai_move()

    return jsonify(session.to_dict(extra_info=info))


@app.route("/api/human-move", methods=["POST"])
def human_move():
    data = request.get_json(force=True)
    game_id = data["gameId"]
    row = int(data["row"])
    col = int(data["col"])

    session = GAMES.get(game_id)
    if not session:
        return jsonify({"error": "Jogo não encontrado."}), 404

    if session.mode != "human-vs-ai":
        return jsonify({"error": "Este jogo não é human-vs-ai."}), 400

    if session.current_player != session.human_player:
        return jsonify({"error": "Não é o turno do humano."}), 400

    # Verifica se a jogada é válida
    if (
        row < 0 or col < 0
        or row >= session.board_size or col >= session.board_size
        or session.state.board[row, col] != 0
    ):
        return jsonify({"error": "Jogada inválida."}), 400

    # Aplica jogada do humano
    session.state, info = session.apply_move(session.state, (row, col))
    session.last_move = (row, col)
    session.turn += 1

    if info.get("winner") or info.get("draw"):
        return jsonify(session.to_dict(extra_info=info))

    ai_move, ai_info = session._make_ai_move()
    if ai_info is None:
        ai_info = {}
    merged_info = {**info, **ai_info}
    return jsonify(session.to_dict(extra_info=merged_info))


@app.route("/api/ai-step", methods=["POST"])
def ai_step():
    """Executa UMA jogada no modo AI vs AI (tipo 'próximo lance')."""
    data = request.get_json(force=True)
    game_id = data["gameId"]

    session = GAMES.get(game_id)
    if not session:
        return jsonify({"error": "Jogo não encontrado."}), 404

    if session.mode != "ai-vs-ai":
        return jsonify({"error": "Este jogo não é ai-vs-ai."}), 400

    move, info = session._make_ai_move()
    return jsonify(session.to_dict(extra_info=info or {}))

@app.route("/")
def home():
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
