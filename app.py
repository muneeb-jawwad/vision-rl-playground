import os

from flask import Flask, jsonify, request, send_from_directory

from rl_engine import registry, vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="")


@app.get("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/api/meta")
def api_meta():
    return jsonify(registry.meta())


@app.post("/api/detect-obstacles")
def api_detect_obstacles():
    payload = request.get_json(silent=True) or {}
    image = payload.get("image")
    rows = payload.get("rows", 5)
    cols = payload.get("cols", 5)
    conf = payload.get("conf", 0.25)
    if not image:
        return jsonify({"ok": False, "error": "image is required"}), 400
    try:
        data = vision.detect_obstacles(image, rows=rows, cols=cols, conf=conf)
        return jsonify({"ok": True, "result": data})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Obstacle detection failed: {exc}"}), 500


@app.post("/api/run")
def api_run():
    payload = request.get_json(silent=True) or {}
    algorithm = payload.get("algorithm")
    environment = payload.get("environment")
    params = payload.get("params") or {}
    env_config = payload.get("env_config") or None
    if not algorithm or not environment:
        return jsonify({"ok": False, "error": "algorithm and environment are required"}), 400
    try:
        result = registry.run(algorithm, environment, params, env_config=env_config)
        return jsonify({"ok": True, "result": result})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Training failed: {exc}"}), 500


@app.get("/api/health")
def api_health():
    return jsonify({"ok": True, "service": "rl-playground"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"RL Playground running at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
