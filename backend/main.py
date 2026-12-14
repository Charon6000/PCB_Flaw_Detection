import base64
import io
import logging
import os

from flask import Flask, jsonify, request
from flask_cors import CORS

import config
from classifier import InvalidImageError, get_classifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
CORS(app, origins=config.CORS_ORIGINS)

# Model ładujemy raz przy starcie, a nie przy każdym żądaniu.
# Ustaw PCB_PRELOAD_MODEL=0, aby pominąć (np. w testach).
if os.environ.get("PCB_PRELOAD_MODEL", "1") == "1":
    get_classifier()
    log.info("Model loaded from %s", config.MODEL_PATH)


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": f"file too large (max {config.MAX_UPLOAD_MB} MB)"}), 413


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/")
def upload_data():
    file = request.files.get("files")
    if not file or not file.filename:
        return jsonify({"error": "no file uploaded"}), 400

    filename = os.path.basename(file.filename)
    if os.path.splitext(filename)[1].lower() not in config.ALLOWED_EXTENSIONS:
        return jsonify({"error": "unsupported file type (use .jpg, .jpeg or .png)"}), 415

    with_gradcam = request.args.get("gradcam", "1").lower() not in ("0", "false", "no")
    overlay = None
    try:
        if with_gradcam:
            probs, overlay = get_classifier().predict_with_gradcam(file.read())
        else:
            probs = get_classifier().predict(file.read())
    except InvalidImageError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception:
        log.exception("Prediction failed for %s", filename)
        return jsonify({"error": "prediction failed"}), 500

    result = {"file_name": filename}
    for label, key in config.RESPONSE_KEYS.items():
        result[key] = round(probs.get(label, 0.0), 2)
    if overlay is not None:
        buf = io.BytesIO()
        overlay.save(buf, format="JPEG", quality=85)
        result["gradcam"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        result["gradcam_class"] = config.RESPONSE_KEYS[max(probs, key=probs.get)]
    return jsonify(result)
