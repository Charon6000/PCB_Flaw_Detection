import base64
import io
import logging
import os

from flask import Flask, jsonify, request
from flask_cors import CORS

import config
import registry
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
    log.info("Default model loaded: %s", registry.default_model_id())


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": f"file too large (max {config.MAX_UPLOAD_MB} MB)"}), 413


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/models")
def models():
    """Lista modeli do wyboru w interfejsie."""
    return jsonify({
        "default": registry.default_model_id(),
        "models": [
            {"id": m.id, "name": m.name, "description": m.description, "available": m.available}
            for m in registry.list_models()
        ],
    })


@app.post("/")
def upload_data():
    file = request.files.get("files")
    if not file or not file.filename:
        return jsonify({"error": "no file uploaded"}), 400

    filename = os.path.basename(file.filename)
    if os.path.splitext(filename)[1].lower() not in config.ALLOWED_EXTENSIONS:
        return jsonify({"error": "unsupported file type (use .jpg, .jpeg or .png)"}), 415

    try:
        model_id = registry.get_model_info(request.args.get("model")).id
    except registry.UnknownModelError:
        return jsonify({"error": f"unknown model: {request.args.get('model')}"}), 400

    with_gradcam = request.args.get("gradcam", "1").lower() not in ("0", "false", "no")
    overlay = None
    try:
        classifier = get_classifier(model_id)
        if with_gradcam:
            probs, overlay = classifier.predict_with_gradcam(file.read())
        else:
            probs = classifier.predict(file.read())
    except registry.ModelFileMissingError as exc:
        return jsonify({"error": str(exc)}), 404
    except InvalidImageError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception:
        log.exception("Prediction failed for %s", filename)
        return jsonify({"error": "prediction failed"}), 500

    result = {"file_name": filename, "model": model_id}
    for label, key in config.RESPONSE_KEYS.items():
        result[key] = round(probs.get(label, 0.0), 2)
    if overlay is not None:
        buf = io.BytesIO()
        overlay.save(buf, format="JPEG", quality=85)
        result["gradcam"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        result["gradcam_class"] = config.RESPONSE_KEYS[max(probs, key=probs.get)]
    return jsonify(result)
