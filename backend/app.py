import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
BUNDLED_LIB = BACKEND_DIR / "lib"
if BUNDLED_LIB.is_dir():
    sys.path.insert(0, str(BUNDLED_LIB))

from flask import Flask, request, jsonify
from flask_cors import CORS

from nlp.intent_classifier import get_intent
from nlp.entity_extractor import extract_entities
from ai.response_generator import generate_tour_response_result

app = Flask(__name__)
configured_origins = os.getenv("TOURAI_ALLOWED_ORIGINS", "")
allowed_origins = [origin.strip() for origin in configured_origins.split(",") if origin.strip()]
if not allowed_origins:
    allowed_origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
CORS(app, resources={r"/api/*": {"origins": allowed_origins}})

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy"}), 200

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Send a JSON object with a message field."}), 400

        message = data.get("message")
        if not isinstance(message, str) or not message.strip():
            return jsonify({"error": "Message must be a non-empty string."}), 400
        message = message.strip()
        if len(message) > 4000:
            return jsonify({"error": "Message is too long. Please keep it under 4,000 characters."}), 400

        # 1. Intent Detection
        intent, confidence = get_intent(message)

        # 2. Entity Extraction
        entities = extract_entities(message)

        # 3. Response generation with explicit live/fallback provenance
        generated = generate_tour_response_result(intent, entities, message)

        return jsonify({
            "response": generated["text"],
            "generation": generated["generation"],
            "intent": intent,
            "entities": entities,
            "confidence": confidence
        })
    except Exception:
        app.logger.exception("Unhandled error while processing /api/chat")
        return jsonify({"error": "TourAI could not process the request. Please try again."}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
