from flask import Flask, request, jsonify
from flask_cors import CORS

from nlp.intent_classifier import get_intent
from nlp.entity_extractor import extract_entities
from ai.response_generator import generate_tour_response

app = Flask(__name__)
CORS(app)

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy"}), 200

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
        message = data.get('message', '')
        
        # 1. Intent Detection
        intent, confidence = get_intent(message)
        
        # 2. Entity Extraction
        entities = extract_entities(message)
        
        # 3. AI Generation
        response_text = generate_tour_response(intent, entities, message)
        
        return jsonify({
            "response": response_text,
            "intent": intent,
            "entities": entities,
            "confidence": confidence
        })
    except Exception as e:
        print(f"CRITICAL ERROR in /api/chat: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
