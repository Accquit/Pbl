import os
from glob import glob
import joblib

class IntentClassifier:
    def __init__(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        backend_dir = os.path.dirname(base_dir)
        models_dir = os.path.join(backend_dir, 'models')
        configured_path = os.getenv('TOURAI_INTENT_MODEL_PATH')

        if configured_path:
            model_path = configured_path
            if not os.path.isabs(model_path):
                model_path = os.path.join(backend_dir, model_path)
        else:
            # Prefer a reproducibly trained, versioned model while retaining the
            # original artifact as a fallback until users remove it themselves.
            candidates = glob(os.path.join(models_dir, 'intent_model_reproducible_*.joblib'))
            model_path = max(candidates, key=os.path.getmtime) if candidates else os.path.join(models_dir, 'intent_model.joblib')

        self.model = None
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
            
    def predict_intent(self, text):
        """
        Takes user query text and returns (intent_label, confidence_score)
        """
        if not isinstance(text, str) or not text.strip():
            return ("unknown", 0.0)
        if self.model is None:
            return ("unknown", 0.0)
            
        # Predict class
        intent = self.model.predict([text])[0]
        
        # Predict confidence (probability)
        probs = self.model.predict_proba([text])[0]
        confidence = max(probs)
        
        # If low confidence, fallback to general
        if confidence < 0.3:
            return ("unknown", confidence)
            
        return (intent, round(float(confidence), 3))

# Singleton instance
_classifier = None

def get_intent(text):
    global _classifier
    if _classifier is None:
        _classifier = IntentClassifier()
    return _classifier.predict_intent(text)
