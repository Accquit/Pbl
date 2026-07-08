import os
import joblib

class IntentClassifier:
    def __init__(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(os.path.dirname(base_dir), 'models', 'intent_model.joblib')
        
        self.model = None
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
            
    def predict_intent(self, text):
        """
        Takes user query text and returns (intent_label, confidence_score)
        """
        if not self.model:
            return ("general_greeting", 1.0) # Fallback if model not trained
            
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
