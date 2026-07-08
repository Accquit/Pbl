import json
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def train():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, 'training_data.json')
    
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    texts = [item['text'] for item in data]
    labels = [item['intent'] for item in data]
    
    # Create a simple NLP pipeline
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1, 2))),
        ('clf', LogisticRegression(random_state=42, max_iter=1000))
    ])
    
    print(f"Training on {len(texts)} samples...")
    pipeline.fit(texts, labels)
    print("Training complete.")
    
    # Save model
    models_dir = os.path.join(os.path.dirname(base_dir), 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, 'intent_model.joblib')
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train()
