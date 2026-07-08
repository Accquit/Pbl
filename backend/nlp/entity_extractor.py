import spacy
import re
import subprocess
import sys

# Global NLP model
_nlp = None

def load_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading spaCy en_core_web_sm model...")
            subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
            _nlp = spacy.load("en_core_web_sm")
    return _nlp

def extract_entities(text):
    """
    Extracts structured entities from text: location, duration, budget, style.
    Returns a dictionary.
    """
    nlp = load_nlp()
    doc = nlp(text)
    
    entities = {
        "location": None,
        "duration": None,
        "budget": None,
        "style": None
    }
    
    # 1. Location extraction (GPE = geopolitical entity, LOC = location)
    locations = [ent.text for ent in doc.ents if ent.label_ in ['GPE', 'LOC']]
    if locations:
        entities["location"] = locations[0]
        
    # 2. Duration extraction (Regex fallback + spaCy DATE)
    duration_match = re.search(r'(\d+)\s*(days?|nights?|weeks?|months?)', text, re.IGNORECASE)
    if duration_match:
        entities["duration"] = duration_match.group(0)
    else:
        # Fallback to spaCy dates
        dates = [ent.text for ent in doc.ents if ent.label_ == 'DATE']
        for date in dates:
            if "day" in date.lower() or "week" in date.lower() or "month" in date.lower():
                entities["duration"] = date
                break

    # 3. Budget extraction (Regex + spaCy MONEY)
    budget_match = re.search(r'(\d+[\d,]*)\s*(USD|INR|EUR|rupees|dollars|\$|₹)', text, re.IGNORECASE)
    if budget_match:
        entities["budget"] = budget_match.group(0)
    else:
        moneys = [ent.text for ent in doc.ents if ent.label_ == 'MONEY']
        if moneys:
            entities["budget"] = moneys[0]
            
    # 4. Style keyword matching
    text_lower = text.lower()
    styles = ["adventure", "relaxation", "cultural", "luxury", "budget", "romantic", "family"]
    for style in styles:
        if style in text_lower:
            entities["style"] = style
            break
            
    # Clean up none values
    return {k: v for k, v in entities.items() if v is not None}

if __name__ == "__main__":
    # Test
    sample = "Plan a 5 day trip to Tokyo on a 2000 USD budget. I want an adventure."
    print(f"Entities: {extract_entities(sample)}")
