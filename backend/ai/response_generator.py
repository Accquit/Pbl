import os
import google.generativeai as genai
from dotenv import load_dotenv

def generate_tour_response(intent, entities, raw_message):
    """
    Generates a contextual travel response using Gemini based on NLP inputs.
    """
    # Use absolute path for .env to avoid CWD issues
    current_file_path = os.path.abspath(__file__)
    ai_dir = os.path.dirname(current_file_path)
    backend_dir = os.path.dirname(ai_dir)
    env_path = os.path.join(backend_dir, ".env")
    
    load_dotenv(dotenv_path=env_path, override=True)
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key or api_key == "your_google_gemini_api_key_here":
        return "**Error**: Gemini API Key is missing. Please add it to the backend/.env file."

    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-flash-latest')
    except Exception as e:
        print(f"Gemini Configuration Error: {e}")
        return f"Gemini API configuration failed: {e}"
    
    # Construct base prompt
    system_instruction = (
        "You are TourAI, an expert, enthusiastic travel planner. "
        "Your goal is to provide personalized, dynamic travel itineraries, suggestions, and advice."
    )
    
    # Analyze missing entities to ask clarifying questions
    if intent == "plan_trip" and not entities.get("location"):
        return "I'd love to help you plan your trip! Where exactly would you like to go?"
    if intent == "plan_trip" and not entities.get("duration"):
        loc = entities.get('location')
        return f"A trip to {loc} sounds amazing! How many days are you planning to stay?"

    # Context string
    context_parts = []
    if entities.get("location"): context_parts.append(f"Location: {entities.get('location')}")
    if entities.get("duration"): context_parts.append(f"Duration: {entities.get('duration')}")
    if entities.get("budget"): context_parts.append(f"Budget: {entities.get('budget')}")
    if entities.get("style"): context_parts.append(f"Travel Style: {entities.get('style')}")
    
    context_str = "\n".join(context_parts) if context_parts else "None detected."

    prompt = f"""
{system_instruction}

User intent classification: {intent}
Extracted facts from user message:
{context_str}

User's exact message: "{raw_message}"

Based on the intent and extracted facts, provide a highly personalized, well-formatted response.
If they are planning a trip with a location and duration, generate a day-by-day itinerary.
Use Markdown formatting (bullet points, bold text for headings). DONT use any headers higher than H3 (###).
Keep the tone helpful and professional but exciting.
"""

    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        print(f"Gemini API Error: {e}")
        error_msg = str(e)
        if "429" in error_msg or "quota" in error_msg.lower() or "exhausted" in error_msg.lower():
            loc = entities.get("location", "your destination")
            dur = entities.get("duration", "a few days")
            budget_str = f" fitting your {entities['budget']} budget" if entities.get("budget") else ""
            
            mock_resp = f"""*(Note: Live AI generation is currently unavailable due to API quota limits. Showing a simulated response for demonstration.)*

I'd love to help you plan that trip! Here is a wonderful itinerary for **{dur}** in **{loc}**{budget_str}:

### Day 1: Arrival & Orientation
* **Morning**: Arrive, check into your accommodation, and get settled. 
* **Afternoon**: Take a walking tour of the local neighborhoods to get your bearings.
* **Evening**: Enjoy a welcome dinner featuring traditional local cuisine.

### Day 2: The Classics
* **Morning**: Visit the most famous landmarks and historical sites.
* **Afternoon**: Explore a prominent museum or cultural center.
* **Evening**: Relax at a popular local café or lounge.

### Day 3: Hidden Gems
* **Morning**: Venture off the beaten path to a lesser-known but gorgeous area.
* **Afternoon**: Enjoy some shopping at local artisan markets.
* **Evening**: Scenic sunset viewing followed by a special farewell dinner.

Let me know if you would like me to adjust any of these plans!"""
            return mock_resp
            
        return f"Sorry, my AI engine is currently unavailable. Error: {str(e)[:200]}"

if __name__ == "__main__":
    test_entities = {"location": "Rome", "duration": "3 days", "budget": "1500 USD", "style": "cultural"}
    print(generate_tour_response("plan_trip", test_entities, "Plan a 3 day cultural trip to Rome for 1500 USD."))
