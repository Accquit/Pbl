import google.generativeai as genai
from ai.gemini_config import configure_gemini

configure_gemini()

for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(m.name)
