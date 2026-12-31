import os, google.generativeai as genai
from ai.gemini_config import configure_gemini
configure_gemini()
models = ['gemini-flash-latest', 'gemini-pro-latest', 'gemini-2.0-flash', 'gemini-1.5-flash', 'gemini-2.0-flash-lite']
for mn in models:
    try:
        m=genai.GenerativeModel(mn)
        print(f"Testing {mn}....")
        print(m.generate_content('hi').text[:20])
    except Exception as e:
        print(f"Error {mn}: {e}")
