import os, google.generativeai as genai
genai.configure(api_key="AIzaSyBBXqQPWkPbV09FD0LM-MtSibEL71LlwTE")
models = ['gemini-flash-latest', 'gemini-pro-latest', 'gemini-2.0-flash', 'gemini-1.5-flash', 'gemini-2.0-flash-lite']
for mn in models:
    try:
        m=genai.GenerativeModel(mn)
        print(f"Testing {mn}....")
        print(m.generate_content('hi').text[:20])
    except Exception as e:
        print(f"Error {mn}: {e}")
