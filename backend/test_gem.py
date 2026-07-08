import os, google.generativeai as genai
genai.configure(api_key="AIzaSyBBXqQPWkPbV09FD0LM-MtSibEL71LlwTE")
m=genai.GenerativeModel('gemini-1.5-flash')
try:
    print(m.generate_content('hi').text[:20])
except Exception as e:
    print(f"Error 1.5: {e}")
m2=genai.GenerativeModel('gemini-2.5-flash')
try:
    print(m2.generate_content('hi').text[:20])
except Exception as e:
    print(f"Error 2.5: {e}")
