import google.generativeai as genai
genai.configure(api_key="AIzaSyBBXqQPWkPbV09FD0LM-MtSibEL71LlwTE")
for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(m.name)
