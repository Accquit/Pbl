@echo off
set PYTHONPATH=%~dp0\lib
python -m pip install -t .\lib flask flask-cors scikit-learn spacy google-generativeai python-dotenv joblib
python app.py
pause
