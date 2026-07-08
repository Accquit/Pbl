import os
import sys
import subprocess

# THE KEY - UPDATED WITH NEW VALID KEY
OS_API_KEY = "AIzaSyBBXqQPWkPbV09FD0LM-MtSibEL71LlwTE"
os.environ["GEMINI_API_KEY"] = OS_API_KEY

base_dir = os.path.dirname(os.path.abspath(__file__))
lib_dir = os.path.join(base_dir, "lib")
temp_dir = os.path.join(os.path.dirname(base_dir), "temp_pip_dl")
log_file = os.path.join(os.path.dirname(base_dir), "backend_log.txt")

# Force no user install to avoid Windows pip conflicts
os.environ["PIP_USER"] = "0"

# Fix "Errno 28 No space left on device" - Reverting to C: since we cleared space
# os.environ["TEMP"] = temp_dir
# os.environ["TMP"] = temp_dir
# os.environ["TMPDIR"] = temp_dir

# Add lib to path
sys.path.insert(0, lib_dir)
os.environ["PYTHONPATH"] = lib_dir

# Redirect stdout/stderr to log file on D:
print(f"Server starting with NEW API KEY. Logs directed to {log_file}")
sys.stdout = open(log_file, "w", buffering=1)
sys.stderr = sys.stdout

# Train model if missing
models_dir = os.path.join(base_dir, "models")
model_path = os.path.join(models_dir, "intent_model.joblib")
if not os.path.exists(model_path):
    print("Intent model missing. Training now...")
    from nlp.train_model import train
    train()

# Import and run Flask
print("Starting Flask app...")
import app
app.app.run(debug=False, port=5000, host='0.0.0.0')
