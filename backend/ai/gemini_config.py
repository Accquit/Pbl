"""Shared Gemini configuration that never stores or prints credentials."""

import os
from pathlib import Path

from dotenv import load_dotenv


BACKEND_DIR = Path(__file__).resolve().parents[1]


def configure_gemini():
    """Load the backend's local environment and configure the Gemini SDK.

    Environment variables already supplied by the process take precedence over
    values in ``backend/.env``. The API key is never included in diagnostics.
    """
    load_dotenv(dotenv_path=BACKEND_DIR / ".env", override=False)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_google_gemini_api_key_here":
        raise RuntimeError("GEMINI_API_KEY is not configured. Set it in the environment or backend/.env.")

    import google.generativeai as genai

    genai.configure(api_key=api_key)
    return genai
