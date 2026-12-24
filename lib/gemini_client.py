import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Find the project root and load its .env file
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

_client = None

def get_client():
    global _client

    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not found. Check your .env file."
            )

        _client = genai.Client(api_key=api_key)

    return _client