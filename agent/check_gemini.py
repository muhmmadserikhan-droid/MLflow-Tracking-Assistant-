"""
Check that your Gemini key works and see which Flash models your key can use.
Run from the project root:   python agent/check_gemini.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

key = os.getenv("GEMINI_API_KEY", "")
if not key or key == "your_key_here":
    raise SystemExit("Put your key in .env as GEMINI_API_KEY=... (get one at aistudio.google.com)")

client = genai.Client(api_key=key)

print("Flash models your key can use (copy one name into GEMINI_MODEL in .env):")
for model in client.models.list():
    name = model.name or ""
    if "flash" in name and "generateContent" in (model.supported_actions or []):
        print("  ", name.replace("models/", ""))

model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
reply = client.models.generate_content(model=model_name, contents="Reply with the single word: OK")
print(f"\nTest call with {model_name}: {reply.text}")