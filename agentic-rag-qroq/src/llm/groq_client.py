from typing import List, Optional
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

_API_KEY = os.getenv("GROQ_API_KEY", "")
_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

if not _API_KEY:
    raise RuntimeError("GROQ_API_KEY not set in .env")

_client = Groq(api_key=_API_KEY)

def chat(messages: List[dict], model: Optional[str] = None, temperature: float = 0.2) -> str:
    """messages = [{'role':'system'|'user'|'assistant', 'content': '...'}]"""
    res = _client.chat.completions.create(
        model=model or _MODEL,
        messages=messages,
        temperature=temperature,
    )
    return res.choices[0].message.content or ""
