from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

if not OPENAI_API_KEY:
    raise RuntimeError("Falta OPENAI_API_KEY en el entorno o en .env")

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI(title="VentaBotOS API", version="0.3 (openai)")

class ChatIn(BaseModel):
    message: str

@app.get("/health")
def health():
    return {"ok": True, "provider": "openai", "model": OPENAI_MODEL}

@app.post("/chat")
async def chat(body: ChatIn):
    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "Eres un asistente útil."},
                {"role": "user", "content": body.message},
            ],
            temperature=0.7,
            max_tokens=256,
        )
        content = resp.choices[0].message.content
        return {"reply": content}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Error conversando con OpenAI: {e}")
