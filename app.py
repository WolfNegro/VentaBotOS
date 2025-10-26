# -*- coding: utf-8 -*-
import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai

API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise RuntimeError("Falta GOOGLE_API_KEY en variables de entorno")

genai.configure(api_key=API_KEY)
MODEL_ID = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")

app = FastAPI(title="Gemini Chat API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

class HistoryMsg(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    model: Optional[str] = None
    system: Optional[str] = None
    history: Optional[List[HistoryMsg]] = None

class ChatResponse(BaseModel):
    reply: str
    model: str

@app.get("/models")
def list_models():
    # devolvemos solo el que sabemos que funciona en tu proyecto
    return {"default": MODEL_ID, "available": [MODEL_ID]}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        model = genai.GenerativeModel(req.model or MODEL_ID)
        parts = []
        if req.system:
            parts.append(f"[SYSTEM]\\n{req.system}\\n[/SYSTEM]")
        if req.history:
            for m in req.history:
                tag = m.role.strip().upper()
                if tag not in ("USER","ASSISTANT","SYSTEM"): tag = "USER"
                parts.append(f"[{tag}]\\n{m.content}\\n[/{tag}]")
        parts.append(req.message.strip())
        prompt = "\\n\\n".join(parts)

        resp = model.generate_content(prompt)
        text = (resp.text or "").strip()
        if not text:
            raise ValueError("Gemini devolvió una respuesta vacía.")
        return ChatResponse(reply=text, model=req.model or MODEL_ID)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host=os.getenv("HOST","0.0.0.0"), port=int(os.getenv("PORT","7861")), reload=True)
