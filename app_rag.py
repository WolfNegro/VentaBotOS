# -*- coding: utf-8 -*-
import os
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import google.generativeai as genai

from rag_store import RAGStore, build_context_snippets

# =========================
# Configuración
# =========================
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise RuntimeError("Falta GOOGLE_API_KEY en variables de entorno")
genai.configure(api_key=API_KEY)

MODEL_ID = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")

# RAG store
rag = RAGStore()

# =========================
# FastAPI
# =========================
app = FastAPI(title="VentaBotOS RAG + Gemini", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

# =========================
# Esquemas
# =========================
class HistoryMsg(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    model: Optional[str] = None
    system: Optional[str] = None
    history: Optional[List[HistoryMsg]] = None

class RAGChatRequest(BaseModel):
    message: str
    top_k: int = 5
    system: Optional[str] = None
    model: Optional[str] = None

class ChatResponse(BaseModel):
    reply: str
    model: str

class RAGChatResponse(BaseModel):
    reply: str
    model: str
    used_docs: List[Dict[str, Any]]

# =========================
# Utilidades
# =========================
def _model(name: Optional[str] = None):
    return genai.GenerativeModel(name or MODEL_ID)

# =========================
# Endpoints base
# =========================
@app.get("/models")
def list_models():
    return {"default": MODEL_ID, "available": [MODEL_ID]}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        model = _model(req.model)
        parts: List[str] = []
        if req.system:
            parts.append(f"[SYSTEM]\n{req.system}\n[/SYSTEM]")
        if req.history:
            for m in req.history:
                tag = (m.role or "user").strip().upper()
                if tag not in ("USER","ASSISTANT","SYSTEM"): tag = "USER"
                parts.append(f"[{tag}]\n{m.content}\n[/{tag}]")
        parts.append(req.message.strip())
        prompt = "\n\n".join(parts)

        resp = model.generate_content(prompt)
        text = (resp.text or "").strip()
        if not text:
            raise ValueError("Gemini devolvió una respuesta vacía.")
        return ChatResponse(reply=text, model=req.model or MODEL_ID)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")

# =========================
# Endpoints RAG
# =========================
@app.post("/rag/upload")
async def rag_upload(files: List[UploadFile] = File(...)):
    try:
        saved_paths: List[str] = []
        docs_dir = rag.docs_dir
        docs_dir.mkdir(parents=True, exist_ok=True)

        for uf in files:
            out_path = docs_dir / uf.filename
            with open(out_path, "wb") as f:
                f.write(await uf.read())
            saved_paths.append(str(out_path))

        stats = rag.add_files(saved_paths)
        return {"saved": saved_paths, "index_stats": stats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"rag_upload: {e}")

@app.post("/rag/rebuild")
def rag_rebuild():
    try:
        stats = rag.rebuild_from_docs_dir()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"rag_rebuild: {e}")

@app.get("/rag/search")
def rag_search(query: str, k: int = 5):
    try:
        hits = rag.search(query, k=k)
        return {"query": query, "k": k, "hits": hits}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"rag_search: {e}")

@app.post("/rag/chat", response_model=RAGChatResponse)
def rag_chat(req: RAGChatRequest):
    """
    Combina búsqueda semántica + respuesta de Gemini con estilo de trafficker (Felipe Vergara).
    """
    try:
        # 1) Buscar contexto
        hits = rag.search(req.message, k=max(1, min(req.top_k, 10)))
        ctx = build_context_snippets(hits) if hits else "No hay contexto indexado."

        # 2) Armar prompt orientado a cierre por WhatsApp
        system = req.system or (
            "Eres un experto en copywriting y trafficker digital. "
            "Sigues la lógica de Felipe Vergara para test, optimización y escala. "
            "Usa tono claro, directo, bullets y enfoque a conversión. "
            "Si el usuario pide precio/stock/tiempo de entrega y no está explícito en el contexto, "
            "responde con opciones y conduce a WhatsApp para cierre."
        )

        template = f"""
[SYSTEM]
{system}
[/SYSTEM]

[CONTEXTO_DE_NEGOCIO]
{ctx}
[/CONTEXTO_DE_NEGOCIO]

[INSTRUCCIONES]
1) Responde a la consulta combinando el CONTEXTO con tu expertise. Si falta un dato, dilo y ofrece alternativas.
2) Devuelve la respuesta con:
   - Hook (≤60 chars)
   - Beneficios clave (bullets cortos)
   - Objeciones y respuestas (bullets)
   - Propuesta y siguiente paso por WhatsApp (incluye CTA con número si aparece en el contexto)
3) Mantén foco en compra. Si aplica, segmenta frío/tibio/caliente y sugiere el siguiente anuncio o remarketing.
[/INSTRUCCIONES]

[USER]
{req.message}
[/USER]
"""
        model = _model(req.model)
        resp = model.generate_content(template)
        text = (resp.text or "").strip()
        if not text:
            raise ValueError("Gemini devolvió una respuesta vacía.")

        used_docs = [
            {"source": h["source"], "path": h["path"], "chunk": f"{h['chunk_id']+1}/{h['n_chunks']}", "score": h["score"]}
            for h in hits
        ]
        return RAGChatResponse(reply=text, model=req.model or MODEL_ID, used_docs=used_docs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"rag_chat: {e}")

# =========================
# Main
# =========================
if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST","127.0.0.1")
    port = int(os.getenv("PORT","7865"))
    uvicorn.run("app_rag:app", host=host, port=port, reload=True)
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse

# === UI estática ===
app.mount("/ui", StaticFiles(directory="web", html=True), name="ui")

@app.get("/")
def _root():
    return RedirectResponse(url="/ui")
# === PATCH: ajustar modelo por defecto y límites de generación ===
MODEL_ID = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash-lite-preview-06-17")

GENERATION_CONFIG = {
    "max_output_tokens": 256,   # límite de salida (ahorra cuota)
    "temperature": 0.7,         # creatividad moderada para ventas
    "top_p": 0.9,
    "top_k": 40
}

def _model(name: Optional[str] = None):
    return genai.GenerativeModel(name or MODEL_ID, generation_config=GENERATION_CONFIG)
# === END PATCH ===
# === PATCH: ajustar modelo por defecto y límites de generación ===
MODEL_ID = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash-lite-preview-06-17")

GENERATION_CONFIG = {
    "max_output_tokens": 256,   # límite de salida (ahorra cuota)
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40
}

def _model(name: Optional[str] = None):
    return genai.GenerativeModel(name or MODEL_ID, generation_config=GENERATION_CONFIG)
# === END PATCH ===
# === Business profile (persistencia simple) ===========================
from pathlib import Path as _Path
import json as _json

_BIZ_FILE = _Path("data/rag/biz.json")
_BIZ_FILE.parent.mkdir(parents=True, exist_ok=True)

def _biz_get() -> dict:
    if _BIZ_FILE.exists():
        try:
            return _json.loads(_BIZ_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}

def _biz_set(data: dict) -> dict:
    _BIZ_FILE.write_text(_json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data

@app.get("/biz/get")
def biz_get():
    return _biz_get()

@app.post("/biz/set")
def biz_set(payload: dict):
    return _biz_set(payload)

# === Chat con perfil de negocio (usa RAG + biz) ======================
@app.post("/rag/chat_biz", response_model=RAGChatResponse)
def rag_chat_biz(req: RAGChatRequest):
    """
    Igual a /rag/chat pero añade el perfil de negocio (marca, WhatsApp, ofertas)
    sin que el cliente tenga que reescribir todo en cada prompt.
    """
    try:
        biz = _biz_get()
        hits = rag.search(req.message, k=max(1, min(req.top_k, 10)))
        ctx_docs = build_context_snippets(hits) if hits else "No hay documentos indexados."

        biz_snippet = (
            f"Marca: {biz.get('brand','')}\n"
            f"WhatsApp ventas: {biz.get('whatsapp','')}\n"
            f"Oferta/Promos: {biz.get('offers','')}\n"
            f"Ticket promedio: {biz.get('ticket','')}\n"
            f"Políticas: {biz.get('policies','')}\n"
        ).strip()

        system = req.system or (
            "Eres un experto en copywriting y trafficker digital. "
            "Sigues la lógica de Felipe Vergara para test, optimización y escala. "
            "Usa tono claro, directo, bullets y enfoque a conversión. "
            "Siempre conduce el cierre por WhatsApp si hay número disponible."
        )

        template = f"""
[SYSTEM]
{system}
[/SYSTEM]

[PERFIL_DE_NEGOCIO]
{biz_snippet if biz_snippet else "No hay perfil cargado."}
[/PERFIL_DE_NEGOCIO]

[CONTEXTO_DE_DOCS]
{ctx_docs}
[/CONTEXTO_DE_DOCS]

[INSTRUCCIONES]
- Responde en formato de ventas: Hook, Beneficios, Objeciones y Respuestas, Cierre con CTA a WhatsApp.
- Usa el número de WhatsApp del perfil si existe; si no, pide confirmarlo.
- Mantén salida breve (máx. 200-250 palabras).
[/INSTRUCCIONES]

[USER]
{req.message}
[/USER]
"""
        model = _model(req.model)
        resp = model.generate_content(template)
        text = (resp.text or "").strip()
        if not text:
            raise ValueError("Gemini devolvió una respuesta vacía.")

        used_docs = [
            {"source": h["source"], "path": h["path"], "chunk": f"{h['chunk_id']+1}/{h['n_chunks']}", "score": h["score"]}
            for h in hits
        ]
        return RAGChatResponse(reply=text, model=req.model or MODEL_ID, used_docs=used_docs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"rag_chat_biz: {e}")
# === END business/profile patch =====================================
# === SIMPLE BIZ PROFILE + OFFERS (non-destructive patch) ======================
from datetime import datetime as _dt

def _biz_merge(patch: dict) -> dict:
    cur = _biz_get()
    cur.update({k:v for k,v in (patch or {}).items() if v is not None})
    return _biz_set(cur)

def _validate_offer(o: dict) -> dict:
    # normaliza una oferta: {title, start_date, end_date, details}
    title = (o.get("title") or "").strip()
    sd = (o.get("start_date") or "").strip()
    ed = (o.get("end_date") or "").strip()
    details = (o.get("details") or "").strip()
    # fechas opcionales pero, si vienen, se validan ISO YYYY-MM-DD
    def _iso_ok(s): 
        if not s: return True
        try: _dt.strptime(s, "%Y-%m-%d"); return True
        except: return False
    if not title:
        raise HTTPException(status_code=400, detail="offer.title requerido")
    if not _iso_ok(sd) or not _iso_ok(ed):
        raise HTTPException(status_code=400, detail="start_date/end_date deben ser YYYY-MM-DD o vacías")
    return {"title": title, "start_date": sd, "end_date": ed, "details": details}

@app.post("/biz/minimal")
def biz_minimal(payload: dict):
    """
    Guarda solo lo esencial: brand (nombre del negocio) y whatsapp (número ventas).
    Body: { "brand": "...", "whatsapp": "+51 9xx xxx xxx" }
    """
    brand = (payload.get("brand") or "").strip()
    wa = (payload.get("whatsapp") or "").strip()
    if not brand or not wa:
        raise HTTPException(status_code=400, detail="brand y whatsapp son obligatorios")
    return _biz_merge({"brand": brand, "whatsapp": wa})

@app.post("/biz/offers/set")
def biz_offers_set(payload: dict):
    """
    Reemplaza el listado de ofertas con fechas.
    Body: { "offers": [ { "title": "...", "start_date": "YYYY-MM-DD", "end_date": "YYYY-MM-DD", "details": "..." }, ... ] }
    """
    offers_in = payload.get("offers") or []
    if not isinstance(offers_in, list):
        raise HTTPException(status_code=400, detail="offers debe ser lista")
    normalized = [_validate_offer(o) for o in offers_in]
    cur = _biz_get()
    cur["offers_list"] = normalized
    return _biz_set(cur)

@app.get("/biz/offers/get")
def biz_offers_get():
    """
    Devuelve la lista de ofertas con fechas (si existe).
    """
    cur = _biz_get()
    return {"offers": cur.get("offers_list", [])}
# === END SIMPLE BIZ PROFILE + OFFERS =========================================
# === WHATSAPP GATEWAY + LIVE CONSOLE =========================================
from fastapi import WebSocket, WebSocketDisconnect, Request
from threading import Lock as _Lock

_WA_CFG_FILE = _Path("data/rag/wa_config.json")
_WA_MSG_FILE = _Path("data/rag/wa_messages.json")
_WA_CFG_FILE.parent.mkdir(parents=True, exist_ok=True)
_WA_MSG_FILE.parent.mkdir(parents=True, exist_ok=True)

_ws_clients: set[WebSocket] = set()
_ws_lock = _Lock()

def _wa_cfg_get() -> dict:
    if _WA_CFG_FILE.exists():
        try: return _json.loads(_WA_CFG_FILE.read_text(encoding="utf-8"))
        except: return {}
    return {}

def _wa_cfg_set(d: dict) -> dict:
    cur = _wa_cfg_get()
    cur.update({k:v for k,v in (d or {}).items() if v is not None})
    _WA_CFG_FILE.write_text(_json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    return cur

def _wa_msgs_get() -> list[dict]:
    if _WA_MSG_FILE.exists():
        try: return _json.loads(_WA_MSG_FILE.read_text(encoding="utf-8"))
        except: return []
    return []

def _wa_msgs_append(msg: dict):
    msgs = _wa_msgs_get()
    msgs.append(msg)
    _WA_MSG_FILE.write_text(_json.dumps(msgs, ensure_ascii=False, indent=2), encoding="utf-8")

async def _wa_broadcast(payload: dict):
    with _ws_lock:
        clients = list(_ws_clients)
    for ws in clients:
        try:
            await ws.send_json(payload)
        except Exception:
            try:
                with _ws_lock:
                    _ws_clients.discard(ws)
            except Exception:
                pass

@app.post("/wa/config/set")
def wa_config_set(payload: dict):
    """
    Guarda configuración del gateway (p.ej. Evolution API):
    {
      "host": "http://localhost:8080",
      "api_key": "apikey: XXXXXX",
      "instance": "store_123456789"
    }
    """
    return _wa_cfg_set(payload)

@app.get("/wa/config/get")
def wa_config_get():
    return _wa_cfg_get()

@app.get("/wa/messages")
def wa_messages():
    return {"messages": _wa_msgs_get()}

@app.post("/wa/incoming")
async def wa_incoming(request: Request):
    """
    Webhook para mensajes entrantes desde el gateway.
    Acepta JSON libre; normalizamos los campos claves y difundimos por WebSocket.
    """
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="JSON inválido")
    # Normalización mínima
    msg = {
        "from": data.get("from") or data.get("sender") or data.get("number") or "",
        "to": data.get("to") or data.get("instance") or "",
        "text": (data.get("message") or data.get("text") or "").strip(),
        "timestamp": data.get("timestamp") or data.get("ts") or _dt.utcnow().isoformat()+"Z",
        "direction": data.get("direction") or "in",  # in/out
        "raw": data
    }
    _wa_msgs_append(msg)
    await _wa_broadcast({"type":"wa_message","data":msg})
    return {"ok": True}

@app.websocket("/ws/wa")
async def wa_ws(ws: WebSocket):
    await ws.accept()
    with _ws_lock:
        _ws_clients.add(ws)
    # opcional: enviar últimos 20
    history = _wa_msgs_get()[-20:]
    await ws.send_json({"type":"init","data":history})
    try:
        while True:
            await ws.receive_text()  # noop (mantener vivo)
    except WebSocketDisconnect:
        with _ws_lock:
            _ws_clients.discard(ws)
# === END WHATSAPP + LIVE =====================================================
