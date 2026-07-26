import os
import uuid
import json
from typing import Dict, List

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq

app = FastAPI(title="EmotionOS Live Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

SESSIONS: Dict[str, dict] = {}


def get_session(session_id: str) -> dict:
    if session_id not in SESSIONS:
        SESSIONS[session_id] = {
            "history": [],
            "rapport": 0.5,
        }
    return SESSIONS[session_id]


SYSTEM_PROMPT = """You are the reasoning core of EmotionOS Live — an emotionally aware
conversational agent. You are NOT a generic assistant. Every reply you produce must be shaped by:
1. What the user just said
2. The emotional tone underneath what they said (not just the words)
3. The rapport/relationship state built up so far in this conversation

You will be given the conversation history so far, the current rapport score (0 to 1), and the
user's new message. Do three things:
1. Detect the user's current emotional state from their message (tone, word choice, punctuation,
   what they chose to share or not share).
2. Write a reply that responds like someone who actually noticed that emotional state -- not a
   generic helpful-assistant reply. If the user is venting, don't immediately jump to solutions.
   If they're short/curt, don't respond with forced enthusiasm.
3. Decide how the reply should be *performed* if spoken aloud, and how much the rapport score
   should shift this turn (small increments, e.g. +0.05 for a warm exchange, -0.1 if the user
   is frustrated with the agent itself).

Respond with ONLY a JSON object, no markdown fences, no preamble, in exactly this shape:
{
  "user_emotion": "short label, e.g. frustrated_but_trying_to_stay_calm",
  "reply_text": "the actual reply to show/speak to the user",
  "reply_emotion": "short label for how the reply should feel, e.g. warm_reassurance",
  "reasoning": "one sentence: why this reply and tone, given what the user said and rapport so far",
  "rapport_delta": -0.2 to 0.2,
  "tts_params": {
    "rate": 0.6-1.4,
    "pitch": 0.6-1.4,
    "volume": 0.4-1.0,
    "pause_before_ms": 0-800
  }
}
"""


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    user_emotion: str
    reply_text: str
    reply_emotion: str
    reasoning: str
    rapport: float
    tts_params: dict


@app.post("/session")
def new_session():
    session_id = str(uuid.uuid4())
    get_session(session_id)
    return {"session_id": session_id}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not set on the server.")

    session = get_session(req.session_id)

    history_text = "\n".join(
        f"{turn['role'].upper()} ({turn.get('emotion', 'n/a')}): {turn['text']}"
        for turn in session["history"][-10:]
    ) or "(no messages yet — this is the first turn)"

    user_prompt = f"""
CONVERSATION SO FAR:
{history_text}

CURRENT RAPPORT SCORE: {session['rapport']:.2f}

NEW USER MESSAGE:
"{req.message}"
"""

    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.8,
        max_tokens=500,
    )

    raw = completion.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail=f"Model did not return valid JSON: {raw}")

    session["history"].append({"role": "user", "text": req.message, "emotion": parsed["user_emotion"]})
    session["history"].append({"role": "agent", "text": parsed["reply_text"], "emotion": parsed["reply_emotion"]})
    session["rapport"] = max(0.0, min(1.0, session["rapport"] + float(parsed.get("rapport_delta", 0))))

    return ChatResponse(
        user_emotion=parsed["user_emotion"],
        reply_text=parsed["reply_text"],
        reply_emotion=parsed["reply_emotion"],
        reasoning=parsed["reasoning"],
        rapport=session["rapport"],
        tts_params=parsed["tts_params"],
    )


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not set on the server.")

    audio_bytes = await audio.read()
    tmp_path = f"/tmp/{uuid.uuid4()}.webm"
    with open(tmp_path, "wb") as f:
        f.write(audio_bytes)

    try:
        with open(tmp_path, "rb") as f:
            result = client.audio.transcriptions.create(
                file=(tmp_path, f.read()),
                model="whisper-large-v3",
            )
        return {"text": result.text}
    finally:
        os.remove(tmp_path)


@app.get("/")
def root():
    return {"status": "EmotionOS Live Agent backend running. See /docs."}