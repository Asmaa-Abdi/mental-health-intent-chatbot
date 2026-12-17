import os 
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "models/intent_bundle.joblib"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model bundle not found at {MODEL_PATH}")

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
vectorizer = bundle["vectorizer"]


class ChatRequest(BaseModel):
    text: str


class ChatResponse(BaseModel):
    intent: str
    confidence: float
    reply: str



@app.get("/health")
def health():
    return "welcome to intent mental chatbot"

INTENT_REPLIES = {
    "stress": "It sounds like you're carrying a heavy load right now. Taking a slow breath and stepping back for a moment can help.",
    "loneliness": "Feeling disconnected can be really tough. Even reaching out for a small, low-pressure check-in is a good start.",
    "motivation": "Start with one tiny, manageable step—something that takes less than five minutes—to build momentum.",
    "gratitude": "I'm glad you're feeling a bit lighter. Holding onto those positive moments is really meaningful.",
    "depression": "I'm sorry things feel so heavy right now. Consider sharing what you're going through with someone you trust or a professional.",
    "anger": "It makes sense to feel frustrated when things build up. Giving yourself a short pause before reacting can help.",
    "self_care": "Celebrating small wins and looking after yourself matters—keep honoring your boundaries.",
    "relationship": "Relationships can bring real strain. Naming what matters most to you is a helpful first step.",
}

DEFAULT_REPLY = (
    "Thank you for sharing that. I'm here to help you explore what you're feeling—though I'm an AI tool, not a replacement for professional care."
)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    cleaned_text = req.text.strip()
    if not cleaned_text:
        raise HTTPException(status_code=400, detail="Message text cannot be empty.")

    features = vectorizer.transform([cleaned_text])
    predicted_intent = str(model.predict(features)[0])

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        confidence = round(float(max(probabilities)), 4)
    else:
        confidence = 1.0

    reply = INTENT_REPLIES.get(predicted_intent, DEFAULT_REPLY)
    return ChatResponse(
        intent=predicted_intent,
        confidence=confidence,
        reply=reply,
    )