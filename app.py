# ============================================================
# DAY 5 - FastAPI Sentiment and Emotion API
# File: app.py
# Endpoints:
#   GET  /                  - API info and all routes
#   POST /sentiment         - Sentiment only (positive/negative)
#   POST /emotion           - All 28 emotions with scores
#   POST /analyze           - Full analysis (sentiment + emotion)
#   POST /enhanced          - Context aware enhanced analysis
#   POST /batch             - Analyze multiple sentences at once
#   GET  /health            - Health check
# ============================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline
from typing import List
import time
import pickle

# ============================================================
# APP SETUP
# ============================================================

app = FastAPI(
    title="Sentiment and Emotion Analysis API",
    description="Analyzes text for sentiment and 28 emotion categories using transformer models.",
    version="1.0.0"
)

# ============================================================
# LOAD ALL MODELS AT STARTUP
# ============================================================

print("Loading sentiment model...")
sentiment_model = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    truncation=True,
    max_length=512
)

print("Loading emotion model...")
emotion_model = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)

print("Loading ML model from Day 2...")
with open("data/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)
with open("data/ml_model.pkl", "rb") as f:
    ml_model = pickle.load(f)

print("All models loaded. API is ready.")

# ============================================================
# CONTEXT LISTS FOR ENHANCED ENDPOINT
# ============================================================

AMBIGUOUS_REACTION_WORDS = [
    "crying", "tears", "weeping", "sobbing", "breakdown",
    "broke down", "emotional", "overwhelmed", "speechless",
    "cannot speak", "could not speak", "trembling", "shaking",
    "heart is full", "choked up", "lost for words", "in shock",
    "cannot believe", "stunned", "frozen", "fell silent"
]

POSITIVE_CAUSE_WORDS = [
    "topped", "topper", "first rank", "first place", "rank 1",
    "passed", "cleared", "qualified", "selected", "merit",
    "distinction", "scholarship", "admission", "accepted",
    "graduated", "graduation", "degree", "promoted", "promotion",
    "hired", "got the job", "increment", "raise", "bonus",
    "award", "prize", "won", "victory", "achievement",
    "accomplished", "succeeded", "success", "proud", "pride",
    "happy news", "good news", "baby", "born", "birth",
    "pregnant", "engaged", "married", "wedding", "reunion",
    "recovered", "survived", "healed", "gold medal",
    "championship", "dream came true", "finally made it",
    "excellent result", "outstanding performance", "best in class"
]

NEGATIVE_CAUSE_WORDS = [
    "died", "passed away", "death", "lost him", "lost her",
    "gone forever", "funeral", "failed", "failure", "rejected",
    "denied", "lost the match", "eliminated", "cancer", "sick",
    "ill", "hospital", "accident", "injured", "diagnosed",
    "broke up", "divorce", "cheated", "betrayed", "fired",
    "laid off", "expelled", "tragedy", "disaster", "destroyed"
]

SARCASM_INDICATORS = [
    "oh great", "oh wonderful", "oh fantastic", "oh perfect",
    "just what i needed", "thanks a lot", "how lovely",
    "yeah right", "sure whatever", "as if", "totally fine",
    "absolutely wonderful not", "love how", "love it when things go wrong"
]

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def detect_context(text):
    text_lower = text.lower()
    return {
        "has_ambiguous":  any(w in text_lower for w in AMBIGUOUS_REACTION_WORDS),
        "has_positive":   any(w in text_lower for w in POSITIVE_CAUSE_WORDS),
        "has_negative":   any(w in text_lower for w in NEGATIVE_CAUSE_WORDS),
        "has_sarcasm":    any(p in text_lower for p in SARCASM_INDICATORS),
        "has_cause_link": any(c in text_lower for c in [
            "because", "since", "after", "when", "as",
            "due to", "owing to", "now that", "seeing that"
        ])
    }

def rewrite_sentence(text, context):
    has_ambiguous = context["has_ambiguous"]
    has_positive  = context["has_positive"]
    has_negative  = context["has_negative"]
    has_sarcasm   = context["has_sarcasm"]

    if has_sarcasm:
        return (
            f"I am being sarcastic and actually very frustrated and annoyed. "
            f"Nothing is going well and I am unhappy. Original: {text}"
        ), "SARCASM DETECTED"

    if has_ambiguous and has_positive and not has_negative:
        return (
            f"I am feeling immense joy, pride, happiness and gratitude. "
            f"I am so happy that I am overwhelmed with positive emotions. "
            f"These are happy tears caused by a wonderful achievement or good news. "
            f"Original context: {text}"
        ), "TEARS OF JOY"

    if has_ambiguous and has_negative and not has_positive:
        return (
            f"I am deeply sad, heartbroken, grieving and devastated. "
            f"I feel a profound sense of loss and sorrow. "
            f"Original context: {text}"
        ), "GENUINE SADNESS"

    if has_ambiguous and has_positive and has_negative:
        return (
            f"I have very complex mixed feelings. "
            f"I feel both happiness and sadness at the same time. "
            f"Original context: {text}"
        ), "MIXED EMOTION"

    if has_positive and not has_negative:
        return (
            f"I feel very happy, proud and joyful about this achievement. "
            f"Original: {text}"
        ), "POSITIVE CONTEXT BOOST"

    return text, "NO REWRITE NEEDED"

def run_sentiment(text):
    result = sentiment_model(text)[0]
    return {
        "label":      result["label"].capitalize(),
        "confidence": round(result["score"], 4)
    }

def run_emotion(text):
    results = emotion_model(text)[0]
    sorted_results = sorted(results, key=lambda x: x["score"], reverse=True)
    return [
        {"emotion": r["label"], "score": round(r["score"], 4)}
        for r in sorted_results
    ]

def run_ml_model(text):
    vec  = vectorizer.transform([text])
    pred = ml_model.predict(vec)[0]
    prob = ml_model.predict_proba(vec)[0]
    return {
        "label":      pred.capitalize(),
        "confidence": round(max(prob), 4)
    }

# ============================================================
# REQUEST AND RESPONSE SCHEMAS
# ============================================================

class TextInput(BaseModel):
    text: str

class BatchInput(BaseModel):
    texts: List[str]

# ============================================================
# ENDPOINTS
# ============================================================

# -- GET / ---------------------------------------------------
@app.get("/")
def root():
    return {
        "name":        "Sentiment and Emotion Analysis API",
        "version":     "1.0.0",
        "description": "Analyzes text using transformer models trained on real data",
        "endpoints": {
            "GET  /":         "This info page",
            "GET  /health":   "Health check",
            "POST /sentiment":"Sentiment analysis only",
            "POST /emotion":  "28 emotion categories with scores",
            "POST /analyze":  "Full analysis combining sentiment and emotion",
            "POST /enhanced": "Context-aware analysis fixing tears of joy and sarcasm",
            "POST /batch":    "Analyze multiple sentences at once"
        },
        "models_loaded": {
            "sentiment": "distilbert-base-uncased-finetuned-sst-2-english",
            "emotion":   "j-hartmann/emotion-english-distilroberta-base",
            "ml_model":  "Logistic Regression trained on IMDB (Day 2)"
        }
    }

# -- GET /health ---------------------------------------------
@app.get("/health")
def health():
    return {
        "status":  "ok",
        "message": "All models are loaded and running"
    }

# -- POST /sentiment -----------------------------------------
@app.post("/sentiment")
def analyze_sentiment(input: TextInput):
    if not input.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    start      = time.time()
    sentiment  = run_sentiment(input.text)
    ml_result  = run_ml_model(input.text)
    elapsed    = round(time.time() - start, 3)

    return {
        "text":             input.text,
        "transformer":      sentiment,
        "ml_logistic_reg":  ml_result,
        "time_seconds":     elapsed
    }

# -- POST /emotion -------------------------------------------
@app.post("/emotion")
def analyze_emotion(input: TextInput):
    if not input.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    start    = time.time()
    emotions = run_emotion(input.text)
    elapsed  = round(time.time() - start, 3)

    return {
        "text":         input.text,
        "top_emotion":  emotions[0]["emotion"],
        "confidence":   emotions[0]["score"],
        "all_emotions": emotions,
        "time_seconds": elapsed
    }

# -- POST /analyze -------------------------------------------
@app.post("/analyze")
def full_analysis(input: TextInput):
    if not input.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    start     = time.time()
    sentiment = run_sentiment(input.text)
    emotions  = run_emotion(input.text)
    ml_result = run_ml_model(input.text)
    elapsed   = round(time.time() - start, 3)

    return {
        "text":              input.text,
        "sentiment": {
            "transformer":     sentiment,
            "ml_logistic_reg": ml_result
        },
        "emotion": {
            "top_emotion":   emotions[0]["emotion"],
            "confidence":    emotions[0]["score"],
            "all_emotions":  emotions
        },
        "time_seconds": elapsed
    }

# -- POST /enhanced ------------------------------------------
@app.post("/enhanced")
def enhanced_analysis(input: TextInput):
    if not input.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    start   = time.time()
    context = detect_context(input.text)
    rewritten, reason = rewrite_sentence(input.text, context)

    original_sentiment = run_sentiment(input.text)
    original_emotions  = run_emotion(input.text)

    enhanced_sentiment = run_sentiment(rewritten)
    enhanced_emotions  = run_emotion(rewritten)

    correction_applied = (
        original_emotions[0]["emotion"] != enhanced_emotions[0]["emotion"]
    )
    elapsed = round(time.time() - start, 3)

    return {
        "original_text":     input.text,
        "context_detected": {
            "ambiguous_reaction": context["has_ambiguous"],
            "positive_cause":     context["has_positive"],
            "negative_cause":     context["has_negative"],
            "sarcasm":            context["has_sarcasm"],
            "cause_connector":    context["has_cause_link"]
        },
        "rewrite_applied":   reason,
        "original_output": {
            "sentiment": original_sentiment,
            "emotion": {
                "top_emotion":  original_emotions[0]["emotion"],
                "confidence":   original_emotions[0]["score"],
                "all_emotions": original_emotions
            }
        },
        "enhanced_output": {
            "sentiment": enhanced_sentiment,
            "emotion": {
                "top_emotion":  enhanced_emotions[0]["emotion"],
                "confidence":   enhanced_emotions[0]["score"],
                "all_emotions": enhanced_emotions
            }
        },
        "correction_applied": correction_applied,
        "time_seconds":       elapsed
    }

# -- POST /batch ---------------------------------------------
@app.post("/batch")
def batch_analysis(input: BatchInput):
    if not input.texts:
        raise HTTPException(status_code=400, detail="texts list cannot be empty")
    if len(input.texts) > 50:
        raise HTTPException(status_code=400, detail="Maximum 50 texts per batch request")

    start   = time.time()
    results = []

    for text in input.texts:
        if not text.strip():
            results.append({"text": text, "error": "empty text skipped"})
            continue

        sentiment = run_sentiment(text)
        emotions  = run_emotion(text)

        results.append({
            "text":        text,
            "sentiment":   sentiment,
            "top_emotion": emotions[0]["emotion"],
            "confidence":  emotions[0]["score"]
        })

    elapsed = round(time.time() - start, 3)

    return {
        "total_processed": len(results),
        "results":         results,
        "time_seconds":    elapsed
    }