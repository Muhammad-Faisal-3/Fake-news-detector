"""
VeritAI — Fake News Detection Flask API
Integrates a TF-IDF + Classifier model saved as .pkl files.

Expected files (place next to app.py):
    model.pkl      — trained classifier  (LogisticRegression, SVC, etc.)
    vectorizer.pkl — fitted TfidfVectorizer

Run:
    pip install flask scikit-learn numpy
    python app.py
    open http://localhost:5000
"""

from flask import Flask, request, jsonify, send_from_directory
import pickle, re, time, os, numpy as np

app = Flask(__name__, static_folder=".", static_url_path="")

# ── Load model & vectorizer once at startup ────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_pickle(filename):
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

MODEL      = load_pickle("model.pkl")
VECTORIZER = load_pickle("vectorizer.pkl")

if MODEL and VECTORIZER:
    print("✔  model.pkl + vectorizer.pkl loaded — ML mode active")
else:
    print("⚠  model.pkl / vectorizer.pkl not found — running in heuristic fallback mode")
    print("   Place your .pkl files next to app.py and restart.")


# ── Text pre-processing (match whatever you did during training) ───
def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)   # strip URLs
    text = re.sub(r"[^a-z\s]", " ", text)         # keep only letters
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Heuristic signals (always computed — used for indicators) ──────
SENSATIONAL = [
    "shocking","explosive","secret","hoax","they don't want","miracle",
    "cure","banned","deep state","mainstream media","exposed","coverup",
    "bombshell","wake up","sheeple","elites","globalist","false flag",
]
CREDIBLE = [
    "according to","researchers","study","published","confirmed","official",
    "spokesperson","report","data","evidence","percent","statistics",
    "analysis","peer-reviewed","sources say",
]

def heuristic_signals(raw: str):
    lower = raw.lower()
    return {
        "sensational_count": sum(1 for w in SENSATIONAL if w in lower),
        "credible_count":    sum(1 for w in CREDIBLE    if w in lower),
        "caps_runs":         len(re.findall(r"[A-Z]{4,}", raw)),
        "exclamations":      raw.count("!") + raw.count("?"),
        "word_count":        len(raw.split()),
    }

def signals_to_indicators(s):
    sensationalism = min(100, s["sensational_count"]*18 + s["caps_runs"]*10 + s["exclamations"]*5)
    factual_tone   = min(100, s["credible_count"]*14 + (20 if s["word_count"] > 300 else 0))
    emotional_bias = min(100, s["caps_runs"]*15 + s["exclamations"]*8)
    src_quality    = min(100, s["credible_count"]*12)
    return [
        {"label": "Sensationalism", "score": sensationalism, "color": "#FF4757"},
        {"label": "Factual Tone",   "score": factual_tone,   "color": "#2ED573"},
        {"label": "Emotional Bias", "score": emotional_bias, "color": "#FFD32A"},
        {"label": "Source Quality", "score": src_quality,    "color": "#00D4FF"},
    ]


# ── ML prediction ──────────────────────────────────────────────────
def ml_predict(text: str):
    """
    Returns (verdict, confidence_pct).

    Assumes binary labels: 0 = REAL, 1 = FAKE.
    If your model uses different labels adjust the mapping below.
    """
    cleaned  = preprocess(text)
    features = VECTORIZER.transform([cleaned])

    pred = MODEL.predict(features)[0]

    # Probability — works for LogisticRegression, SVC with probability=True,
    # RandomForest, GradientBoosting, etc.
    if hasattr(MODEL, "predict_proba"):
        proba      = MODEL.predict_proba(features)[0]   # [p_real, p_fake]
        confidence = int(round(max(proba) * 100))
    elif hasattr(MODEL, "decision_function"):
        score      = MODEL.decision_function(features)[0]
        # Map decision score to a rough probability via sigmoid
        confidence = int(round(100 / (1 + np.exp(-abs(score)))))
    else:
        confidence = 85  # fallback if no probability method

    # ── Label mapping ──────────────────────────────────────────────
    # Adjust this dict to match YOUR model's output labels.
    # Common schemes:
    #   {0: "real", 1: "fake"}   ← most datasets (LIAR, FakeNewsNet)
    #   {"REAL": "real", "FAKE": "fake"}
    #   {0: "fake", 1: "real"}   ← some datasets flip the order
    label_map = {
        0: "real", 1: "fake",          # integers
        "0": "real", "1": "fake",      # string integers
        "REAL": "real", "FAKE": "fake",
        "real": "real", "fake": "fake",
        "true": "real", "false": "fake",
    }
    verdict = label_map.get(pred, "unsure")

    # Clamp very uncertain predictions → "unsure"
    if confidence < 55:
        verdict = "unsure"

    return verdict, confidence


# ── Heuristic fallback (when no pkl files found) ───────────────────
def heuristic_predict(text: str, s: dict):
    sensationalism = min(100, s["sensational_count"]*18 + s["caps_runs"]*10 + s["exclamations"]*5)
    factual_tone   = min(100, s["credible_count"]*14   + (20 if s["word_count"] > 300 else 0))
    emotional_bias = min(100, s["caps_runs"]*15        + s["exclamations"]*8)

    fake_score = sensationalism*0.45 + emotional_bias*0.35 + max(0, 80-factual_tone)*0.20
    real_score = factual_tone*0.45   + min(100, s["credible_count"]*12)*0.35 + max(0, 80-sensationalism)*0.20

    if fake_score > 60:
        return "fake",  min(97, int(50 + fake_score*0.5))
    elif real_score > 55:
        return "real",  min(97, int(50 + real_score*0.5))
    else:
        return "unsure", int(40 + abs(fake_score-real_score)*0.3)


# ── Flags & summaries ──────────────────────────────────────────────
def build_flags(verdict, s, using_ml):
    source_note = "Model prediction" if using_ml else "Heuristic analysis"
    return {
        "fake": [
            {"type": "bad",  "text": f"Classified as FAKE NEWS — {source_note}."},
            {"type": "bad",  "text": f"{s['sensational_count']} sensational phrase(s) detected in text."},
            {"type": "warn", "text": "Emotional punctuation / all-caps pattern is elevated."},
        ],
        "real": [
            {"type": "good", "text": f"Classified as CREDIBLE — {source_note}."},
            {"type": "good", "text": f"{s['credible_count']} factual-marker(s) found (citations, data references)."},
            {"type": "warn", "text": "Independent verification is always recommended."},
        ],
        "unsure": [
            {"type": "warn", "text": f"Below confidence threshold — {source_note}."},
            {"type": "warn", "text": "Mixed linguistic signals; could not make a confident determination."},
            {"type": "bad",  "text": "Try submitting a longer, more complete article for better accuracy."},
        ],
    }[verdict]

SUMMARIES = {
    "fake":   "This content exhibits <strong>multiple hallmarks of misinformation</strong>. The trained classifier detected patterns strongly associated with fabricated or misleading articles.",
    "real":   "This content appears <strong>largely credible</strong>. The classifier found linguistic patterns consistent with factual, well-sourced reporting.",
    "unsure": "The model's <strong>confidence is below the threshold</strong> for a reliable verdict. The article contains mixed signals — independent fact-checking is advised before sharing.",
}


# ── Routes ─────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/api/detect", methods=["POST"])
def detect():
    data         = request.get_json(force=True)
    content_type = data.get("type", "text")
    content      = data.get("content", "").strip()
    options      = data.get("options", {})

    if not content:
        return jsonify({"error": "No content provided"}), 400

    start    = time.time()
    signals  = heuristic_signals(content)
    using_ml = MODEL is not None and VECTORIZER is not None

    if using_ml:
        verdict, confidence = ml_predict(content)
    else:
        verdict, confidence = heuristic_predict(content, signals)

    latency_ms = int((time.time() - start) * 1000)

    return jsonify({
        "verdict":    verdict,
        "confidence": confidence,
        "indicators": signals_to_indicators(signals),
        "flags":      build_flags(verdict, signals, using_ml),
        "summary":    SUMMARIES[verdict],
        "latency":    latency_ms,
        "meta": {
            "engine":     "ml" if using_ml else "heuristic",
            "word_count": signals["word_count"],
            "options":    options,
        },
    })


@app.route("/api/health")
def health():
    return jsonify({
        "status":  "ok",
        "service": "VeritAI",
        "engine":  "ml" if (MODEL and VECTORIZER) else "heuristic",
        "model_loaded":      MODEL      is not None,
        "vectorizer_loaded": VECTORIZER is not None,
    })


if __name__ == "__main__":
    print("\n  VeritAI — Fake News Detection API")
    print("  ───────────────────────────────────")
    print("  http://localhost:5000")
    print("  POST /api/detect   ← main endpoint")
    print("  GET  /api/health   ← status check\n")
    app.run(debug=True, port=5000)
