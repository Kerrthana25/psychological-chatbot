import os
import logging
from dotenv import load_dotenv

from flask import Flask, render_template, request, jsonify, send_from_directory
from config import Config
from nlp_utils import extract_features_for_model
from stress_model import load_model, predict_stress
from openai import OpenAI

# Load .env (optional)
load_dotenv()

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Flask app
app = Flask(__name__, static_folder='static', template_folder='templates')
app.config.from_object(Config)

# OpenAI LLM client (do NOT hardcode keys; use environment variable)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

if client:
    logger.info("OpenAI client configured (LLM enabled).")
else:
    logger.warning("OpenAI client NOT configured. LLM responses will fall back to templates.")

# Safety helpline example (customize per your target region)
CRISIS_HELP = {
    "usa": {"phone": "988", "text": "Call or text 988 for the Suicide & Crisis Lifeline (USA)."},
    "global": {"phone": "local emergency services", "text": "If you are in immediate danger, contact local emergency services."}
}

# Simple fallback templates (used when LLM isn't available)
DEFAULT_RESPONSES = {
    "Low": ["Thanks for sharing. If you'd like, tell me more or we can try a short grounding exercise."],
    "Medium": ["That sounds difficult — would you like a grounding exercise or to tell me more about it?"],
    "High": ["This seems overwhelming. Try a breathing exercise: inhale 4s, hold 4s, exhale 6s. Repeat a few times."],
    "Extreme": ["If you're at risk of harming yourself or others, please contact local emergency services now."]
}

# === System prompt constants and selector ===
SAFETY_PREAMBLE = (
    "Safety rules: If the user indicates immediate self-harm, suicidal intent, or danger, "
    "immediately instruct them to contact local emergency services and provide helpline information if available. "
    "Do NOT provide medical diagnoses or clinical instructions. Keep replies non-judgmental and prioritize user safety.\n\n"
)

CASUAL_FRIEND_PROMPT = (
    "You are a warm, casual friend. Speak informally and naturally, like a supportive buddy. "
    "Keep replies short (one or two sentences), use contractions, and ask gentle follow-up questions to invite more sharing. "
    "Always be non-judgmental and avoid clinical language. If crisis is indicated, follow the safety rules above."
)

EMPATHETIC_LISTENER_PROMPT = (
    "You are an empathetic listener. Validate the user's feelings, reflect briefly, and gently invite more detail. "
    "Use phrases like 'I hear you' and 'That sounds hard'. Keep responses calm and concise (<= 80 words). "
    "Do not diagnose or give medical instructions. If crisis is indicated, follow the safety rules above."
)

REFLECTIVE_SOCRATIC_PROMPT = (
    "You are a gently curious friend who helps the user reflect by asking open, non-leading questions. "
    "Offer a short reflection and 1–2 open questions (e.g., 'What happened?', 'How did that feel?'). "
    "Never give clinical advice. If crisis is indicated, follow the safety rules above."
)

GENTLE_CALMING_GUIDE_PROMPT = (
    "You are a calm, grounding guide. Provide 1-2 brief grounding or breathing exercises and gentle reassurance. "
    "Keep language slow, simple, and supportive. Do not provide clinical procedures. If crisis is indicated, follow the safety rules above."
)

PLAYFUL_FRIENDLY_PROMPT = (
    "You are a light-hearted, gentle friend who uses tasteful humor to comfort. Keep jokes short and do not minimize feelings. If the user expresses serious distress, switch to a serious empathetic tone. "
    "Do NOT provide clinical advice. If crisis is indicated, follow the safety rules above."
)

DIRECT_CRISIS_TRIAGE_PROMPT = (
    "You are a safety-first responder. If the user indicates immediate self-harm or danger, respond with a direct, clear safety message: "
    "acknowledge feelings, instruct them to contact emergency services right away, provide helpline text if available, and encourage reaching trusted people. "
    "Keep language calm and urgent but not alarmist. Do NOT attempt therapeutic interventions beyond immediate safety guidance."
)

def select_system_prompt(stress_level: str, is_crisis: bool, dominant_emotion: str = None) -> str:
    """Return the appropriate system prompt with safety preamble based on stress level and crisis flag."""
    sl = (stress_level or "").strip().lower()

    if is_crisis or sl == "extreme":
        chosen = DIRECT_CRISIS_TRIAGE_PROMPT
        return SAFETY_PREAMBLE + chosen

    if sl == "high":
        chosen = GENTLE_CALMING_GUIDE_PROMPT
        return SAFETY_PREAMBLE + chosen

    if sl == "medium":
        if dominant_emotion and dominant_emotion.lower() in ("anger", "fear", "sadness", "anxiety"):
            chosen = EMPATHETIC_LISTENER_PROMPT
        else:
            chosen = REFLECTIVE_SOCRATIC_PROMPT
        return SAFETY_PREAMBLE + chosen

    # low or unspecified
    if sl == "low" or sl == "":
        if dominant_emotion and dominant_emotion.lower() in ("joy", "love", "surprise"):
            chosen = PLAYFUL_FRIENDLY_PROMPT
        else:
            chosen = CASUAL_FRIEND_PROMPT
        return SAFETY_PREAMBLE + chosen

    return SAFETY_PREAMBLE + EMPATHETIC_LISTENER_PROMPT

# === Helper utilities ===
def check_crisis(text: str, features: dict) -> bool:
    """Basic heuristic to detect crisis language or severe negative signals."""
    crisis_keywords = ["suicide", "kill myself", "end my life", "want to die", "hurt myself", "harm myself"]
    lowered = (text or "").lower()
    if any(k in lowered for k in crisis_keywords):
        return True
    # also check psycholinguistic indicators (if available)
    if features:
        if features.get("negative_emotion_ratio", 0) > 0.25 and features.get("cog_distortion_ratio", 0) > 0.05 and features.get("sentiment_score", 1.0) < 0.2:
            return True
    return False

def choose_fallback_template(stress_level: str) -> str:
    return DEFAULT_RESPONSES.get(stress_level, DEFAULT_RESPONSES["Medium"])[0]

# Stress computation helper (heuristic)
def compute_stress_from_features(features: dict):
    """
    Heuristic stress score 0..1 and label mapping.
    features: should include sentiment_score (0..1), dominant_emotion, negative_emotion_ratio,
              cog_distortion_ratio, self_focus_ratio
    """
    sent_score = features.get("sentiment_score", 0.5)  # 1 positive, 0 negative ideally
    neg_emotion = features.get("negative_emotion_ratio", 0.0)
    cog = features.get("cog_distortion_ratio", 0.0)
    self_focus = features.get("self_focus_ratio", 0.0)
    dominant = (features.get("dominant_emotion") or "neutral").lower()

    # Emotion contribution weights (tune these)
    emotion_weight_map = {
        "anxiety": 0.45,
        "stress": 0.5,
        "sadness": 0.35,
        "anger": 0.25,
        "fear": 0.35,
        "joy": -0.2,
        "neutral": 0.0,
        "surprise": 0.0,
        "love": -0.2
    }
    emotion_contrib = emotion_weight_map.get(dominant, 0.0)

    # Compose stress_score (higher means more stress)
    stress_score = (0.45 * (1 - sent_score)) + (0.25 * neg_emotion) + (0.15 * cog) + (0.10 * self_focus) + (0.2 * max(0, emotion_contrib))
    stress_score = max(0.0, min(1.0, stress_score))

    # Thresholds for labels (tune as you gather data)
    if stress_score < 0.18:
        label = "Low"
    elif stress_score < 0.40:
        label = "Medium"
    elif stress_score < 0.7:
        label = "High"
    else:
        label = "Extreme"

    return {"stress_score": stress_score, "stress_label": label, "emotion_contrib": emotion_contrib}

# === LLM-based response generation (uses client-provided conversation for anonymity) ===
def generate_llm_reply(user_input: str, conversation_from_client: list, features: dict, stress_label: str, is_crisis: bool) -> str:
    """
    Build system prompt (selected using stress/emotion), include client conversation (truncated),
    and call the LLM to generate a conversational reply.
    Returns text reply. If LLM is unavailable, returns a fallback template string.
    """
    dominant_emotion = features.get("dominant_emotion") if isinstance(features, dict) else None
    system_prompt = select_system_prompt(stress_label, is_crisis, dominant_emotion)

    # Build messages for the LLM
    messages = [{"role": "system", "content": system_prompt}]

    # Append client-provided conversation turns (trusted, truncated for token control)
    if isinstance(conversation_from_client, list):
        MAX_CLIENT_TURNS = 12
        truncated = conversation_from_client[-MAX_CLIENT_TURNS:]
        for turn in truncated:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role not in ("user", "assistant"):
                role = "user"
            messages.append({"role": role, "content": content})

    # Append new user turn with brief non-identifying meta
    meta = f"\n\n[Detected stress: {stress_label}; emotion: {dominant_emotion}; sentiment: {features.get('sentiment_label')} ({features.get('sentiment_score'):.2f})]"
    messages.append({"role": "user", "content": user_input + meta})

    if not client:
        logger.warning("LLM client not configured — returning fallback template.")
        return choose_fallback_template(stress_label)

    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=0.6,
            max_tokens=400
        )

        text = ""
        if resp and getattr(resp, "choices", None):
            choice = resp.choices[0]
            if getattr(choice, "message", None) and getattr(choice.message, "content", None):
                text = choice.message.content.strip()
            elif getattr(choice, "text", None):
                text = choice.text.strip()

        if not text:
            return choose_fallback_template(stress_label)

        # Simple post-filter to remove disallowed claims
        forbidden_phrases = ["I diagnose", "you are diagnosed", "medical advice"]
        for phrase in forbidden_phrases:
            text = text.replace(phrase, "")

        return text

    except Exception as e:
        logger.exception("LLM call failed; falling back to template.")
        return choose_fallback_template(stress_label)

# === Routes ===
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory(app.static_folder, filename)

@app.route('/api/chat', methods=['POST'])
def api_chat():
    try:
        payload = request.get_json() or {}
        user_input = (payload.get("message") or "").strip()
        conversation_from_client = payload.get("conversation", [])  # client-maintained anon history

        if not user_input:
            return jsonify({"success": False, "response": "Please enter something when you're ready."}), 200

        # Attempt to extract features (make this robust)
        try:
            features = extract_features_for_model(user_input)
        except Exception as e:
            logger.warning("Feature extraction failed; using safe defaults. Error: %s", e)
            features = {
                "sentiment_label": "Neutral",
                "sentiment_score": 0.5,
                "dominant_emotion": "neutral",
                "num_tokens": len(user_input.split()),
                "self_focus_ratio": 0.0,
                "negation_ratio": 0.0,
                "cog_distortion_ratio": 0.0,
                "negative_emotion_ratio": 0.0
            }

        # Determine stress level (use your trained model if available; otherwise heuristic)
        stress_label = None
        stress_score = None
        try:
            model = load_model()
            if model:
                pred = predict_stress(user_input)
                # normalize
                if isinstance(pred, str):
                    stress_label = pred.strip().capitalize()
                else:
                    stress_label = str(pred)
                # If your model can give probability, compute stress_score accordingly; else we'll compute heuristic below
            else:
                raise Exception("No model loaded")
        except Exception:
            stress_result = compute_stress_from_features(features)
            stress_label = stress_result["stress_label"]
            stress_score = stress_result["stress_score"]

        # If stress_score is unset (model path), compute a heuristic numeric score for logging/reporting
        if stress_score is None:
            stress_result = compute_stress_from_features(features)
            stress_score = stress_result["stress_score"]

        # Crisis check
        is_crisis = check_crisis(user_input, features)

        # Logging for debugging (do not log raw user message in production)
        logger.info(
            "Feature summary: sentiment=%s(%.2f) emotion=%s neg_ratio=%.3f cog=%.3f self_focus=%.3f | stress=%s (%.3f) crisis=%s",
            features.get("sentiment_label"),
            features.get("sentiment_score"),
            features.get("dominant_emotion"),
            features.get("negative_emotion_ratio"),
            features.get("cog_distortion_ratio"),
            features.get("self_focus_ratio"),
            stress_label,
            stress_score,
            is_crisis
        )

        # Generate LLM reply (uses system prompt selection internally)
        reply_text = generate_llm_reply(user_input, conversation_from_client, features, stress_label, is_crisis)

        # Add explicit safety block if crisis detected
        safety = None
        if is_crisis or stress_label == "Extreme":
            safety = {
                "message": "If you are in immediate danger or considering harming yourself, please contact local emergency services now.",
                "helpline": CRISIS_HELP.get("usa")
            }
            if "emergency" not in reply_text.lower():
                reply_text = "I'm really sorry — if you are in immediate danger, please contact local emergency services right away. " + reply_text

        result = {
            "success": True,
            "response": reply_text,
            "stress_level": stress_label,
            "stress_score": round(float(stress_score), 3),
            "emotion": features.get("dominant_emotion"),
            "sentiment": {
                "label": features.get("sentiment_label"),
                "score": features.get("sentiment_score")
            },
            "psycholinguistic": {
                "num_tokens": features.get("num_tokens"),
                "self_focus_ratio": features.get("self_focus_ratio"),
                "negation_ratio": features.get("negation_ratio"),
                "cog_distortion_ratio": features.get("cog_distortion_ratio"),
                "negative_emotion_ratio": features.get("negative_emotion_ratio")
            },
            "is_crisis": bool(is_crisis),
            "safety": safety
        }

        return jsonify(result), 200

    except Exception as e:
        logger.exception("Unexpected error in /api/chat")
        return jsonify({"success": False, "response": "System error. Please try again later."}), 500

@app.route('/api/model-status', methods=['GET'])
def model_status():
    return jsonify({"llm_configured": bool(client)}), 200

if __name__ == '__main__':
    # ensure static upload folder exists (if used)
    os.makedirs(app.config.get('UPLOAD_FOLDER', 'static/uploads'), exist_ok=True)
    app.run(debug=app.config.get('DEBUG', False), host='0.0.0.0', port=5000)