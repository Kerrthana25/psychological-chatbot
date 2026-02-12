import re
import string
import logging
from collections import Counter

# Transformers pipelines used when available
try:
    from transformers import pipeline
except Exception:
    pipeline = None

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Fallback sentiment (VADER)
try:
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
except Exception:
    SentimentIntensityAnalyzer = None

logger = logging.getLogger(__name__)

# Ensure NLTK resources are present (first-run)
try:
    _ = stopwords.words('english')
except Exception:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('vader_lexicon', quiet=True)

# Lexicons and defaults
EMOTION_KEYWORDS = {
    "anger": ["angry", "anger", "mad", "furious", "irritat"],
    "sadness": ["sad", "sadness", "depress", "hopeless", "tear"],
    "anxiety": ["anxious", "anxiety", "worried", "panic", "nervous"],
    "fear": ["afraid", "fear", "scared"],
    "joy": ["happy", "joy", "glad", "relieved", "joyful"],
    "surprise": ["surprised", "surprise"],
    "love": ["love", "loving", "cherish"]
}

COGNITIVE_DISTORTIONS = [
    "always", "never", "nobody", "everybody", "impossible", "can't", "cannot", "shouldn't",
    "must", "won't", "everyone", "no one", "nobody", "all", "none"
]

NEGATION_WORDS = ["no", "not", "never", "none", "nobody", "nothing", "neither", "nor"]
SELF_FOCUSED_PRONOUNS = ["i", "me", "my", "mine", "myself"]
NEGATIVE_EMOTION_LEXICON = [
    "sad", "depress", "anxious", "anxiety", "fear", "afraid", "angry", "anger",
    "hopeless", "worthless", "stressed", "stress", "overwhelmed", "suicid", "harm"
]

# HF models (explicit)
SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"

# Internal pipeline holders
_sentiment_pipeline = None
_emotion_pipeline = None
_pipeline_attempted = False

def get_sentiment_pipeline():
    """Attempt to initialize HF sentiment pipeline; return None if unavailable."""
    global _sentiment_pipeline, _pipeline_attempted
    if _sentiment_pipeline is not None:
        return _sentiment_pipeline
    if pipeline is None:
        logger.debug("Transformers not available; sentiment HF pipeline disabled.")
        _pipeline_attempted = True
        return None
    try:
        _sentiment_pipeline = pipeline("sentiment-analysis", model=SENTIMENT_MODEL)
        logger.info("Loaded HF sentiment pipeline: %s", SENTIMENT_MODEL)
        return _sentiment_pipeline
    except Exception as e:
        logger.warning("Failed to load HF sentiment pipeline (%s): %s", SENTIMENT_MODEL, e)
        _pipeline_attempted = True
        _sentiment_pipeline = None
        return None

def get_emotion_pipeline():
    """Attempt to initialize HF emotion pipeline; return None if unavailable."""
    global _emotion_pipeline, _pipeline_attempted
    if _emotion_pipeline is not None:
        return _emotion_pipeline
    if pipeline is None:
        logger.debug("Transformers not available; emotion HF pipeline disabled.")
        _pipeline_attempted = True
        return None
    try:
        _emotion_pipeline = pipeline("text-classification", model=EMOTION_MODEL, return_all_scores=True)
        logger.info("Loaded HF emotion pipeline: %s", EMOTION_MODEL)
        return _emotion_pipeline
    except Exception as e:
        logger.warning("Failed to load HF emotion pipeline (%s): %s", EMOTION_MODEL, e)
        _pipeline_attempted = True
        _emotion_pipeline = None
        return None

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize_and_normalize(text: str):
    text = clean_text(text)
    tokens = word_tokenize(text)
    return tokens

def remove_stopwords(tokens):
    sw = set(stopwords.words('english'))
    return [t for t in tokens if t not in sw]

def preprocess_for_nlp(text: str):
    text_clean = clean_text(text)
    tokens = tokenize_and_normalize(text_clean)
    tokens_nostop = remove_stopwords(tokens)
    return {
        "clean_text": text_clean,
        "tokens": tokens,
        "tokens_nostop": tokens_nostop
    }

def analyze_sentiment(text: str):
    """
    Return sentiment label and confidence/score. Prefer HF pipeline if available,
    otherwise use VADER fallback.
    Returns dict: { sentiment, score, label, raw_label }
    """
    pipe = get_sentiment_pipeline()
    if pipe:
        try:
            out = pipe(text[:512])[0]
            raw_label = out.get('label')
            raw_score = float(out.get('score', 0.0))
            label_map = {
                "POSITIVE": "Positive",
                "NEGATIVE": "Negative",
                "NEUTRAL": "Neutral",
                "LABEL_0": "Negative",
                "LABEL_1": "Positive"
            }
            mapped = label_map.get(raw_label, "Neutral")
            return {"sentiment": mapped, "score": raw_score, "label": mapped, "raw_label": raw_label}
        except Exception as e:
            logger.warning("HF sentiment pipeline call failed, falling back to VADER: %s", e)

    # Fallback: VADER
    if SentimentIntensityAnalyzer is not None:
        try:
            _vader = SentimentIntensityAnalyzer()
            vs = _vader.polarity_scores(text)
            compound = vs.get('compound', 0.0)
            if compound >= 0.05:
                label = "Positive"
            elif compound <= -0.05:
                label = "Negative"
            else:
                label = "Neutral"
            score = abs(compound)
            return {"sentiment": label, "score": score, "label": label, "raw_label": "vader"}
        except Exception as e:
            logger.warning("VADER sentiment failed: %s", e)

    # Extremely conservative fallback
    return {"sentiment": "Neutral", "score": 0.5, "label": "Neutral", "raw_label": "none"}

def analyze_emotion(text: str, top_k=3):
    """
    Return dominant emotion and top scoring emotions.
    Tries HF emotion pipeline first, otherwise lexicon fallback.
    Returns dict: { dominant_emotion, top_emotions, raw }
    """
    pipe = get_emotion_pipeline()
    if pipe:
        try:
            results = pipe(text[:1024])[0]
            sorted_results = sorted(results, key=lambda x: x['score'], reverse=True)
            dominant_raw = sorted_results[0]['label'].lower()
            top = [(r['label'].lower(), float(r['score'])) for r in sorted_results[:top_k]]
            dominant = normalize_emotion_label(dominant_raw)
            top_norm = [(normalize_emotion_label(l), s) for l, s in top]
            return {"dominant_emotion": dominant, "top_emotions": top_norm, "raw": top}
        except Exception as e:
            logger.warning("HF emotion pipeline call failed: %s — falling back to lexicon.", e)

    # Lexicon fallback
    t = text.lower()
    scores = {k: 0 for k in EMOTION_KEYWORDS.keys()}
    for emo, kws in EMOTION_KEYWORDS.items():
        scores[emo] = sum(t.count(k) for k in kws)
    if all(v == 0 for v in scores.values()):
        return {"dominant_emotion": "neutral", "top_emotions": [("neutral", 1.0)], "raw": []}
    dominant = max(scores.items(), key=lambda x: x[1])[0]
    top = sorted([(k, float(v)) for k, v in scores.items()], key=lambda x: x[1], reverse=True)[:top_k]
    return {"dominant_emotion": dominant, "top_emotions": top, "raw": []}

def normalize_emotion_label(label: str) -> str:
    """Map model-specific emotion labels into a simpler set."""
    label = (label or "").lower()
    mapping = {
        "joy": "joy",
        "happiness": "joy",
        "happy": "joy",
        "sadness": "sadness",
        "sad": "sadness",
        "anger": "anger",
        "angry": "anger",
        "fear": "fear",
        "anxiety": "anxiety",
        "anxious": "anxiety",
        "neutral": "neutral",
        "surprise": "surprise",
        "love": "love",
        "disgust": "anger",
        "stress": "stress"
    }
    return mapping.get(label, label)

def psycholinguistic_features(text: str):
    p = preprocess_for_nlp(text)
    tokens = p["tokens"]
    tokens_nostop = p["tokens_nostop"]
    token_counts = Counter(tokens)

    num_tokens = max(len(tokens), 1)
    num_tokens_nostop = max(len(tokens_nostop), 1)

    self_focus_count = sum(token_counts[w] for w in SELF_FOCUSED_PRONOUNS)
    negation_count = sum(token_counts[w] for w in NEGATION_WORDS)
    cog_dist_count = sum(token_counts[w] for w in COGNITIVE_DISTORTIONS)
    negative_emotion_count = sum(1 for t in tokens if any(neg in t for neg in NEGATIVE_EMOTION_LEXICON))

    features = {
        "num_tokens": num_tokens,
        "num_tokens_nostop": num_tokens_nostop,
        "self_focus_ratio": self_focus_count / num_tokens,
        "negation_ratio": negation_count / num_tokens,
        "cog_distortion_ratio": cog_dist_count / num_tokens,
        "negative_emotion_ratio": negative_emotion_count / num_tokens
    }
    return features

def extract_features_for_model(text: str):
    """
    Aggregates sentiment, emotion, and psycholinguistic features into a single dict.
    Logs model raw outputs (non-identifying) to help debugging.
    """
    sentiment = analyze_sentiment(text)
    emotion = analyze_emotion(text)
    psych = psycholinguistic_features(text)

    features = {
        "sentiment_label": sentiment.get("label"),
        "sentiment_score": sentiment.get("score"),
        "dominant_emotion": emotion.get("dominant_emotion")
    }
    features.update(psych)

    # Debug logging: do not log the full user message in production
    logger.debug(
        "NLP features extracted: sentiment=%s (%.3f) raw=%s; emotion=%s; psych: neg_ratio=%.3f cog=%.3f self_focus=%.3f",
        features.get("sentiment_label"), features.get("sentiment_score"), sentiment.get("raw_label"),
        features.get("dominant_emotion"),
        features.get("negative_emotion_ratio"),
        features.get("cog_distortion_ratio"),
        features.get("self_focus_ratio")
    )

    return features