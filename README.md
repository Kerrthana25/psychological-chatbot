# Emotion-Aware Psycholinguistic Support Chatbot

This repository implements an emotion-aware psycholinguistic support chatbot built with Flask (backend) and a simple web frontend. It performs text preprocessing, sentiment and emotion detection (Hugging Face pipelines), psycholinguistic feature extraction, and stress-level classification. Responses are generated using templates or optionally via an LLM (gpt-4o-mini) when an API key is configured.

Important safety notes:
- This tool is NOT a medical device. It does not provide diagnoses or clinical advice.
- Crisis detection is heuristic. If a user is in immediate danger, encourage contacting local emergency services.
- Do not store personally identifiable information (PII) without consent.

Quick features
- Text preprocessing and psycholinguistic features
- Sentiment and emotion detection (Hugging Face pipelines)
- Stress-level classification via a saved model (scikit-learn RandomForest) or heuristic fallback
- Optionally uses an LLM (gpt-4o-mini) for supportive response generation (requires OPENAI_API_KEY)
- Frontend chat UI showing stress level, detected emotion, and safety messages

Quick start (local)
1. Create a Python virtual environment:
   python -m venv .venv
   source .venv/bin/activate

2. Install dependencies:
   pip install -r requirements.txt

3. Download NLTK data (first-run):
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

4. (Optional) Train the stress classifier:
   python train_stress_model.py --csv data/stress_dataset.csv

5. Set environment variables (example):
   cp .env.example .env
   # Edit .env to add OPENAI_API_KEY if you want LLM responses

6. Run the app:
   FLASK_ENV=development python app.py

API
- POST /api/chat
  Request JSON: { "message": "..." }
  Response JSON includes: response, stress_level, emotion, sentiment, psycholinguistic features, is_crisis, safety

Project structure
See repository root for a full file listing. Key files:
- app.py — Flask application (main entrypoint)
- nlp_utils.py — preprocessing, HF pipelines, psycholinguistic features
- stress_model.py — train/predict wrapper
- static/ — frontend assets (CSS, JS)
- templates/index.html — chat UI

If you'd like, I can:
- Provide a sample dataset (synthetic) for quick testing
- Prepare a Dockerfile and deployment instructions
- Expand the LLM prompt and safety filtering

License: add appropriate license in LICENSE file if needed.