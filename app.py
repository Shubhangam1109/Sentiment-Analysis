"""
============================================================
  Flask Web UI — Sentiment Analysis Dashboard
  File: app.py

  Run:  python app.py
  Open: http://localhost:5000
============================================================
"""

import os
import json
import time
import joblib
import numpy as np
from flask import Flask, render_template_string, request, jsonify
from flask_cors import CORS

# ── Try loading saved model ────────────────────────────────
MODEL_PATH = "outputs/best_model.pkl"
VEC_PATH   = "outputs/vectorizer.pkl"

try:
    _model      = joblib.load(MODEL_PATH)
    _vectorizer = joblib.load(VEC_PATH)
    MODEL_READY = True
    print(f"✅ Model loaded: {MODEL_PATH}")
except Exception as e:
    MODEL_READY = False
    print(f"⚠️  Could not load model ({e}). Run main.py first.")

# ── Optional: BERT zero-shot ───────────────────────────────
try:
    from bert_model import BERTSentimentClassifier
    _bert = BERTSentimentClassifier(zero_shot=True)
    _bert.load_zero_shot()
    BERT_READY = True
    print("✅ BERT Classifier loaded!")
except Exception as e:
    BERT_READY = False
    print(f"⚠️  BERT not available: {e}")

from data_preprocessing import TextPreprocessor
_preprocessor = TextPreprocessor()

LABEL_NAMES = ['negative', 'neutral', 'positive']
EMOJI_MAP   = {'negative': '👎', 'neutral': '🎯', 'positive': '👍'}
COLOR_MAP   = {'negative': '#ef4444', 'neutral': '#f59e0b', 'positive': '#22c55e'}

app = Flask(__name__)

# Enable CORS for all routes
CORS(app, resources={
    r"/predict": {"origins": "*"},
    r"/batch": {"origins": "*"},
    r"/status": {"origins": "*"}
})

# ─────────────────────────────────────────────
# Prediction logic
# ─────────────────────────────────────────────
def predict_sklearn(text: str) -> dict:
    clean    = _preprocessor.clean(text)
    vec      = _vectorizer.transform([clean])
    label_id = _model.predict(vec)[0]
    label    = LABEL_NAMES[label_id]
    confidence = {}
    if hasattr(_model, 'predict_proba'):
        proba = _model.predict_proba(vec)[0]
        confidence = {LABEL_NAMES[i]: round(float(p) * 100, 1) for i, p in enumerate(proba)}
    else:
        confidence = {l: (100.0 if l == label else 0.0) for l in LABEL_NAMES}
    
    # If all confidences are approximately equal (within 2%), return neutral
    conf_values = list(confidence.values())
    if len(conf_values) == 3 and abs(max(conf_values) - min(conf_values)) <= 2.0:
        label = "neutral"
    
    return {"label": label, "confidence": confidence, "emoji": EMOJI_MAP[label]}


def predict_bert(text: str) -> dict:
    result = _bert.predict(text)
    label  = result["sentiment"]
    # Confidence values already come as percentages from BERT
    conf   = {k: v for k, v in result["confidence"].items()}
    
    # If all confidences are approximately equal (within 2%), return neutral
    conf_values = list(conf.values())
    if len(conf_values) == 3 and abs(max(conf_values) - min(conf_values)) <= 2.0:
        label = "neutral"
    
    return {"label": label, "confidence": conf, "emoji": EMOJI_MAP[label]}


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE,
                                  model_ready=MODEL_READY,
                                  bert_ready=BERT_READY)


@app.route("/predict", methods=["POST"])
def predict():
    data  = request.get_json()
    text  = (data.get("text") or "").strip()
    mode  = data.get("mode", "bert")   # User's choice

    if not text:
        return jsonify({"error": "Empty text"}), 400

    t0 = time.time()
    try:
        if mode == "bert" and BERT_READY:
            result = predict_bert(text)
        elif mode == "sklearn" and MODEL_READY:
            result = predict_sklearn(text)
        elif BERT_READY:
            result = predict_bert(text)
        elif MODEL_READY:
            result = predict_sklearn(text)
        else:
            return jsonify({"error": "No model available. Run main.py first."}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    result["latency_ms"] = round((time.time() - t0) * 1000, 1)
    result["text"]       = text
    result["color"]      = COLOR_MAP[result["label"]]
    return jsonify(result)


@app.route("/batch", methods=["POST"])
def batch():
    data  = request.get_json()
    texts = data.get("texts", [])
    mode  = data.get("mode", "bert")

    if not texts or not isinstance(texts, list):
        return jsonify({"error": "Provide a JSON list of texts"}), 400

    results = []
    for text in texts[:50]:   # cap at 50
        text = str(text).strip()
        if not text:
            continue
        try:
            if mode == "bert" and BERT_READY:
                r = predict_bert(text)
            elif mode == "sklearn" and MODEL_READY:
                r = predict_sklearn(text)
            elif BERT_READY:
                r = predict_bert(text)
            elif MODEL_READY:
                r = predict_sklearn(text)
            else:
                r = {"error": "No model available"}
        except Exception as e:
            r = {"error": str(e)}
        r["text"] = text
        results.append(r)

    # Aggregate stats
    labels = [r.get("label") for r in results if "label" in r]
    counts = {l: labels.count(l) for l in LABEL_NAMES}
    return jsonify({"results": results, "counts": counts, "total": len(results)})


@app.route("/status")
def status():
    return jsonify({
        "sklearn_model": MODEL_READY,
        "bert_model":    BERT_READY,
        "labels":        LABEL_NAMES,
    })


# ─────────────────────────────────────────────
# HTML Template
# ─────────────────────────────────────────────
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SentimentAI — Professional Sentiment Analysis Dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
:root {
  --primary: #2563eb;
  --primary-dark: #1e40af;
  --bg: #f8fafc;
  --surface: #ffffff;
  --border: #e2e8f0;
  --text: #0f172a;
  --text-muted: #64748b;
  --positive: #16a34a;
  --neutral: #f59e0b;
  --negative: #dc2626;
}
body {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.6;
  min-height: 100vh;
}
header {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 1.5rem 2rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.header-left { display: flex; align-items: center; gap: 1rem; }
.logo {
  width: 48px; height: 48px;
  background: linear-gradient(135deg, var(--primary), var(--primary-dark));
  border-radius: 12px;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.5rem;
}
.logo-text h1 { font-size: 1.25rem; font-weight: 700; letter-spacing: -0.3px; }
.logo-text p { font-size: 0.7rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 1px; margin-top: 2px; }
.status { display: flex; gap: 0.75rem; }
.status-item {
  display: flex; align-items: center; gap: 0.4rem;
  padding: 0.4rem 0.8rem; border-radius: 99px;
  font-size: 0.72rem; font-weight: 600;
  text-transform: uppercase; letter-spacing: 0.5px; border: 1px solid;
}
.status-item.active { background: rgba(22,163,74,0.1); border-color: var(--positive); color: var(--positive); }
.status-item.inactive { background: rgba(220,38,38,0.1); border-color: var(--negative); color: var(--negative); }
main { max-width: 900px; margin: 2rem auto; padding: 0 1.5rem; }
.intro { margin-bottom: 2rem; }
.intro h2 { font-size: 1.8rem; margin-bottom: 0.5rem; font-weight: 700; }
.intro p { color: var(--text-muted); font-size: 0.95rem; }
.tabs { display: flex; gap: 0.5rem; margin-bottom: 2rem; border-bottom: 1px solid var(--border); }
.tab-btn {
  padding: 1rem 1.5rem; border: none; background: none;
  cursor: pointer; font-weight: 500; color: var(--text-muted);
  border-bottom: 2px solid transparent; transition: all 0.2s;
  font-family: 'Inter', sans-serif; font-size: 0.95rem;
}
.tab-btn.active { color: var(--primary); border-bottom-color: var(--primary); }
.tab-btn:hover { color: var(--text); }
.card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 10px; padding: 2rem; margin-bottom: 1.5rem;
  box-shadow: 0 1px 3px rgba(0,0,0,0.1);
}
.card-title {
  font-size: 0.85rem; text-transform: uppercase;
  letter-spacing: 1px; color: var(--text-muted);
  margin-bottom: 1rem; font-weight: 600;
}
textarea {
  width: 100%; min-height: 150px; padding: 1rem;
  border: 1px solid var(--border); border-radius: 8px;
  font-family: 'Inter', sans-serif; font-size: 0.95rem;
  resize: vertical; transition: border-color 0.2s;
}
textarea:focus { outline: none; border-color: var(--primary); box-shadow: 0 0 0 3px rgba(37,99,235,0.1); }
.input-group { position: relative; margin-bottom: 1.5rem; }
.char-count { position: absolute; bottom: 0.75rem; right: 1rem; font-size: 0.75rem; color: var(--text-muted); }
.model-selection { display: flex; align-items: center; gap: 1rem; margin: 1.5rem 0; }
.model-label { font-weight: 600; color: var(--text-muted); text-transform: uppercase; font-size: 0.85rem; }
.model-btn {
  padding: 0.5rem 1rem; border: 1.5px solid var(--border);
  background: transparent; border-radius: 6px; cursor: pointer;
  font-weight: 500; font-size: 0.85rem; transition: all 0.2s; color: var(--text-muted);
}
.model-btn:hover { border-color: var(--primary); color: var(--primary); }
.model-btn.active { background: var(--primary); border-color: var(--primary); color: white; }
.button-group { display: flex; gap: 1rem; margin-top: 1.5rem; }
.btn {
  padding: 0.75rem 1.5rem; border: none; border-radius: 8px;
  font-weight: 600; cursor: pointer; transition: all 0.2s;
  font-family: 'Inter', sans-serif; font-size: 0.95rem;
}
.btn-primary {
  background: var(--primary); color: white;
  box-shadow: 0 4px 12px rgba(37,99,235,0.3);
}
.btn-primary:hover:not(:disabled) {
  background: var(--primary-dark); box-shadow: 0 6px 16px rgba(37,99,235,0.4);
  transform: translateY(-1px);
}
.btn-secondary { background: var(--border); color: var(--text); }
.btn-secondary:hover:not(:disabled) { background: #cbd5e1; }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.result-box {
  display: none; background: var(--surface); border-radius: 10px;
  border-left: 4px solid; padding: 2rem; margin: 1.5rem 0;
  animation: slideIn 0.3s ease;
}
@keyframes slideIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
.result-header { display: flex; align-items: center; gap: 1rem; margin-bottom: 1.5rem; }
.result-emoji { font-size: 3rem; }
.result-label { font-size: 2rem; font-weight: 700; text-transform: capitalize; }
.result-model { font-size: 0.8rem; color: var(--text-muted); margin-top: 0.3rem; }
.confidence-bars { display: flex; flex-direction: column; gap: 1rem; }
.confidence-row { display: grid; grid-template-columns: 80px 1fr 60px; gap: 1rem; align-items: center; }
.conf-label { text-transform: capitalize; font-weight: 600; font-size: 0.85rem; color: var(--text-muted); }
.conf-bar { height: 8px; background: #e2e8f0; border-radius: 4px; overflow: hidden; }
.conf-fill { height: 100%; border-radius: 4px; transition: width 0.5s cubic-bezier(0.4,0,0.2,1); }
.conf-value { font-weight: 600; font-size: 0.85rem; text-align: right; }
.latency { margin-top: 1rem; font-size: 0.8rem; color: var(--text-muted); }
.error-message {
  background: rgba(220,38,38,0.1); border: 1px solid rgba(220,38,38,0.3);
  color: var(--negative); padding: 1rem; border-radius: 8px;
  margin-top: 1rem; font-size: 0.9rem;
}
.batch-results { display: flex; flex-direction: column; gap: 0.75rem; margin-top: 1rem; }
.batch-item {
  display: grid; grid-template-columns: 1fr auto auto;
  gap: 1rem; align-items: center; padding: 0.75rem 1rem;
  background: #f1f5f9; border-radius: 8px; border: 1px solid var(--border);
  animation: slideIn 0.3s ease;
}
.batch-text { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.badge {
  padding: 0.3rem 0.7rem; border-radius: 99px;
  font-size: 0.75rem; font-weight: 600;
  text-transform: uppercase; letter-spacing: 0.5px;
}
.badge.positive { background: rgba(22,163,74,0.15); color: var(--positive); }
.badge.negative { background: rgba(220,38,38,0.15); color: var(--negative); }
.badge.neutral { background: rgba(245,158,11,0.15); color: var(--neutral); }
.batch-emoji { font-size: 1.3rem; }
.summary-box {
  display: none; background: var(--surface);
  border: 1px solid var(--border); border-radius: 10px;
  padding: 1.5rem; margin-bottom: 1.5rem;
}
.summary-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 1.5rem; text-align: center; }
.stat-item { padding: 1rem; }
.stat-number { font-size: 2rem; font-weight: 700; line-height: 1; }
.stat-label { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.5px; color: var(--text-muted); margin-top: 0.5rem; }
.spinner {
  display: inline-block; width: 16px; height: 16px;
  border: 2px solid rgba(0,0,0,0.1); border-top-color: var(--primary);
  border-radius: 50%; animation: spin 0.7s linear infinite;
  margin-right: 0.5rem; vertical-align: middle;
}
@keyframes spin { to { transform: rotate(360deg); } }
.tab-content { display: none; }
.tab-content.active { display: block; }
</style>
</head>
<body>
<header>
<div class="header-left">
<div class="logo">🧠</div>
<div class="logo-text">
<h1>SentimentAI</h1>
<p>Analysis Dashboard</p>
</div>
</div>
<div class="status">
<div class="status-item {{ 'active' if model_ready else 'inactive' }}">
{{ '● ML MODEL' if model_ready else '○ ML OFFLINE' }}
</div>
<div class="status-item {{ 'active' if bert_ready else 'inactive' }}">
{{ '● BERT' if bert_ready else '○ BERT OFFLINE' }}
</div>
</div>
</header>
<main>
<div class="intro">
<h2>Sentiment Analysis</h2>
<p>Classify text as <strong>positive</strong>, <strong>neutral</strong>, or <strong>negative</strong> using advanced NLP models.</p>
</div>
<div class="tabs">
<button class="tab-btn active" onclick="switchTab('single')">Single Text</button>
<button class="tab-btn" onclick="switchTab('batch')">Batch Analysis</button>
</div>
<div id="single" class="tab-content active">
<div class="card">
<div class="card-title">Text Input</div>
<div class="input-group">
<textarea id="single-input" placeholder="Enter your text here..." maxlength="2000" oninput="updateCount(this, 'single-count')"></textarea>
<span class="char-count" id="single-count">0 / 2,000</span>
</div>
<div class="model-selection">
<span class="model-label">Model:</span>
<button class="model-btn" id="ml-btn" onclick="setModel('sklearn')" {{ '' if model_ready else 'disabled' }}>ML Ensemble</button>
<button class="model-btn active" id="bert-btn" onclick="setModel('bert')">BERT</button>
</div>
<div class="button-group">
<button class="btn btn-primary" id="analyze-btn" onclick="analyzeSingle()">Analyze</button>
<button class="btn btn-secondary" onclick="clearSingle()">Clear</button>
</div>
</div>
<div id="result" class="result-box"></div>
<div id="error"></div>
</div>
<div id="batch" class="tab-content">
<div class="card">
<div class="card-title">Batch Input</div>
<p style="color: var(--text-muted); margin-bottom: 1rem; font-size: 0.9rem;">Enter one text per line (max 50 items)</p>
<div class="input-group">
<textarea id="batch-input" style="min-height: 200px;" placeholder="Great product!&#10;Terrible service.&#10;It was ok." maxlength="10000" oninput="updateCount(this, 'batch-count')"></textarea>
<span class="char-count" id="batch-count">0 / 10,000</span>
</div>
<div class="model-selection">
<span class="model-label">Model:</span>
<button class="model-btn" id="batch-ml-btn" onclick="setBatchModel('sklearn')" {{ '' if model_ready else 'disabled' }}>ML Ensemble</button>
<button class="model-btn active" id="batch-bert-btn" onclick="setBatchModel('bert')">BERT</button>
</div>
<button class="btn btn-primary" id="batch-btn" style="margin-top: 1.5rem;" onclick="analyzeBatch()">Analyze All</button>
</div>
<div id="batch-error"></div>
<div id="summary" class="summary-box"></div>
<div id="batch-results"></div>
</div>
</main>
<script>
let currentModel = 'bert';
let batchModel = 'bert';
function switchTab(name) {
  document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById(name).classList.add('active');
  event.target.classList.add('active');
}
function setModel(m) {
  currentModel = m;
  document.getElementById('ml-btn').classList.toggle('active', m === 'sklearn');
  document.getElementById('bert-btn').classList.toggle('active', m === 'bert');
}
function setBatchModel(m) {
  batchModel = m;
  document.getElementById('batch-ml-btn').classList.toggle('active', m === 'sklearn');
  document.getElementById('batch-bert-btn').classList.toggle('active', m === 'bert');
}
function updateCount(el, countId) {
  document.getElementById(countId).textContent = el.value.length.toLocaleString() + ' / ' + parseInt(el.maxLength).toLocaleString();
}
function clearSingle() {
  document.getElementById('single-input').value = '';
  document.getElementById('single-count').textContent = '0 / 2,000';
  document.getElementById('result').style.display = 'none';
  document.getElementById('error').innerHTML = '';
}
async function analyzeSingle() {
  const text = document.getElementById('single-input').value.trim();
  if (!text) return;
  const btn = document.getElementById('analyze-btn');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Analyzing...';
  document.getElementById('error').innerHTML = '';
  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, mode: currentModel})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    showResult(data);
  } catch (e) {
    document.getElementById('error').innerHTML = `<div class="error-message">Error: ${e.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.innerHTML = 'Analyze';
  }
}
function showResult(d) {
  const colorMap = {positive: 'var(--positive)', negative: 'var(--negative)', neutral: 'var(--neutral)'};
  const emojiMap = {positive: '👍', negative: '👎', neutral: '🎯'};
  const color = colorMap[d.label];
  const emoji = emojiMap[d.label];
  const bars = ['negative', 'neutral', 'positive'].map(l => {
    const pct = d.confidence[l] || 0;
    const clr = colorMap[l];
    return `<div class="confidence-row"><div class="conf-label">${l}</div><div class="conf-bar"><div class="conf-fill" style="width: ${pct}%; background: ${clr};"></div></div><div class="conf-value" style="color: ${clr};">${pct.toFixed(1)}%</div></div>`;
  }).join('');
  const resultEl = document.getElementById('result');
  resultEl.style.borderLeftColor = color;
  resultEl.innerHTML = `<div class="result-header"><span class="result-emoji">${emoji}</span><div><div class="result-label" style="color: ${color};">${d.label}</div><div class="result-model">Model: ${currentModel === 'bert' ? 'BERT' : 'ML Ensemble'}</div></div></div><div class="confidence-bars">${bars}</div>${d.latency_ms ? `<div class="latency">⚡ ${d.latency_ms}ms</div>` : ''}`;
  resultEl.style.display = 'block';
}
async function analyzeBatch() {
  const texts = document.getElementById('batch-input').value.split('\\n').map(t => t.trim()).filter(Boolean);
  if (!texts.length) return;
  const btn = document.getElementById('batch-btn');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Analyzing...';
  document.getElementById('batch-error').innerHTML = '';
  try {
    const res = await fetch('/batch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({texts, mode: batchModel})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    showBatchResults(data);
  } catch (e) {
    document.getElementById('batch-error').innerHTML = `<div class="error-message">Error: ${e.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.innerHTML = 'Analyze All';
  }
}
function showBatchResults(data) {
  const colorMap = {positive: 'var(--positive)', negative: 'var(--negative)', neutral: 'var(--neutral)'};
  const emojiMap = {positive: '👍', negative: '👎', neutral: '🎯'};
  const summary = document.getElementById('summary');
  const counts = data.counts || {};
  summary.innerHTML = `<div class="card-title">Summary</div><div class="summary-stats"><div class="stat-item"><div class="stat-number" style="color: var(--positive);">${counts.positive || 0}</div><div class="stat-label">Positive</div></div><div class="stat-item"><div class="stat-number" style="color: var(--neutral);">${counts.neutral || 0}</div><div class="stat-label">Neutral</div></div><div class="stat-item"><div class="stat-number" style="color: var(--negative);">${counts.negative || 0}</div><div class="stat-label">Negative</div></div><div class="stat-item"><div class="stat-number">${data.total}</div><div class="stat-label">Total</div></div></div>`;
  summary.style.display = 'block';
  const results = (data.results || []).map(r => {
    if (r.error) return `<div class="batch-item"><span>${r.text}</span><span style="color: var(--negative);">Error</span></div>`;
    return `<div class="batch-item"><span class="batch-text" title="${r.text}">${r.text}</span><span class="badge ${r.label}">${r.label}</span><span class="batch-emoji">${emojiMap[r.label]}</span></div>`;
  }).join('');
  document.getElementById('batch-results').innerHTML = `<div class="batch-results">${results}</div>`;
}
document.addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.ctrlKey) analyzeSingle();
});
</script>
</body>
</html>"""

# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug = os.getenv("DEBUG", "False").lower() == "true"
    print("\n" + "█"*50)
    print("  🌐  SentimentAI Web Dashboard")
    print(f"  http://localhost:{port}")
    print("█"*50 + "\n")
    app.run(debug=debug, host="0.0.0.0", port=port)
