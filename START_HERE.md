# 🚀 SentimentAI - Deployment & Access Guide

Your **production-ready** sentiment analysis project is ready to deploy or run locally!

---

## ⚡ Option 1: Run Locally (Instant Access)

### Start the Backend
```bash
cd c:\Users\Shubhangam\Downloads\files
python app.py
```

**Expected Output:**
```
██████████████████████████████████████████████
  🌐  SentimentAI Web Dashboard
  http://localhost:5000
██████████████████████████████████████████████

 * Running on http://127.0.0.1:5000
```

### Open in Browser
```
http://localhost:5000
```

**Features Available:**
- ✅ Single text sentiment analysis
- ✅ Batch analysis (multiple texts)
- ✅ Model selection (BERT / ML Ensemble)
- ✅ Confidence visualization
- ✅ Real-time emoji feedback (👎 👍 🎯)
- ✅ Character count & latency metrics

---

## 🌐 Option 2: Deploy to Cloud (Public Access)

Your app is configured for **Netlify + Railway** deployment. Follow the quick steps below:

### Step 1: Create GitHub Repository
```bash
cd c:\Users\Shubhangam\Downloads\files

# Initialize Git
git init

# Add all files
git add .

# Commit
git commit -m "SentimentAI production deployment"

# Create repo on github.com and push
git remote add origin https://github.com/YOUR-USERNAME/sentimentai.git
git branch -M main
git push -u origin main
```

### Step 2: Deploy Backend to Railway (5 min)

1. **Sign up**: https://railway.app (free tier)
2. **Create new project**
3. **Deploy from GitHub** → Select your repository
4. **Railway auto-detects:**
   - ✅ `Procfile` (runs: `gunicorn app:app`)
   - ✅ `requirements-prod.txt` (installs dependencies)
5. **Add Environment Variable:**
   - `DEBUG=False`
6. **Copy your URL** (e.g., `https://sentimentai-backend-xyz.railway.app`)

### Step 3: Deploy Frontend to Netlify (5 min)

1. **Sign up**: https://netlify.app (free, connects to GitHub)
2. **Create new site from Git** → Select your repository
3. **Configure:**
   - **Build command**: `echo "Ready to deploy"`
   - **Publish directory**: `public`
   - **Netlify auto-detects** `netlify.toml`

4. **Update Backend URL** (critical step):
   - Edit `public/index.html`
   - Find line ~282:
   ```javascript
   const API_URL = window.location.hostname === 'localhost' 
     ? 'http://localhost:5000'
     : 'https://YOUR-RAILWAY-URL.railway.app';  // ← Replace this
   ```
   - Replace with actual Railway URL from Step 2
   - Push to GitHub:
   ```bash
   git add public/index.html
   git commit -m "Update production API URL"
   git push
   ```
   - Netlify auto-redeploys

5. **Your site is live!** 🎉
   - Copy your Netlify URL (e.g., `https://sentimentai.netlify.app`)
   - Share with anyone!

---

## 🎯 Summary: What You Get

### Locally (Option 1)
- **URL**: `http://localhost:5000`
- **Access**: Only on your computer
- **Setup time**: 30 seconds
- **Cost**: Free
- **Models**: All loaded (BERT + ML Ensemble)

### Cloud Deployed (Option 2)
- **Frontend URL**: `https://yoursite.netlify.app`
- **Backend URL**: `https://sentimentai-backend.railway.app`
- **Access**: Public, shareable link
- **Setup time**: 15 minutes
- **Cost**: Free tier available, scales as needed
- **Performance**: CDN-cached frontend, containerized backend

---

## 🧪 Testing

### Test Locally
```bash
# Backend running at http://localhost:5000
# Frontend auto-uses http://localhost:5000
# Just open browser and test!
```

### Test in Production (after deployment)
```bash
# Browser: https://yoursite.netlify.app
# Try: "I love this!" → Should show 👍 Positive
```

### Test API Directly
```bash
curl -X POST http://localhost:5000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"text\": \"I love this!\", \"mode\": \"bert\"}"

# Response:
# {
#   "label": "positive",
#   "confidence": {"negative": 5, "neutral": 10, "positive": 85},
#   "emoji": "👍"
# }
```

---

## 📊 Project Files

### Core Application
- **`app.py`** - Flask backend with 500+ lines
  - CORS enabled for cross-origin requests
  - `/predict` - Single sentiment analysis
  - `/batch` - Batch processing
  - `/status` - Health check
  - **Port**: Dynamic (dev: 5000, prod: Railway-assigned)

- **`public/index.html`** - Professional frontend
  - Dark/light theme toggle
  - Real-time confidence visualization
  - Batch analysis support
  - **Size**: ~200 KB standalone
  - **Deploy to**: Netlify

### Machine Learning
- **`bert_model.py`** - DistilBERT-SST2 (zero-shot)
  - ~90% accuracy
  - Semantic understanding
  - 10-15s cold start, 1-2s warm

- **Models & Data**
  - `outputs/best_model.pkl` - Gradient Boosting (backup)
  - `outputs/vectorizer.pkl` - TfidfVectorizer
  - Historical training data in CSV files

### Configuration Files
- **`Procfile`** - Railway deployment config
- **`netlify.toml`** - Netlify build settings
- **`requirements-prod.txt`** - Production dependencies
- **`setup.bat`** - Automated local setup
- **`.gitignore`** - Version control rules

### Documentation
- **`DEPLOYMENT.md`** - 220+ line detailed guide
- **`PRODUCTION_READY.md`** - Architecture & features
- **`README.md`** - Project overview

---

## 🔗 Useful Links

| Resource | URL |
|----------|-----|
| **GitHub** | https://github.com/YOUR-USERNAME/sentimentai |
| **Netlify Frontend** | https://sentimentai.netlify.app (after deployment) |
| **Railway Backend** | https://sentimentai-backend.railway.app (after deployment) |
| **Railway Dashboard** | https://railway.app/dashboard |
| **Netlify Dashboard** | https://app.netlify.com |

---

## ⚠️ Troubleshooting

### "ModuleNotFoundError" when running locally
```bash
# Install dependencies
pip install -r requirements.txt
pip install flask-cors

# Then run
python app.py
```

### "Connection refused" in production
- Check Railway backend is running (Dashboard → Logs)
- Verify `public/index.html` has correct backend URL
- Wait 30s for Railway cold start

### Slow first request
- Normal! BERT model loads on first request (10-15s)
- Subsequent requests are fast (1-2s)
- Use ML Ensemble model for instant responses

### CORS errors
- Already fixed in `app.py` (line 50-54)
- If issues persist, verify Railway environment

---

## 🎯 Next Steps

1. **Immediately**: Run locally with `python app.py`
2. **In 5 minutes**: Push to GitHub
3. **In 15 minutes**: Deploy to Railway + Netlify
4. **Done**: Share public URL with anyone!

---

## 📞 Quick Reference

```bash
# Local development
python app.py               # Start backend at http://localhost:5000

# GitHub setup
git init
git add .
git commit -m "Initial commit"
git push origin main

# Check deployment status
curl https://your-backend.railway.app/status
curl https://your-site.netlify.app

# View logs
# Railway: Dashboard > Logs
# Netlify: Site Settings > Deploy Log
```

---

**Your app is production-ready! Deploy now or run locally. Your choice!** 🚀

Choose your path above and start! Questions? See `DEPLOYMENT.md` for detailed troubleshooting.
