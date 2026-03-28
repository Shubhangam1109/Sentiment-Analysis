# 🚀 Deployment Guide: SentimentAI on Netlify + Railway

This guide will help you deploy **SentimentAI** to production:
- **Frontend**: Netlify (static site)
- **Backend API**: Railway (Python server)

---

## ⚡ Quick Start (5 minutes)

### Part 1: Deploy Backend to Railway

1. **Create Railway Account**
   - Go to https://railway.app
   - Sign up with GitHub

2. **Create New Project**
   - Click "New Project"
   - Select "Deploy from GitHub"
   - Connect your GitHub repository

3. **Configure Environment**
   - In Railway Dashboard, go to Variables
   - Add: `DEBUG=False`
   - Database/model files are built into your repository

4. **Get Your Backend URL**
   - Railway assigns a URL like: `https://sentiment-backend.railway.app`
   - Copy this URL

### Part 2: Deploy Frontend to Netlify

1. **Create `netlify.toml`** (already included in this repo)

2. **Connect GitHub to Netlify**
   - Go to https://netlify.app
   - Click "New site from Git"
   - Select your GitHub repository
   - Set Build Command: `echo "Building..."`
   - Set Publish Directory: `public`

3. **Update API Endpoint**
   - Go to [public/index.html](public/index.html)
   - Find the `API_URL` configuration:
   ```javascript
   const API_URL = window.location.hostname === 'localhost' 
     ? 'http://localhost:5000'
     : 'https://YOUR-RAILWAY-URL-HERE.railway.app';
   ```
   - Replace `YOUR-RAILWAY-URL-HERE` with your Railway backend URL
   - Save and deploy

4. **Deploy**
   - Netlify automatically deploys when you push to main branch
   - OR manually trigger deploy in Netlify Dashboard

---

## 📋 File Structure

```
sentimentai/
├── app.py                   # Flask backend with CORS
├── Procfile                # Railway deployment config
├── requirements-prod.txt   # Python dependencies
├── data_preprocessing.py   # Text preprocessing
├── bert_model.py          # BERT classifier
├── model_training.py      # ML model training
├── outputs/               # Saved models
│   ├── best_model.pkl
│   └── vectorizer.pkl
├── public/
│   └── index.html         # Frontend (static site)
└── netlify.toml          # Netlify config
```

---

## 🔧 Environment Variables

### Railway
- `PORT`: Automatically set (default: 5000)
- `DEBUG`: Set to `False` for production

### Netlify (Context Variables)
- `BACKEND_URL`: Set in netlify.toml
- Example: `https://sentiment-backend.railway.app`

---

## ✅ Testing

### Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Run locally
python app.py

# Open browser
http://localhost:5000
```

### Production Testing
1. Open your Netlify site URL
2. Enter sample text
3. Click "Analyze" 
4. Verify connection to backend API

---

## 🚨 Troubleshooting

### CORS Errors
- ✅ Already fixed with `Flask-CORS` in `app.py`
- If still seeing errors, check:
  - Backend API URL is correct in `public/index.html`
  - Railway app is running

### Models Not Loading
- Ensure `outputs/best_model.pkl` and `outputs/vectorizer.pkl` exist
- Check Railway logs: Dashboard → Your App → Logs

### Slow Response Time
- First request may be slow (~10-15s) due to BERT model loading
- Subsequent requests are faster (~1-2s)

---

## 📊 Model Info

### Default Model: BERT
- **DistilBERT-SST2** (HuggingFace)
- Zero-shot classification
- ~90% accuracy on sentiment data
- Cold start: ~10-15s, Warm start: ~1-2s

### Alternative: ML Ensemble
- Gradient Boosting (best performer)
- ~44% accuracy on custom data
- Always fast (~50-100ms)
- Fallback if BERT unavailable

---

## 🔐 Security Notes

- CORS is enabled for all origins (suitable for public demo)
- For production, restrict CORS to your domain:
  ```python
  CORS(app, resources={
      r"/predict": {"origins": ["https://yourdomain.com"]},
      r"/batch": {"origins": ["https://yourdomain.com"]}
  })
  ```

---

## 📈 Scaling Tips

1. **Add Caching**: Redis for frequent predictions
2. **Load Balancing**: Railway scales automatically
3. **CDN**: Netlify Edge caching for assets
4. **Database**: Add PostgreSQL for analytics

---

## 🆘 Need Help?

- **Netlify Docs**: https://docs.netlify.com
- **Railway Docs**: https://docs.railway.app
- **Flask-CORS**: https://flask-cors.readthedocs.io

---

## 📝 License & Attribution

This project uses:
- Flask (Python web framework)
- Scikit-learn (ML models)
- HuggingFace Transformers (BERT)
- Netlify (Frontend hosting)
- Railway (Backend hosting)

Enjoy your production-ready sentiment analyzer! 🎉
