# Step-by-Step Guide: Deploying Streamlit App & Getting a Shareable URL

This guide provides step-by-step instructions to deploy your **Loan Collection Analysis Streamlit App** to the cloud and get a public shareable link (URL) for free.

---

## Option 1: Streamlit Community Cloud (Recommended — Free & Easiest)

Streamlit Community Cloud lets you deploy, manage, and share your Streamlit apps directly from your GitHub repository for free.

### Step 1: Prepare Your Project Repository
Ensure your repository structure has the necessary app files in the root or a subfolder (like `streamlit/`):

```text
streamlit/
├── app.py                      # Main entrypoint file
├── requirements.txt            # Python dependencies
├── compliance.py
├── data_loader.py
├── rules.py
├── ml_pipeline.py
├── llm_pipeline.py
├── load_llm.py
├── utils.py
├── rules.py
├── ml_pipeline.py
├── llm_pipeline.py
├── load_llm.py
├── utils.py
├── models/                     # Trained .joblib models (profanity.joblib, compliance_events.joblib)
└── Loan_Collection_Conversations/
```

### Model Handling Strategy for Cloud Deployment

1. **Lightweight ML Models (`.joblib` ~ 10 MB):**
   - Stored directly in `streamlit/models/` and pushed to GitHub.
2. **Large Qwen GGUF Model (`qwen2.5-1.5b-instruct-q4_k_m.gguf` ~ 1.1 GB):**
   - GitHub has a 100 MB file limit, so large `.gguf` binaries are **not** committed to Git.
   - **Auto-Download Enabled:** `load_llm.py` automatically detects if the GGUF model is missing locally and downloads it seamlessly from Hugging Face Hub (`Qwen/Qwen2.5-1.5B-Instruct-GGUF`) on app startup!

Verify your `requirements.txt` contains:
```text
streamlit>=1.30.0
pandas>=2.0.0
scikit-learn>=1.3.0
joblib>=1.3.0
python-dotenv>=1.0.0
huggingface_hub>=0.20.0
```


---

### Step 2: Push Code to GitHub
1. Create a public or private repository on GitHub (e.g., `loan-collection-analysis`).
2. Push your project code to GitHub:
   ```bash
   git init
   git add .
   git commit -m "Add Streamlit app and models"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   git push -u origin main
   ```

---

### Step 3: Sign Up for Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/).
2. Click **Continue with GitHub** to sign in with your GitHub account.

---

### Step 4: Deploy the App
1. On your Streamlit Cloud dashboard, click the **"New app"** button (top right).
2. Select **"Use existing repo"**.
3. Fill in the deployment details:
   - **Repository:** `YOUR_USERNAME/YOUR_REPO_NAME`
   - **Branch:** `main`
   - **Main file path:** `streamlit/app.py` (or `app.py` if in root)
   - **App URL:** Customize your subdomain (e.g., `loan-analyzer-fatakpay.streamlit.app`)
4. Click **Deploy!**

---

### Step 5: Configure Secrets (If using OpenAI / LLM APIs)
If your app uses API keys (e.g., `OPENAI_API_KEY`):
1. In your deployed app's bottom-right corner, click **Settings** -> **Secrets**.
2. Add your environment variables in TOML format:
   ```toml
   OPENAI_API_KEY = "sk-..."
   ```
3. Click **Save**. The app will automatically restart and load the keys.

---

### Step 6: Access & Share Your Live App URL
Once the build completes (usually ~1-2 minutes), your app is live!

Your shareable URL will look like:
👉 **`https://your-app-name.streamlit.app`**

Anyone with this URL can open and interact with your web application in their browser!

---

## Option 2: Deploy on Hugging Face Spaces (Free Alternative)

Hugging Face Spaces provides free hosting with native Streamlit SDK support.

1. Go to [huggingface.co/spaces](https://huggingface.co/spaces) and click **Create new Space**.
2. Set Space name (e.g., `loan-collection-analyzer`).
3. Select **Streamlit** as the Space SDK.
4. Choose **Public** visibility and click **Create Space**.
5. Upload your files (`app.py`, `requirements.txt`, `models/`, etc.) or push via Git.
6. Your app will automatically build and publish at:
   👉 `https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME`

---

## Option 3: Instant Local Sharing via Localtunnel (No Cloud Push Required)

If you want to share a live URL of your app running on your local machine instantly without pushing code to GitHub:

1. **Run Streamlit app locally:**
   ```bash
   cd streamlit
   streamlit run app.py
   ```
2. **Open a second terminal window and run localtunnel:**
   ```bash
   npx localtunnel --port 8501
   ```
3. Copy the generated URL:
   👉 `https://random-subdomain.loca.lt`
4. Share this link with anyone while your local machine remains running!

---

## Troubleshooting Common Deployment Issues

| Issue | Cause | Solution |
|---|---|---|
| `ModuleNotFoundError` | Missing package in `requirements.txt` | Add the missing package name to `streamlit/requirements.txt` and commit. |
| `FileNotFoundError` for models | Wrong relative path | Ensure paths in code use `Path(__file__).parent / "models"` instead of hardcoded absolute paths. |
| Memory Limit Exceeded | Model files too large | Ensure `.joblib` models are compressed (`joblib.dump(..., compress=3)`). |
| App Sleeping | Streamlit Cloud inactivity | Streamlit Cloud puts inactive free apps to sleep; clicking the link will wake it up automatically. |

---

## Summary Checklist for Deployment

- [x] Application code isolated in `streamlit/` folder
- [x] `requirements.txt` present with all imports listed
- [x] Model artifacts (`.joblib`) pushed to repository
- [x] Relative file paths used in `app.py`
- [x] Shareable URL generated (e.g., `https://loan-analyzer.streamlit.app`)
