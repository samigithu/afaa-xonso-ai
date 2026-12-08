# 🇪🇹 Afaa Xonso (Konso) AI Writing & Learning Platform

An open-source AI writing assistant, spellchecker, trilingual dictionary, and interactive learning platform for **Afaa Xonso (`kxc`)**, an East Cushitic language spoken in southern Ethiopia.

Because Afaa Xonso is a low-resource language, this platform uses a **Hybrid Neuro-Symbolic Architecture**—combining deterministic orthography rules and fuzzy matching with Retrieval-Augmented Generation (RAG) grounded in verified educational texts.

---

## ✨ Features

* **✍️ Smart Writing & Orthography Checker:** Validates text against standard Afaa Xonso Latin orthography, flags non-standard letters (`g`, `v`, `z`), and detects vowel-length (`a` vs. `aa`) and consonant-gemination (`l` vs. `ll`, `t` vs. `tt`) errors.
* **🤖 Curriculum-Grounded AI Tutor:** Explains grammar, translates sentences, and generates examples grounded strictly in verified dictionary and textbook data to prevent hallucinations.
* **📖 Trilingual Dictionary Search:** Instant lookup across **3,100+ entries** in **English**, **Afaa Xonso**, and **Amharic** with parts of speech and school subject tags.
* **📚 Grade 1 Interactive Lessons:** Structured reading passages (*Torra dakkaysatama*) and dialogues across **30 curriculum units (*Tappa 1–30*)**.
* **💬 Telegram Bot:** Direct chat and inline mode for dictionary lookup, spelling checks, and grounded AI translation/grammar help.

---

## 🏗️ Architecture & Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Data Engineering** | Python, `PyMuPDF` (`fitz`) | Two-column bounding-box cropping, font-style span filtering, and Unicode script separation |
| **Spellcheck Engine** | `RapidFuzz` (`WRatio`) | Frequency-weighted fuzzy matching for spelling and gemination suggestions |
| **AI Reasoning (RAG)** | Google `google-genai` (Gemini) | Context-grounded tutoring via the Gemini API |
| **Web Frontend** | `Streamlit` | Interactive web UI with cached data loading and secret management |
| **Telegram Bot** | `python-telegram-bot` | Direct chat, inline dictionary/tutor results, callback actions, SQLite query cache |

---

## 📂 Repository Structure

```text
├── .devcontainer/devcontainer.json       # Dev container config (runs Streamlit on port 8501)
├── streamlit_app.py                      # Streamlit web app & RAG pipeline
├── telegram_bot.py                       # Telegram bot (chat + inline mode + health server)
├── requirements.txt                      # Python dependencies
├── afaa_xonso_dictionary_final.json      # Cleaned English–Afaa Xonso–Amharic dictionary dataset
├── afaa_xonso_grade1_corpus.json         # Structured Grade 1 curriculum passages (Tappa 1–30)
└── README.md                             # Project documentation
```

---

## 🚀 Local Setup

### 1. Clone the repository
```bash
git clone https://github.com/samigithu/afaa-xonso-ai.git
cd afaa-xonso-ai
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment

#### Streamlit web app
The app reads `GEMINI_API_KEY` from Streamlit secrets or environment variables.

Create `.streamlit/secrets.toml`:
```toml
GEMINI_API_KEY = "your_google_ai_studio_api_key"
```

Or set an environment variable:
```bash
# PowerShell
$env:GEMINI_API_KEY="your_google_ai_studio_api_key"

# bash
export GEMINI_API_KEY="your_google_ai_studio_api_key"
```

#### Telegram bot
The Telegram bot requires these environment variables:

| Variable | Required | Purpose |
| :--- | :---: | :--- |
| `TELEGRAM_BOT_TOKEN` | Yes | Telegram Bot API token |
| `GEMINI_API_KEY` | Recommended | Enables grounded AI translation/grammar responses |
| `RENDER_EXTERNAL_URL` | No | Public URL used by the keep-alive ping (Render deployments) |
| `PORT` | No | Health-check server port (default: `10000`) |

Example (PowerShell):
```powershell
$env:TELEGRAM_BOT_TOKEN="your_telegram_bot_token"
$env:GEMINI_API_KEY="your_google_ai_studio_api_key"
```

Example (bash):
```bash
export TELEGRAM_BOT_TOKEN="your_telegram_bot_token"
export GEMINI_API_KEY="your_google_ai_studio_api_key"
```

### 4. Run the web app
```bash
streamlit run streamlit_app.py
```

### 5. Run the Telegram bot
```bash
python telegram_bot.py
```

The bot starts long-polling, creates/uses a local `inline_cache.db` for inline query context, and serves a basic health endpoint on `PORT`.

---

## 📚 Data Sources
* *English–Afaa Xonso–Amharic School Dictionary* (2022)
* *Mataafa Kollissanpaya Saanta Akkinno Kifleeta 1* (Grade 1 Konso Mother-Tongue Teacher's Guide)
