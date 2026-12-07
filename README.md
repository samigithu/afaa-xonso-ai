# 🇪🇹 Afaa Xonso (Konso) AI Writing & Learning Platform

An open-source AI writing assistant, spellchecker, trilingual dictionary, and interactive learning platform for **Afaa Xonso (`kxc`)**, an East Cushitic language spoken in southern Ethiopia.

Because Afaa Xonso is a low-resource language, this platform uses a **Hybrid Neuro-Symbolic Architecture**—combining deterministic orthography rules and fuzzy matching with Retrieval-Augmented Generation (RAG) grounded in verified educational texts.

---

## ✨ Features

* **✍️ Smart Writing & Orthography Checker:** Validates text against standard Afaa Xonso Latin orthography, flags non-standard letters (`g`, `v`, `z`), and detects vowel-length (`a` vs. `aa`) and consonant-gemination (`l` vs. `ll`, `t` vs. `tt`) errors.
* **🤖 Curriculum-Grounded AI Tutor:** Explains grammar, translates sentences, and generates examples grounded strictly in verified dictionary and textbook data to prevent hallucinations.
* **📖 Trilingual Dictionary Search:** Instant lookup across **3,100+ entries** in **English**, **Afaa Xonso**, and **Amharic** with parts of speech and school subject tags.
* **📚 Grade 1 Interactive Lessons:** Structured reading passages (*Torra dakkaysatama*) and dialogues across **30 curriculum units (*Tappa 1–30*)**.

---

## 🏗️ Architecture & Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Data Engineering** | Python, `PyMuPDF` (`fitz`) | Two-column bounding-box cropping, font-style span filtering, and Unicode script separation |
| **Spellcheck Engine** | `RapidFuzz` (`WRatio`) | Frequency-weighted fuzzy matching for spelling and gemination suggestions |
| **AI Reasoning (RAG)** | Google `google-genai` (`gemini-3.5-flash-lite`) | Context-grounded tutoring via the Gemini Interactions API |
| **Frontend & Hosting** | `Streamlit`, Streamlit Community Cloud | Interactive web UI with `@st.cache_data` and TOML secret management |

---

## 📂 Repository Structure

```text
├── streamlit_app.py                  # Main Streamlit web application & RAG pipeline
├── requirements.txt                  # Python dependencies (google-genai, rapidfuzz, streamlit)
├── afaa_xonso_dictionary_final.json  # Cleaned English–Afaa Xonso–Amharic dictionary dataset
├── afaa_xonso_grade1_corpus.json     # Structured Grade 1 curriculum passages (Tappa 1–30)
└── README.md                         # Project documentation
```

---

## 🚀 Local Setup & Deployment

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd afaa-xonso-ai
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure your API key:**
   Create `.streamlit/secrets.toml` and add:
   ```toml
   GEMINI_API_KEY = "your_google_ai_studio_api_key"
   ```
4. **Run the app:**
   ```bash
   streamlit run streamlit_app.py
   ```

---

## 📚 Data Sources
* *English–Afaa Xonso–Amharic School Dictionary* (2022)
* *Mataafa Kollissanpaya Saanta Akkinno Kifleeta 1* (Grade 1 Konso Mother-Tongue Teacher's Guide)
