import os
import json
import re
from collections import Counter
from rapidfuzz import process, fuzz
from google import genai
import streamlit as st
import streamlit.components.v1 as components

# 1. Use centered layout & collapsed sidebar for narrow mobile Mini App screens
st.set_page_config(
    page_title="Afaa Xonso AI",
    page_icon="🇪🇹",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# 2. Inject Mobile-First CSS & Hide Streamlit Clutter
st.markdown("""
<style>
    /* Tighten top and side padding for mobile screens */
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 2rem !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
        max-width: 100% !important;
    }
    /* Hide Streamlit header, hamburger menu, and footer */
    header[data-testid="stHeader"], footer, #MainMenu {
        display: none !important;
    }
    /* Make primary action buttons full-width and thumb-friendly */
    div.stButton > button {
        width: 100%;
        border-radius: 10px;
        padding: 0.6rem 1rem;
        font-weight: 600;
    }
    /* Compact tab labels so all 3 fit on one mobile row */
    button[data-baseweb="tab"] {
        font-size: 0.85rem !important;
        padding-left: 0.5rem !important;
        padding-right: 0.5rem !important;
    }
    /* Clean card styling for dictionary results on mobile */
    .dict-card {
        background-color: rgba(128, 128, 128, 0.08);
        border-left: 4px solid #2e7d32;
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.6rem;
    }
</style>
""", unsafe_allow_html=True)

# 3. Expand Telegram Mini App window automatically if opened inside Telegram
components.html("""
<script src="https://telegram.org"></script>
<script>
    if (window.Telegram && window.Telegram.WebApp) {
        window.Telegram.WebApp.ready();
        window.Telegram.WebApp.expand();
    }
</script>
""", height=0)

# 4. Cache datasets
@st.cache_data
def load_data():
    with open("afaa_xonso_dictionary_final.json", "r", encoding="utf-8") as f:
        dictionary = json.load(f)
    with open("afaa_xonso_grade1_corpus.json", "r", encoding="utf-8") as f:
        corpus = json.load(f)
    return dictionary, corpus

dictionary, corpus = load_data()

def get_lesson_text(item):
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return item.get("text") or item.get("sentence") or item.get("content") or " ".join(str(v) for v in item.values())
    return str(item)

# 5. Build Spellchecker Index
@st.cache_data
def build_vocab_index(_dictionary, _corpus):
    word_counts = Counter()
    for entry in _dictionary:
        for w in re.findall(r"[a-zA-Z’'`]+", entry.get("afaa_xonso", "").lower()):
            if len(w) > 1:
                word_counts[w.replace("’", "'").replace("`", "'")] += 5

    for lesson in _corpus:
        for w in re.findall(r"[a-zA-Z’'`]+", get_lesson_text(lesson).lower()):
            if len(w) > 1:
                word_counts[w.replace("’", "'").replace("`", "'")] += 1

    return word_counts, list(word_counts.keys())

word_counts, VALID_WORDS = build_vocab_index(dictionary, corpus)
INVALID_LETTERS = set("gvzGVZ")

def check_spelling(sentence):
    words = re.findall(r"[a-zA-Z’'`]+", sentence)
    issues = []
    for w in words:
        w_norm = w.lower().replace("’", "'").replace("`", "'")
        bad_chars = [c for c in w if c in INVALID_LETTERS]
        if bad_chars:
            issues.append({
                "word": w,
                "reason": f"Non-Afaa Xonso letter(s): {', '.join(bad_chars)}",
                "suggestions": [m[0] for m in process.extract(w_norm, VALID_WORDS, scorer=fuzz.WRatio, limit=3)]
            })
        elif w_norm not in word_counts and len(w_norm) > 2:
            matches = process.extract(w_norm, VALID_WORDS, scorer=fuzz.WRatio, limit=3)
            if matches and matches[0][1] >= 75:
                issues.append({
                    "word": w,
                    "reason": "Check double vowels/consonants or spelling",
                    "suggestions": [m[0] for m in matches]
                })
    return issues

# 6. Initialize Gemini Client
api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", "")).strip()
client = genai.Client(api_key=api_key) if api_key else None

def ask_tutor(user_text, task_mode):
    q_words = set(re.findall(r"[a-zA-Z’']+", user_text.lower()))
    dict_hits = [
        d for d in dictionary
        if q_words & set(re.findall(r"[a-zA-Z’']+", (d.get("english", "") + " " + d.get("afaa_xonso", "")).lower()))
    ][:12]
    lesson_hits = [
        get_lesson_text(l)[:600] for l in corpus
        if q_words & set(re.findall(r"[a-zA-Z’']+", get_lesson_text(l).lower()))
    ][:3]
    spell_issues = check_spelling(user_text)

    if not client:
        return spell_issues, "⚠️ Missing `GEMINI_API_KEY` in Streamlit Secrets."

    prompt = f"""You are an expert Afaa Xonso (Konso) language tutor and writing assistant.
Task: {task_mode}
Use ONLY the verified Afaa Xonso dictionary entries and Grade 1 textbook excerpts below. Do not invent Afaa Xonso words. Pay close attention to vowel length (a vs aa) and consonant doubling (t vs tt, n vs nn). Keep explanations concise for mobile readers.

DICTIONARY CONTEXT:
{json.dumps(dict_hits, ensure_ascii=False)}

TEXTBOOK CONTEXT:
{json.dumps(lesson_hits, ensure_ascii=False)}

SPELLCHECK REPORT:
{json.dumps(spell_issues, ensure_ascii=False)}

USER INPUT: {user_text}
"""
    try:
        interaction = client.interactions.create(
            model="gemini-3.5-flash-lite",
            input=prompt,
        )
        return spell_issues, interaction.output_text
    except Exception as e:
        return spell_issues, f"AI Tutor error: {e}"

# 7. Compact Mobile Header & Tabs
st.markdown("### 🇪🇹 Afaa Xonso AI")

tab1, tab2, tab3 = st.tabs(["✍️ Write & AI", "📖 Dictionary", "📚 Lessons"])

with tab1:
    mode = st.selectbox(
        "Mode",
        ["Check grammar & spelling", "Translate to/from English", "Explain words & build sentences"],
        label_visibility="collapsed"
    )
    user_text = st.text_area(
        "Enter text",
        placeholder="Type in Afaa Xonso or English (e.g., Saara tika kolumaati ante)...",
        height=100,
        label_visibility="collapsed"
    )
    if st.button("Analyze & Check", type="primary"):
        if not user_text.strip():
            st.warning("Please type a sentence first.")
        else:
            with st.spinner("Checking spelling & grammar..."):
                issues, reply = ask_tutor(user_text, mode)
            
            if issues:
                for item in issues:
                    st.error(f"**{item['word']}**: {item['reason']} → `{', '.join(item['suggestions'])}`")
            else:
                st.success("✅ Orthography looks good!")

            st.markdown(reply)

with tab2:
    query = st.text_input(
        "Search",
        placeholder="Search English, Afaa Xonso, or Amharic...",
        label_visibility="collapsed"
    )
    if query.strip():
        q = query.strip().lower()
        matches = [
            d for d in dictionary
            if q in d.get("english", "").lower() or q in d.get("afaa_xonso", "").lower() or q in d.get("amharic", "").lower()
        ][:25]
        st.caption(f"Showing {len(matches)} match(es)")
        for d in matches:
            pos_badge = f" `({d.get('pos')})`" if d.get("pos") else ""
            subj_badge = f" • *{d.get('subject')}*" if d.get("subject") else ""
            st.markdown(f"""
            <div class="dict-card">
                <strong>{d.get('afaa_xonso', '')}</strong>{pos_badge}{subj_badge}<br/>
                🇬🇧 {d.get('english', '')} &nbsp;|&nbsp; 🇪🇹 {d.get('amharic', '')}
            </div>
            """, unsafe_allow_html=True)

with tab3:
    lesson_idx = st.slider("Passage #", min_value=1, max_value=len(corpus), value=1)
    item = corpus[lesson_idx - 1]
    unit = item.get("unit", f"Lesson {lesson_idx}") if isinstance(item, dict) else f"Lesson {lesson_idx}"
    st.markdown(f"**{unit}** *(Passage {lesson_idx} of {len(corpus)})*")
    st.info(get_lesson_text(item))
