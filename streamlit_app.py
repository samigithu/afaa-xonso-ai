import os
import json
import re
from collections import Counter
from rapidfuzz import process, fuzz
from google import genai
import streamlit as st

st.set_page_config(
    page_title="Afaa Xonso AI Platform",
    page_icon="🇪🇹",
    layout="wide"
)

# 1. Cache datasets so the app loads instantaneously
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

# 2. Build Spellchecker Index (cached)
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

# 3. Load Gemini API Key safely from Streamlit Secrets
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
Use ONLY the verified Afaa Xonso dictionary entries and Grade 1 textbook excerpts below. Do not invent Afaa Xonso words. Pay close attention to vowel length (a vs aa) and consonant doubling (t vs tt, n vs nn).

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

# 4. Web App Interface
st.title("🇪🇹 Afaa Xonso (Konso) AI Writing & Learning Platform")
st.caption("Powered by the English–Afaa Xonso–Amharic School Dictionary & Grade 1 Curriculum")

tab1, tab2, tab3 = st.tabs(["✍️ Smart Writing & AI Tutor", "📖 Trilingual Dictionary", "📚 Grade 1 Reading Lessons"])

with tab1:
    mode = st.radio(
        "Choose Mode:",
        ["Check grammar & spelling", "Translate to/from English", "Explain words & build example sentences"],
        horizontal=True
    )
    user_text = st.text_area(
        "Enter Afaa Xonso or English text:",
        placeholder="Example: Saara tika kolumaati ante",
        height=120
    )
    if st.button("Analyze & Check", type="primary"):
        if not user_text.strip():
            st.warning("Please type a sentence first.")
        else:
            with st.spinner("Checking orthography and consulting curriculum..."):
                issues, reply = ask_tutor(user_text, mode)
            
            st.subheader("Orthography & Spellcheck")
            if issues:
                for item in issues:
                    st.error(f"**{item['word']}**: {item['reason']} → Suggestions: `{', '.join(item['suggestions'])}`")
            else:
                st.success("✅ No obvious spelling or invalid-letter issues found.")

            st.subheader("AI Tutor Feedback")
            st.markdown(reply)

with tab2:
    query = st.text_input("Search in English, Afaa Xonso, or Amharic:", placeholder="e.g., water, bishaa, ውሃ")
    if query.strip():
        q = query.strip().lower()
        matches = [
            {
                "English": d.get("english", ""),
                "POS": d.get("pos", ""),
                "Afaa Xonso": d.get("afaa_xonso", ""),
                "Amharic": d.get("amharic", ""),
                "Subject": d.get("subject", "")
            }
            for d in dictionary
            if q in d.get("english", "").lower() or q in d.get("afaa_xonso", "").lower() or q in d.get("amharic", "").lower()
        ][:40]
        st.write(f"Showing {len(matches)} result(s):")
        st.dataframe(matches, use_container_width=True, hide_index=True)

with tab3:
    lesson_idx = st.slider("Select Lesson / Passage Number", min_value=1, max_value=len(corpus), value=1)
    item = corpus[lesson_idx - 1]
    unit = item.get("unit", f"Lesson {lesson_idx}") if isinstance(item, dict) else f"Lesson {lesson_idx}"
    st.subheader(f"{unit} (Passage {lesson_idx} of {len(corpus)})")
    st.write(get_lesson_text(item))
