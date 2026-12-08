import json
import os
import re
from collections import Counter

import streamlit as st
import streamlit.components.v1 as components
from google import genai
from rapidfuzz import fuzz, process

# 1. Page config
st.set_page_config(
    page_title="Afaa Xonso AI",
    page_icon="🇪🇹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Mobile-friendly styling
st.markdown(
    """
<style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        padding-left: 1rem;
        padding-right: 1rem;
        max-width: 1200px;
    }
    header[data-testid="stHeader"], footer, #MainMenu {
        display: none !important;
    }
    div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
    }
    .dict-card {
        background-color: rgba(128, 128, 128, 0.08);
        border-left: 4px solid #2e7d32;
        border-radius: 10px;
        padding: 0.8rem 0.9rem;
        margin-bottom: 0.7rem;
    }
    .small-muted {
        color: rgba(49, 51, 63, 0.7);
        font-size: 0.9rem;
    }
    .pill {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        background: rgba(46, 125, 50, 0.12);
        margin-right: 0.35rem;
        font-size: 0.85rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

# 3. Expand Telegram Mini App window automatically if opened inside Telegram
components.html(
    """
<script src="https://telegram.org"></script>
<script>
    if (window.Telegram && window.Telegram.WebApp) {
        window.Telegram.WebApp.ready();
        window.Telegram.WebApp.expand();
    }
</script>
""",
    height=0,
)


# 4. Data loading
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
        return (
            item.get("text")
            or item.get("sentence")
            or item.get("content")
            or " ".join(str(v) for v in item.values())
        )
    return str(item)


def clean_text(text: str) -> str:
    s = str(text or "")
    s = s.replace("\ufffd", "")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", s)
    return s.strip()


# 5. Spellchecker index
@st.cache_data
def build_vocab_index(_dictionary, _corpus):
    word_counts = Counter()
    for entry in _dictionary:
        for w in re.findall(r"[a-zA-Z’'`]+", clean_text(entry.get("afaa_xonso", "")).lower()):
            if len(w) > 1:
                word_counts[w.replace("’", "'").replace("`", "'")] += 5

    for lesson in _corpus:
        for w in re.findall(r"[a-zA-Z’'`]+", clean_text(get_lesson_text(lesson)).lower()):
            if len(w) > 1:
                word_counts[w.replace("’", "'").replace("`", "'")] += 1

    return word_counts, list(word_counts.keys())


word_counts, VALID_WORDS = build_vocab_index(dictionary, corpus)
INVALID_LETTERS = set("gvzGVZ")


def check_spelling(sentence):
    words = re.findall(r"[a-zA-Z’'`]+", sentence)
    issues = []
    seen = set()
    for w in words:
        key = w.lower()
        if key in seen:
            continue
        seen.add(key)
        w_norm = w.lower().replace("’", "'").replace("`", "'")
        bad_chars = [c for c in w if c in INVALID_LETTERS]
        if bad_chars:
            suggestions = [m[0] for m in process.extract(w_norm, VALID_WORDS, scorer=fuzz.WRatio, limit=3)]
            issues.append(
                {
                    "word": w,
                    "reason": f"Non-Afaa Xonso letter(s): {', '.join(sorted(set(bad_chars)))}",
                    "suggestions": suggestions,
                }
            )
        elif w_norm not in word_counts and len(w_norm) > 2:
            matches = process.extract(w_norm, VALID_WORDS, scorer=fuzz.WRatio, limit=3)
            if matches and matches[0][1] >= 75:
                issues.append(
                    {
                        "word": w,
                        "reason": "Check double vowels/consonants or spelling",
                        "suggestions": [m[0] for m in matches],
                    }
                )
    return issues


def apply_suggestion(text: str, original: str, suggestion: str) -> str:
    pattern = re.compile(rf"\b{re.escape(original)}\b", flags=re.IGNORECASE)
    return pattern.sub(suggestion, text, count=1)


# 6. Gemini client
api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", "")).strip()
client = genai.Client(api_key=api_key) if api_key else None


def retrieve_context(user_text: str):
    q_words = set(re.findall(r"[a-zA-Z’']+", user_text.lower()))
    dict_hits = []
    for d in dictionary:
        entry_tokens = set(
            re.findall(
                r"[a-zA-Z’']+",
                (clean_text(d.get("english", "")) + " " + clean_text(d.get("afaa_xonso", ""))).lower(),
            )
        )
        if q_words & entry_tokens:
            dict_hits.append(d)
            if len(dict_hits) >= 12:
                break

    lesson_hits = []
    for lesson in corpus:
        text = clean_text(get_lesson_text(lesson))
        l_tokens = set(re.findall(r"[a-zA-Z’']+", text.lower()))
        if q_words & l_tokens:
            lesson_hits.append(text[:600])
            if len(lesson_hits) >= 3:
                break
    return dict_hits, lesson_hits


def ask_tutor(user_text, task_mode):
    spell_issues = check_spelling(user_text)
    dict_hits, lesson_hits = retrieve_context(user_text)

    if not client:
        return spell_issues, "⚠️ Missing `GEMINI_API_KEY`. Add it in `.streamlit/secrets.toml` or set it as an environment variable.", dict_hits

    prompt = f"""You are an expert Afaa Xonso (Konso) language tutor and writing assistant.
Task: {task_mode}
Use ONLY the verified Afaa Xonso dictionary entries and Grade 1 textbook excerpts below. Do not invent Afaa Xonso words. If a word is not in the verified context, say so clearly and suggest the closest verified words from context.
Pay close attention to vowel length (a vs aa) and consonant doubling (t vs tt, n vs nn). Keep explanations concise and practical for learners.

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
        return spell_issues, interaction.output_text, dict_hits
    except Exception as e:
        return spell_issues, f"AI Tutor error: {e}", dict_hits


# 7. Session state
st.session_state.setdefault("draft_text", "")
st.session_state.setdefault("tutor_mode", "Check grammar & spelling")
st.session_state.setdefault("chat_history", [])
st.session_state.setdefault("selected_lesson_index", 0)
st.session_state.setdefault("dictionary_query", "")
st.session_state.setdefault("notice", "")


def apply_pending_draft():
    """Apply pending widget updates before widgets are instantiated."""
    if "pending_draft_text" in st.session_state:
        st.session_state["draft_text"] = st.session_state.pop("pending_draft_text")
    if "pending_tutor_mode" in st.session_state:
        st.session_state["tutor_mode"] = st.session_state.pop("pending_tutor_mode")
    if "pending_notice" in st.session_state:
        st.session_state["notice"] = st.session_state.pop("pending_notice")


def queue_draft_text(text: str, mode: str | None = None, notice: str = ""):
    st.session_state["pending_draft_text"] = text
    if mode:
        st.session_state["pending_tutor_mode"] = mode
    if notice:
        st.session_state["pending_notice"] = notice


def run_tutor(text: str, mode: str):
    issues, reply, hits = ask_tutor(text, mode)
    st.session_state["chat_history"].insert(
        0,
        {
            "input": text,
            "mode": mode,
            "issues": issues,
            "reply": reply,
            "hits": hits,
        },
    )


# 8. Sidebar
with st.sidebar:
    st.markdown("## 🇪🇹 Afaa Xonso AI")
    st.caption("Interactive writing, dictionary, and lesson assistant.")
    st.markdown(f"<span class='pill'>Dictionary: {len(dictionary)}</span> <span class='pill'>Lessons: {len(corpus)}</span>", unsafe_allow_html=True)
    st.write("")
    st.markdown("**AI status:** " + ("✅ Ready" if client else "⚠️ Missing `GEMINI_API_KEY`"))
    st.divider()
    st.markdown("**Quick prompts**")
    examples = [
        ("Saara tika kolumaati ante", "Check grammar & spelling"),
        ("Translate: The child is going to school", "Translate to/from English"),
        ("Explain the word bishaa and use it in a sentence", "Explain words & build sentences"),
    ]
    for text, mode in examples:
        if st.button(text, key=f"example_{mode}_{text}", use_container_width=True):
            queue_draft_text(text, mode, "Prompt loaded into the Tutor tab.")
            st.rerun()
    st.divider()
    if st.button("Clear tutor history", use_container_width=True):
        st.session_state["chat_history"] = []
        st.rerun()


# 9. Main UI
apply_pending_draft()

st.markdown("### 🇪🇹 Afaa Xonso AI")
st.caption("Check spelling, translate, explore the dictionary, and practice Grade 1 lessons.")

if st.session_state.get("notice"):
    st.success(st.session_state["notice"])
    st.session_state["notice"] = ""

tab1, tab2, tab3 = st.tabs(["✍️ Tutor", "📖 Dictionary", "📚 Lessons"])

with tab1:
    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.subheader("Writing & AI Tutor")
        st.selectbox(
            "Mode",
            [
                "Check grammar & spelling",
                "Translate to/from English",
                "Explain words & build sentences",
            ],
            key="tutor_mode",
        )
        st.text_area(
            "Enter text",
            key="draft_text",
            placeholder="Type in Afaa Xonso or English (e.g., Saara tika kolumaati ante)...",
            height=140,
        )

        action_cols = st.columns([1, 1, 1])
        with action_cols[0]:
            analyze = st.button("Analyze", type="primary", use_container_width=True)
        with action_cols[1]:
            if st.button("Spellcheck only", use_container_width=True):
                text = st.session_state["draft_text"].strip()
                if not text:
                    st.warning("Please type a sentence first.")
                else:
                    issues = check_spelling(text)
                    st.session_state["chat_history"].insert(
                        0,
                        {
                            "input": text,
                            "mode": "Spellcheck only",
                            "issues": issues,
                            "reply": "Local orthography check completed (no AI call).",
                            "hits": [],
                        },
                    )
                    st.rerun()
        with action_cols[2]:
            if st.button("Clear text", use_container_width=True):
                queue_draft_text("", st.session_state.get("tutor_mode"))
                st.rerun()

        if analyze:
            text = st.session_state["draft_text"].strip()
            if not text:
                st.warning("Please type a sentence first.")
            else:
                with st.spinner("Checking spelling and generating a grounded response..."):
                    run_tutor(text, st.session_state["tutor_mode"])
                st.rerun()

    with right:
        st.subheader("Live spelling check")
        draft = st.session_state["draft_text"].strip()
        if not draft:
            st.info("Start typing to see spelling/orthography suggestions.")
        else:
            live_issues = check_spelling(draft)
            if not live_issues:
                st.success("✅ No obvious orthography issues detected.")
            else:
                for i, item in enumerate(live_issues):
                    st.error(f"**{item['word']}**: {item['reason']}")
                    if item.get("suggestions"):
                        sugg_cols = st.columns(min(3, len(item["suggestions"])))
                        for j, suggestion in enumerate(item["suggestions"][:3]):
                            with sugg_cols[j]:
                                if st.button(
                                    f"Use '{suggestion}'",
                                    key=f"sugg_{i}_{j}_{item['word']}_{suggestion}",
                                    use_container_width=True,
                                ):
                                    new_text = apply_suggestion(
                                        st.session_state["draft_text"], item["word"], suggestion
                                    )
                                    queue_draft_text(new_text, st.session_state.get("tutor_mode"))
                                    st.rerun()

    st.divider()
    st.subheader("Results")
    if not st.session_state["chat_history"]:
        st.caption("Your tutor results will appear here.")
    else:
        latest = st.session_state["chat_history"][0]
        st.markdown(f"**Mode:** {latest['mode']}")
        st.markdown(f"**Input:** `{latest['input']}`")
        if latest["issues"]:
            with st.expander(f"Spelling/orthography issues ({len(latest['issues'])})", expanded=True):
                for item in latest["issues"]:
                    suggestions = ", ".join(item.get("suggestions", [])) or "No suggestions"
                    st.write(f"- **{item['word']}** — {item['reason']} → {suggestions}")
        else:
            st.success("✅ Orthography looks good!")
        st.markdown("**Response**")
        st.markdown(latest["reply"])

        if latest.get("hits"):
            with st.expander("Dictionary context used"):
                for d in latest["hits"]:
                    st.write(
                        f"- **{clean_text(d.get('afaa_xonso', ''))}**: {clean_text(d.get('english', ''))} | {clean_text(d.get('amharic', ''))}"
                    )

        if len(st.session_state["chat_history"]) > 1:
            with st.expander("Previous results"):
                for item in st.session_state["chat_history"][1:6]:
                    st.markdown(f"**{item['mode']}** — `{item['input']}`")
                    st.markdown(item["reply"])
                    st.markdown("---")

with tab2:
    st.subheader("Trilingual Dictionary")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.text_input(
            "Search",
            key="dictionary_query",
            placeholder="Search English, Afaa Xonso, or Amharic...",
        )
    with c2:
        subjects = sorted({clean_text(d.get("subject", "")) for d in dictionary if clean_text(d.get("subject", ""))})
        subject_filter = st.selectbox("Subject", ["All subjects"] + subjects)

    query = st.session_state["dictionary_query"].strip().lower()
    filtered = dictionary
    if subject_filter != "All subjects":
        filtered = [d for d in filtered if clean_text(d.get("subject", "")) == subject_filter]

    if query:
        matches = [
            d
            for d in filtered
            if query in clean_text(d.get("english", "")).lower()
            or query in clean_text(d.get("afaa_xonso", "")).lower()
            or query in clean_text(d.get("amharic", "")).lower()
        ]
    else:
        matches = filtered

    shown = matches[:15]
    st.caption(f"Showing {len(shown)} of {len(matches)} match(es)")
    for idx, d in enumerate(shown):
        ax = clean_text(d.get("afaa_xonso", ""))
        en = clean_text(d.get("english", ""))
        am = clean_text(d.get("amharic", ""))
        pos = clean_text(d.get("pos", ""))
        subj = clean_text(d.get("subject", ""))
        meta = " ".join(part for part in [f"({pos})" if pos else "", f"• {subj}" if subj else ""] if part)
        st.markdown(
            f"""
            <div class="dict-card">
                <strong>{ax}</strong> <span class="small-muted">{meta}</span><br/>
                🇬🇧 {en} &nbsp;|&nbsp; 🇪🇹 {am}
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Use in tutor", key=f"use_tutor_{idx}_{ax}_{en}"):
                queue_draft_text(ax or en, "Explain words & build sentences", "Sent to Tutor tab input. Open Tutor and click Analyze.")
                st.rerun()
        with b2:
            if st.button("Translate this word", key=f"translate_{idx}_{ax}_{en}"):
                queue_draft_text(ax or en, "Translate to/from English", "Sent to Tutor tab input. Open Tutor and click Analyze.")
                st.rerun()

with tab3:
    st.subheader("Grade 1 Lessons")
    if not corpus:
        st.info("No lesson data found.")
    else:
        units = []
        for item in corpus:
            unit = clean_text(item.get("unit", "")) if isinstance(item, dict) else ""
            if unit and unit not in units:
                units.append(unit)

        top = st.columns([2, 1, 1])
        with top[0]:
            selected_unit = st.selectbox("Unit", units or ["All lessons"])
        unit_items = [
            (i, item)
            for i, item in enumerate(corpus)
            if not units or clean_text(item.get("unit", "")) == selected_unit
        ]
        labels = []
        for i, (_, item) in enumerate(unit_items, start=1):
            lesson = clean_text(item.get("lesson", "")) if isinstance(item, dict) else ""
            labels.append(lesson or f"Lesson {i}")

        with top[1]:
            if st.button("Previous", use_container_width=True):
                st.session_state["selected_lesson_index"] = max(0, st.session_state["selected_lesson_index"] - 1)
        with top[2]:
            if st.button("Next", use_container_width=True):
                st.session_state["selected_lesson_index"] = min(len(unit_items) - 1, st.session_state["selected_lesson_index"] + 1)

        st.session_state["selected_lesson_index"] = min(
            st.session_state["selected_lesson_index"], max(len(unit_items) - 1, 0)
        )
        selected_label = st.selectbox(
            "Lesson",
            options=list(range(len(unit_items))),
            format_func=lambda i: labels[i],
            index=st.session_state["selected_lesson_index"],
        )
        st.session_state["selected_lesson_index"] = selected_label

        corpus_index, item = unit_items[st.session_state["selected_lesson_index"]]
        lesson_title = clean_text(item.get("lesson", f"Lesson {corpus_index + 1}")) if isinstance(item, dict) else f"Lesson {corpus_index + 1}"
        unit = clean_text(item.get("unit", "")) if isinstance(item, dict) else ""
        vocab = item.get("vocabulary", []) if isinstance(item, dict) else []

        st.markdown(f"**{unit}** — {lesson_title}")
        st.caption(f"Passage {corpus_index + 1} of {len(corpus)}")

        lesson_text = clean_text(get_lesson_text(item))
        st.info(lesson_text)

        if vocab:
            st.markdown("**Vocabulary**")
            st.write(", ".join(str(v) for v in vocab))

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Explain this lesson", use_container_width=True):
                prompt = f"Explain this Afaa Xonso lesson in simple English and give 3 key words: {lesson_text[:800]}"
                queue_draft_text(prompt, "Explain words & build sentences", "Lesson sent to Tutor tab input. Open Tutor and click Analyze.")
                st.rerun()
        with c2:
            if st.button("Check lesson spelling", use_container_width=True):
                issues = check_spelling(lesson_text)
                st.session_state["chat_history"].insert(
                    0,
                    {
                        "input": f"[Lesson check] {lesson_title}",
                        "mode": "Spellcheck only",
                        "issues": issues,
                        "reply": "Local orthography check completed for the selected lesson.",
                        "hits": [],
                    },
                )
                st.session_state["notice"] = "Lesson spellcheck added to Tutor results. Open the Tutor tab to view it."
                st.rerun()
