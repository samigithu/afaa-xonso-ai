import asyncio
import html
import json
import logging
import os
import re
import sqlite3
import threading
import time
import urllib.request
import uuid
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer

from google import genai
from rapidfuzz import fuzz, process
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InlineQueryResultArticle,
    InputTextMessageContent,
    Update,
    WebAppInfo,
)
from telegram.constants import ParseMode
from telegram.ext import (
    ApplicationBuilder,
    CallbackQueryHandler,
    ChosenInlineResultHandler,
    CommandHandler,
    ContextTypes,
    InlineQueryHandler,
    MessageHandler,
    filters,
)

# ---------------------------------------------------------------------------
# 0. Logging & Environment Setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
RENDER_EXTERNAL_URL = os.environ.get("RENDER_EXTERNAL_URL", "").strip()
MINI_APP_URL = "https://afaa-xonso-ai-learn.streamlit.app"

# Clean 96x96 PNG thumbnails to prevent gray '?' placeholder boxes in inline results
DICT_THUMB_URL = "https://img.icons8.com/color/96/dictionary.png"
AI_THUMB_URL = "https://img.icons8.com/color/96/artificial-intelligence.png"
SPELL_THUMB_URL = "https://img.icons8.com/color/96/spellcheck.png"

if not TELEGRAM_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN environment variable is missing.")

client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None

# ---------------------------------------------------------------------------
# 1. Persistent SQLite Cache for Inline Queries & Button Callbacks
# ---------------------------------------------------------------------------
DB_PATH = "inline_cache.db"

def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS query_cache (
                qid TEXT PRIMARY KEY,
                query_text TEXT NOT NULL,
                task_mode TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.commit()

def save_cached_query(qid: str, query_text: str, task_mode: str = "Translate to/from English") -> None:
    now = time.time()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO query_cache (qid, query_text, task_mode, created_at) VALUES (?, ?, ?, ?)",
            (qid, query_text, task_mode, now),
        )
        # Purge entries older than 24 hours
        conn.execute("DELETE FROM query_cache WHERE created_at < ?", (now - 86400,))
        conn.commit()

def get_cached_query(qid: str) -> tuple[str, str] | None:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT query_text, task_mode FROM query_cache WHERE qid = ?",
            (qid,),
        ).fetchone()
    return (row[0], row[1]) if row else None

init_db()

# ---------------------------------------------------------------------------
# 2. Load & Sanitize Verified Afaa Xonso Datasets
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Removes broken UTF-8 surrogates, control characters, and replacement glyphs."""
    s = str(text or "")
    s = s.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    s = s.replace("\ufffd", "")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", s)
    return s.strip()

def esc(text: str) -> str:
    """Safely escape text for Telegram HTML parse mode."""
    return html.escape(clean_text(text))

with open("afaa_xonso_dictionary_final.json", "r", encoding="utf-8") as f:
    raw_dictionary = json.load(f)

with open("afaa_xonso_grade1_corpus.json", "r", encoding="utf-8") as f:
    raw_corpus = json.load(f)

dictionary = []
for entry in raw_dictionary:
    if isinstance(entry, dict):
        dictionary.append({
            "afaa_xonso": clean_text(entry.get("afaa_xonso", "")),
            "english": clean_text(entry.get("english", "")),
            "amharic": clean_text(entry.get("amharic", "")),
            "pos": clean_text(entry.get("pos", "")),
            "subject": clean_text(entry.get("subject", "")),
        })

def get_lesson_text(item) -> str:
    if isinstance(item, str):
        return clean_text(item)
    if isinstance(item, dict):
        return clean_text(
            item.get("text")
            or item.get("sentence")
            or item.get("content")
            or " ".join(str(v) for v in item.values())
        )
    return clean_text(str(item))

corpus = [get_lesson_text(item) for item in raw_corpus if get_lesson_text(item)]

# ---------------------------------------------------------------------------
# 3. Build Verified Vocabulary Index & Orthography Checker
# ---------------------------------------------------------------------------
word_counts = Counter()
ENGLISH_KNOWN_WORDS = set()

for entry in dictionary:
    for w in re.findall(r"[a-zA-Z’'`]+", entry["afaa_xonso"].lower()):
        if len(w) > 1:
            word_counts[w.replace("’", "'").replace("`", "'")] += 5
    for w in re.findall(r"[a-zA-Z]+", entry["english"].lower()):
        if len(w) > 1:
            ENGLISH_KNOWN_WORDS.add(w)

for lesson_text in corpus:
    for w in re.findall(r"[a-zA-Z’'`]+", lesson_text.lower()):
        if len(w) > 1:
            word_counts[w.replace("’", "'").replace("`", "'")] += 1

VALID_WORDS = list(word_counts.keys())
VALID_WORD_SET = set(VALID_WORDS)
INVALID_LETTERS = set("gvzGVZ")

EN_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "been",
    "to", "of", "in", "on", "at", "for", "with", "by", "and", "or",
    "it", "this", "that", "how", "what", "do", "you", "say", "mean",
    "means", "translate", "into", "from", "afaa", "xonso", "konso", "english",
}

def normalize_token(token: str) -> str:
    return token.lower().replace("’", "'").replace("`", "'").strip("'")

def check_spelling(sentence: str) -> list[dict]:
    """Returns structured orthography & gemination/vowel-length issues matching streamlit_app.py."""
    words = re.findall(r"[a-zA-Z’'`]+", sentence)
    issues = []
    for w in words:
        w_norm = normalize_token(w)
        bad_chars = [c for c in w if c in INVALID_LETTERS]
        if bad_chars:
            matches = process.extract(w_norm, VALID_WORDS, scorer=fuzz.WRatio, limit=3)
            issues.append({
                "word": w,
                "reason": f"Non-Afaa Xonso letter(s): {', '.join(bad_chars)}",
                "suggestions": [m[0] for m in matches],
            })
        elif w_norm not in word_counts and len(w_norm) > 2:
            matches = process.extract(w_norm, VALID_WORDS, scorer=fuzz.WRatio, limit=3)
            if matches and matches[0][1] >= 75:
                issues.append({
                    "word": w,
                    "reason": "Check double vowels/consonants or spelling",
                    "suggestions": [m[0] for m in matches],
                })
    return issues

def format_spell_issues_html(issues: list[dict]) -> str:
    if not issues:
        return ""
    lines = []
    for item in issues:
        sugg = ", ".join(f"<code>{esc(s)}</code>" for s in item["suggestions"]) if item["suggestions"] else "no close match"
        lines.append(f"❌ <b>{esc(item['word'])}</b>: {esc(item['reason'])} → {sugg}")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# 4. Strict Token-Level Context Retrieval & Output Vocabulary Audit
# ---------------------------------------------------------------------------
def retrieve_verified_context(user_text: str) -> tuple[list[dict], list[str], list[str], list[str]]:
    """
    Retrieves strictly relevant dictionary & textbook entries using token-level matching
    (preventing short-word substring pollution) and separates verified vs. unknown tokens.
    """
    raw_tokens = [normalize_token(t) for t in re.findall(r"[a-zA-Z’'`]+", user_text)]
    amharic_tokens = re.findall(r"[\u1200-\u137F]+", user_text)

    content_tokens = [
        t for t in raw_tokens
        if len(t) >= 2 and t not in EN_STOPWORDS
    ]

    verified_tokens = []
    unknown_tokens = []
    scored_dict = {}

    for tok in content_tokens:
        tok_matched = False
        for idx, d in enumerate(dictionary):
            ax_tokens = [normalize_token(w) for w in re.findall(r"[a-zA-Z’'`]+", d["afaa_xonso"])]
            en_tokens = [normalize_token(w) for w in re.findall(r"[a-zA-Z]+", d["english"])]

            # 1. Exact token match
            if tok in ax_tokens or tok in en_tokens:
                scored_dict[idx] = max(scored_dict.get(idx, 0), 100)
                tok_matched = True
                continue

            # 2. Strict token-to-token similarity (avoids 'is' matching 'bishaa')
            for candidate in ax_tokens + en_tokens:
                if abs(len(candidate) - len(tok)) <= 2 and len(candidate) >= 3:
                    sim = fuzz.ratio(tok, candidate)
                    if sim >= 85:
                        scored_dict[idx] = max(scored_dict.get(idx, 0), sim)
                        tok_matched = True

        if tok_matched:
            verified_tokens.append(tok)
        else:
            unknown_tokens.append(tok)

    # Match Amharic tokens directly
    for am_tok in amharic_tokens:
        am_matched = False
        for idx, d in enumerate(dictionary):
            if am_tok in d["amharic"]:
                scored_dict[idx] = max(scored_dict.get(idx, 0), 100)
                am_matched = True
        if am_matched:
            verified_tokens.append(am_tok)
        else:
            unknown_tokens.append(am_tok)

    sorted_indices = sorted(scored_dict.keys(), key=lambda i: scored_dict[i], reverse=True)[:12]
    dict_hits = [dictionary[i] for i in sorted_indices]

    # Retrieve up to 3 Grade 1 textbook passages matching content tokens
    lesson_hits = []
    if content_tokens:
        token_set = set(content_tokens)
        for lesson in corpus:
            l_tokens = {normalize_token(w) for w in re.findall(r"[a-zA-Z’'`]+", lesson)}
            if token_set & l_tokens:
                lesson_hits.append(lesson[:600])
                if len(lesson_hits) >= 3:
                    break

    return dict_hits, lesson_hits, verified_tokens, unknown_tokens

def verify_afaa_xonso_output(ai_text: str, dict_hits: list[dict], lesson_hits: list[str]) -> list[str]:
    """
    Audits Afaa Xonso tokens in Gemini's output against the verified dataset
    and returns any unverified tokens so hallucinations are immediately flagged.
    """
    allowed = set(VALID_WORD_SET) | ENGLISH_KNOWN_WORDS | EN_STOPWORDS | {
        "afaa", "xonso", "konso", "english", "amharic", "grammar", "spelling",
        "meaning", "word", "words", "sentence", "verified", "dictionary", "textbook",
        "not", "found", "missing", "note", "translation", "example", "check", "correct",
    }
    for d in dict_hits:
        for w in re.findall(r"[a-zA-Z’'`]+", d["afaa_xonso"].lower()):
            allowed.add(normalize_token(w))
    for l in lesson_hits:
        for w in re.findall(r"[a-zA-Z’'`]+", l.lower()):
            allowed.add(normalize_token(w))

    unverified = []
    seen = set()
    for raw_w in re.findall(r"[a-zA-Z’'`]+", ai_text):
        norm = normalize_token(raw_w)
        if len(norm) > 2 and norm not in allowed and norm not in seen:
            seen.add(norm)
            unverified.append(raw_w)
    return unverified[:6]

def search_dictionary_entries(query: str, limit: int = 15) -> list[dict]:
    """Instant substring + fuzzy dictionary search for inline cards."""
    q_lower = clean_text(query).lower()
    if not q_lower:
        return []

    exact_or_sub = []
    seen_indices = set()

    for idx, d in enumerate(dictionary):
        if (
            q_lower in d["afaa_xonso"].lower()
            or q_lower in d["english"].lower()
            or q_lower in d["amharic"].lower()
        ):
            exact_or_sub.append(d)
            seen_indices.add(idx)
            if len(exact_or_sub) >= limit:
                return exact_or_sub

    if len(exact_or_sub) < limit:
        choices = {
            idx: f"{d['afaa_xonso']} {d['english']} {d['amharic']}"
            for idx, d in enumerate(dictionary)
            if idx not in seen_indices
        }
        fuzzy_hits = process.extract(
            q_lower,
            choices,
            scorer=fuzz.WRatio,
            limit=limit - len(exact_or_sub),
            score_cutoff=70,
        )
        for _, _, idx in fuzzy_hits:
            exact_or_sub.append(dictionary[idx])

    return exact_or_sub

# ---------------------------------------------------------------------------
# 5. Keyboards & Strictly Grounded AI Tutor
# ---------------------------------------------------------------------------
def get_main_keyboard(prefill: str = "") -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🔍 Search Afaa Xonso Word",
                switch_inline_query_current_chat=prefill,
            )
        ],
        [
            InlineKeyboardButton(
                "📤 Share Dictionary in Another Chat",
                switch_inline_query="",
            ),
            InlineKeyboardButton(
                "🚀 Open Full Learning App",
                web_app=WebAppInfo(url=MINI_APP_URL),
            ),
        ],
    ])

def get_inline_result_keyboard(qid: str, prefill: str = "") -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🌐 Translate", callback_data=f"ai:tr:{qid}"),
            InlineKeyboardButton("✍️ Grammar Check", callback_data=f"ai:gr:{qid}"),
        ],
        [
            InlineKeyboardButton(
                "🔍 Search Another Word",
                switch_inline_query_current_chat=prefill,
            )
        ],
    ])

def _sync_ask_tutor(user_text: str, task_mode: str = "Translate to/from English") -> tuple[list[dict], str]:
    """
    Strictly grounded AI Tutor with zero-context hard stop, word-level coverage disclosure,
    and post-generation vocabulary audit to eliminate hallucinations.
    """
    spell_issues = check_spelling(user_text)
    dict_hits, lesson_hits, verified_tokens, unknown_tokens = retrieve_verified_context(user_text)

    # Hard Stop: If nothing in the query matches the verified dictionary or textbook,
    # do NOT call Gemini (prevents hallucinating Oromo/Somali/invented words).
    if not dict_hits and not lesson_hits:
        return spell_issues, (
            "⚠️ <b>Not found in verified Afaa Xonso dataset.</b>\n"
            "No matching words were found in the 3,100-entry dictionary or Grade 1 textbook, "
            "so I cannot reliably translate or verify this text without guessing.\n\n"
            "<i>Tip: Try simpler root words or check double vowels (aa) and double consonants (tt, nn).</i>"
        )

    if not client:
        return spell_issues, "⚠️ Missing GEMINI_API_KEY."

    prompt = f"""You are an expert Afaa Xonso (Konso) language tutor and writing assistant.
Task: {task_mode}

STRICT ANTI-HALLUCINATION RULES (MANDATORY):
1. Use ONLY the Afaa Xonso words and sentences present in DICTIONARY CONTEXT and TEXTBOOK CONTEXT below.
2. NEVER invent, guess, or borrow words from Oromo, Somali, or any other language.
3. VERIFIED INPUT WORDS: {json.dumps(verified_tokens, ensure_ascii=False)}
4. UNVERIFIED/MISSING INPUT WORDS (NOT IN DATASET): {json.dumps(unknown_tokens, ensure_ascii=False)}
5. If any word in UNVERIFIED/MISSING INPUT WORDS is needed for a full translation, explicitly state which word(s) are missing from the dictionary instead of guessing them.
6. Preserve exact vowel length (a vs aa) and consonant doubling (t vs tt, n vs nn) from the context.
7. Output clean plain text only (no markdown asterisks or backticks). Keep the reply brief and clear for Telegram.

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
        raw_reply = clean_text(interaction.output_text)
        formatted_reply = esc(raw_reply)

        # Post-generation vocabulary audit
        unverified_out = verify_afaa_xonso_output(raw_reply, dict_hits, lesson_hits)
        if unverified_out:
            flagged = ", ".join(f"<code>{esc(w)}</code>" for w in unverified_out)
            formatted_reply += f"\n\n⚠️ <i>Unverified token(s) not in dictionary:</i> {flagged}"

        return spell_issues, formatted_reply
    except Exception as e:
        logger.error(f"Gemini API error: {e}")
        return spell_issues, "⚠️ AI Tutor is temporarily busy. Please try again in a moment."

# ---------------------------------------------------------------------------
# 6. Inline Query Handler (@bot_username query)
# ---------------------------------------------------------------------------
async def inline_query_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = clean_text(update.inline_query.query)
    results = []

    if not query:
        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title="🇪🇹 Type an English, Afaa Xonso, or Amharic word...",
                description="Example: bishaa, water, or Saara tika kolumaati",
                thumbnail_url=DICT_THUMB_URL,
                thumbnail_width=96,
                thumbnail_height=96,
                input_message_content=InputTextMessageContent(
                    "🇪🇹 <b>Afaa Xonso AI</b> — Tap below to search any word or check spelling!",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("🔍 Search Another Word", switch_inline_query_current_chat="")
                ]]),
            )
        )
        await update.inline_query.answer(results, cache_time=5)
        return

    # Persist full query under short UUIDs (avoids Telegram's 64-byte result_id / callback limit)
    qid_tr = uuid.uuid4().hex[:16]
    qid_gr = uuid.uuid4().hex[:16]
    save_cached_query(qid_tr, query, "Translate to/from English")
    save_cached_query(qid_gr, query, "Check grammar & spelling")

    issues = check_spelling(query)
    spell_html = format_spell_issues_html(issues)
    preview_text = query[:38] + ("..." if len(query) > 38 else "")

    # A. Live AI Tutor Inline Cards (for multi-word sentences or unmatched single words)
    matches = search_dictionary_entries(query, limit=15)
    if len(query.split()) >= 2 or not matches:
        results.append(
            InlineQueryResultArticle(
                id=f"tr:{qid_tr}",
                title=f"🌐 Translate with AI Tutor: '{preview_text}'",
                description="Tap to translate using verified Afaa Xonso dictionary & textbook",
                thumbnail_url=AI_THUMB_URL,
                thumbnail_width=96,
                thumbnail_height=96,
                input_message_content=InputTextMessageContent(
                    f"🌐 <b>Afaa Xonso Translation</b>\n"
                    f"Input: <code>{esc(query)}</code>\n\n"
                    f"⏳ <i>Checking verified dictionary &amp; generating translation...</i>",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=get_inline_result_keyboard(qid_tr),
            )
        )
        results.append(
            InlineQueryResultArticle(
                id=f"gr:{qid_gr}",
                title=f"✍️ Grammar & Spelling Check: '{preview_text}'",
                description="Tap to analyze orthography, vowel length & grammar",
                thumbnail_url=SPELL_THUMB_URL,
                thumbnail_width=96,
                thumbnail_height=96,
                input_message_content=InputTextMessageContent(
                    f"✍️ <b>Afaa Xonso Grammar &amp; Spelling</b>\n"
                    f"Input: <code>{esc(query)}</code>\n\n"
                    f"⏳ <i>Analyzing orthography &amp; grammar...</i>",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=get_inline_result_keyboard(qid_gr),
            )
        )

    # B. Instant Orthography Spellcheck Card
    if len(query.split()) >= 2 or issues:
        spell_body = spell_html if spell_html else "✅ Orthography looks good!"
        plain_preview = re.sub(r"<[^>]+>", "", spell_body).replace("\n", " | ")[:95]
        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title="✅ Instant Spellcheck Report (Tap to send)",
                description=plain_preview,
                thumbnail_url=SPELL_THUMB_URL,
                thumbnail_width=96,
                thumbnail_height=96,
                input_message_content=InputTextMessageContent(
                    f"✍️ <b>Afaa Xonso Spellcheck</b>\nInput: <code>{esc(query)}</code>\n\n{spell_body}",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=get_inline_result_keyboard(qid_gr),
            )
        )

    # C. Instant Trilingual Dictionary Cards (with clean 96x96 icon thumbnail)
    for d in matches:
        ax = d["afaa_xonso"]
        en = d["english"]
        am = d["amharic"]
        pos = f" ({d['pos']})" if d["pos"] else ""
        subj = f" • <i>{esc(d['subject'])}</i>" if d["subject"] else ""

        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title=f"📖 {ax}{pos}",
                description=f"🇬🇧 {en} | 🇪🇹 {am}",
                thumbnail_url=DICT_THUMB_URL,
                thumbnail_width=96,
                thumbnail_height=96,
                input_message_content=InputTextMessageContent(
                    f"📖 <b>{esc(ax)}</b>{esc(pos)}{subj}\n"
                    f"🇬🇧 {esc(en)}\n"
                    f"🇪🇹 {esc(am)}",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("🔍 Search Another Word", switch_inline_query_current_chat="")
                ]]),
            )
        )

    await update.inline_query.answer(results[:20], cache_time=10)

# ---------------------------------------------------------------------------
# 7. Chosen Inline Result & Button Callback Handlers (Live Edits)
# ---------------------------------------------------------------------------
async def chosen_inline_result_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Edits the inline message automatically when user taps Translate or Grammar Check."""
    chosen = update.chosen_inline_result
    if not chosen or not chosen.inline_message_id:
        return

    res_id = chosen.result_id or ""
    if not (res_id.startswith("tr:") or res_id.startswith("gr:")):
        return

    qid = res_id.split(":", 1)[1]
    cached = get_cached_query(qid)
    query_text = cached[0] if cached else clean_text(chosen.query)
    task_mode = (
        "Translate to/from English"
        if res_id.startswith("tr:")
        else "Check grammar & spelling"
    )
    header = (
        "🌐 <b>Afaa Xonso Translation</b>"
        if res_id.startswith("tr:")
        else "✍️ <b>Afaa Xonso Grammar &amp; Spelling</b>"
    )

    issues, ai_reply = await asyncio.to_thread(_sync_ask_tutor, query_text, task_mode)
    spell_html = format_spell_issues_html(issues)
    spell_block = f"{spell_html}\n\n" if spell_html else ""

    final_text = (
        f"{header}\n"
        f"Input: <code>{esc(query_text)}</code>\n\n"
        f"{spell_block}{ai_reply}"
    )

    try:
        await context.bot.edit_message_text(
            inline_message_id=chosen.inline_message_id,
            text=final_text[:4090],
            parse_mode=ParseMode.HTML,
            reply_markup=get_inline_result_keyboard(qid),
        )
    except Exception as e:
        logger.warning(f"Could not edit inline message: {e}")

async def button_callback_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handles taps on the '🌐 Translate' and '✍️ Grammar Check' inline buttons."""
    query = update.callback_query
    if not query or not query.data:
        return

    await query.answer("Analyzing with verified Afaa Xonso dataset...")

    parts = query.data.split(":", 2)
    if len(parts) != 3 or parts[0] != "ai":
        return

    mode_code, qid = parts[1], parts[2]
    cached = get_cached_query(qid)
    if not cached:
        await query.answer("Query expired. Please run inline search again.", show_alert=True)
        return

    user_text, _ = cached
    task_mode = (
        "Translate to/from English"
        if mode_code == "tr"
        else "Check grammar & spelling"
    )
    header = (
        "🌐 <b>Afaa Xonso Translation</b>"
        if mode_code == "tr"
        else "✍️ <b>Afaa Xonso Grammar &amp; Spelling</b>"
    )

    issues, ai_reply = await asyncio.to_thread(_sync_ask_tutor, user_text, task_mode)
    spell_html = format_spell_issues_html(issues)
    spell_block = f"{spell_html}\n\n" if spell_html else ""

    final_text = (
        f"{header}\n"
        f"Input: <code>{esc(user_text)}</code>\n\n"
        f"{spell_block}{ai_reply}"
    )

    try:
        if query.inline_message_id:
            await context.bot.edit_message_text(
                inline_message_id=query.inline_message_id,
                text=final_text[:4090],
                parse_mode=ParseMode.HTML,
                reply_markup=get_inline_result_keyboard(qid),
            )
        elif query.message:
            await query.edit_message_text(
                text=final_text[:4090],
                parse_mode=ParseMode.HTML,
                reply_markup=get_inline_result_keyboard(qid),
            )
    except Exception as e:
        logger.warning(f"Callback edit failed: {e}")

# ---------------------------------------------------------------------------
# 8. Direct Chat Commands & AI Tutor
# ---------------------------------------------------------------------------
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "🇪🇹 <b>Nagaa! Welcome to Afaa Xonso AI!</b>\n\n"
        "• Tap <b>🔍 Search Afaa Xonso Word</b> below to look up any English, Afaa Xonso, or Amharic word right in the chat bar.\n"
        "• Type a sentence in inline mode (<code>@botname sentence</code>) for grounded translation &amp; grammar checks.\n"
        "• Or send any message directly here for AI feedback.",
        parse_mode=ParseMode.HTML,
        reply_markup=get_main_keyboard(""),
    )

async def chat_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_text = clean_text(update.message.text)
    if not user_text:
        return

    qid = uuid.uuid4().hex[:16]
    save_cached_query(qid, user_text, "Check grammar & spelling")

    issues, ai_reply = await asyncio.to_thread(
        _sync_ask_tutor, user_text, "Check grammar & spelling"
    )
    spell_html = format_spell_issues_html(issues)
    spell_header = f"{spell_html}\n\n" if spell_html else "✅ Orthography looks good!\n\n"

    await update.message.reply_text(
        f"{spell_header}{ai_reply}"[:4090],
        parse_mode=ParseMode.HTML,
        reply_markup=get_inline_result_keyboard(qid),
    )

async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Unhandled Telegram update error:", exc_info=context.error)

# ---------------------------------------------------------------------------
# 9. Health Check Server & Continuous Auto-Restart Loop
# ---------------------------------------------------------------------------
class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Afaa Xonso Telegram Inline Bot is running!")

    def log_message(self, format, *args):
        pass

def run_health_server() -> None:
    port = int(os.environ.get("PORT", 10000))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    server.serve_forever()

def keep_alive_pinger() -> None:
    if not RENDER_EXTERNAL_URL:
        return
    while True:
        time.sleep(600)
        try:
            urllib.request.urlopen(RENDER_EXTERNAL_URL, timeout=10)
            logger.info("Keep-alive ping successful.")
        except Exception as e:
            logger.warning(f"Keep-alive ping failed: {e}")

def main() -> None:
    threading.Thread(target=run_health_server, daemon=True).start()
    threading.Thread(target=keep_alive_pinger, daemon=True).start()

    while True:
        try:
            app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
            app.add_handler(CommandHandler("start", start_cmd))
            app.add_handler(InlineQueryHandler(inline_query_handler))
            app.add_handler(ChosenInlineResultHandler(chosen_inline_result_handler))
            app.add_handler(CallbackQueryHandler(button_callback_handler))
            app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, chat_handler))
            app.add_error_handler(error_handler)

            logger.info("Afaa Xonso Inline Bot is running continuously...")
            app.run_polling(
                allowed_updates=Update.ALL_TYPES,
                drop_pending_updates=True,
                poll_interval=0.5,
                timeout=30,
            )
        except Exception as e:
            logger.error(f"Polling crashed ({e}); restarting in 5 seconds...")
            time.sleep(5)

if __name__ == "__main__":
    main()
