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

# Clean PNG thumbnails for Telegram inline cards (replaces the default '?' box)
DICT_THUMB_URL = "https://img.icons8.com/color/96/dictionary.png"
AI_THUMB_URL = "https://img.icons8.com/color/96/bot.png"
SPELL_THUMB_URL = "https://img.icons8.com/color/96/approval.png"

if not TELEGRAM_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN environment variable is missing.")

client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None

# ---------------------------------------------------------------------------
# 1. Persistent SQLite Cache for Full Inline Queries (Survives 64-byte limits)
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

def store_query(query_text: str, task_mode: str = "Translate to/from English") -> str:
    qid = uuid.uuid4().hex[:12]
    now = time.time()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO query_cache (qid, query_text, task_mode, created_at) VALUES (?, ?, ?, ?)",
            (qid, query_text, task_mode, now),
        )
        # Purge entries older than 7 days
        conn.execute("DELETE FROM query_cache WHERE created_at < ?", (now - 604800,))
        conn.commit()
    return qid

def fetch_query(qid: str) -> tuple[str, str] | None:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT query_text, task_mode FROM query_cache WHERE qid = ?",
            (qid,),
        ).fetchone()
    return (row[0], row[1]) if row else None

init_db()

# ---------------------------------------------------------------------------
# 2. Load Verified Afaa Xonso Datasets
# ---------------------------------------------------------------------------
with open("afaa_xonso_dictionary_final.json", "r", encoding="utf-8") as f:
    dictionary = json.load(f)

with open("afaa_xonso_grade1_corpus.json", "r", encoding="utf-8") as f:
    corpus = json.load(f)

def get_lesson_text(item) -> str:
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
    """Removes broken Unicode surrogates, control chars, and replacement glyphs."""
    s = str(text or "")
    s = s.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    s = s.replace("\ufffd", "")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", s)
    return s.strip()

def esc(text: str) -> str:
    return html.escape(clean_text(text))

# ---------------------------------------------------------------------------
# 3. Build Spellchecker & Hybrid Retrieval Index (Aligned with streamlit_app.py)
# ---------------------------------------------------------------------------
word_counts = Counter()
for entry in dictionary:
    for w in re.findall(r"[a-zA-Z’'`]+", clean_text(entry.get("afaa_xonso", "")).lower()):
        if len(w) > 1:
            word_counts[w.replace("’", "'").replace("`", "'")] += 5

for lesson in corpus:
    for w in re.findall(r"[a-zA-Z’'`]+", clean_text(get_lesson_text(lesson)).lower()):
        if len(w) > 1:
            word_counts[w.replace("’", "'").replace("`", "'")] += 1

VALID_WORDS = list(word_counts.keys())
INVALID_LETTERS = set("gvzGVZ")

def check_spelling_structured(sentence: str) -> list[dict]:
    """Exact mirror of streamlit_app.py spellcheck logic."""
    words = re.findall(r"[a-zA-Z’'`]+", sentence)
    issues = []
    for w in words:
        w_norm = w.lower().replace("’", "'").replace("`", "'")
        bad_chars = [c for c in w if c in INVALID_LETTERS]
        if bad_chars:
            issues.append({
                "word": w,
                "reason": f"Non-Afaa Xonso letter(s): {', '.join(bad_chars)}",
                "suggestions": [
                    m[0] for m in process.extract(w_norm, VALID_WORDS, scorer=fuzz.WRatio, limit=3)
                ],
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
        return "✅ Orthography looks good!"
    lines = []
    for item in issues:
        sugg = ", ".join(f"<code>{esc(s)}</code>" for s in item.get("suggestions", []))
        sugg_part = f" → {sugg}" if sugg else ""
        lines.append(f"⚠️ <b>{esc(item['word'])}</b>: {esc(item['reason'])}{sugg_part}")
    return "\n".join(lines)

def search_dictionary_entries(query: str, limit: int = 15) -> list[dict]:
    """Combines exact/substring lookup with RapidFuzz fallback."""
    q_lower = clean_text(query).lower()
    if not q_lower:
        return []

    results = []
    seen = set()

    # 1. Exact/substring matches
    for idx, d in enumerate(dictionary):
        ax = clean_text(d.get("afaa_xonso", "")).lower()
        en = clean_text(d.get("english", "")).lower()
        am = clean_text(d.get("amharic", "")).lower()
        if q_lower in ax or q_lower in en or q_lower in am:
            results.append(d)
            seen.add(idx)
            if len(results) >= limit:
                return results

    # 2. Fuzzy fallback
    if len(results) < limit:
        choices = {
            idx: f"{clean_text(d.get('afaa_xonso', ''))} {clean_text(d.get('english', ''))} {clean_text(d.get('amharic', ''))}"
            for idx, d in enumerate(dictionary)
            if idx not in seen
        }
        fuzzy_hits = process.extract(
            q_lower,
            choices,
            scorer=fuzz.WRatio,
            limit=limit - len(results),
            score_cutoff=70,
        )
        for _, _, idx in fuzzy_hits:
            results.append(dictionary[idx])

    return results

def retrieve_grounded_context(user_text: str) -> tuple[list[dict], list[str]]:
    """
    Retrieves up to 12 dictionary entries and 3 textbook passages using both
    token overlap and fuzzy word matching so Gemini always gets rich, verified context.
    """
    q_tokens = set(re.findall(r"[a-zA-Z’']+", user_text.lower()))
    dict_hits = []
    seen_dict = set()

    # Exact token intersection
    for idx, d in enumerate(dictionary):
        entry_tokens = set(
            re.findall(
                r"[a-zA-Z’']+",
                (clean_text(d.get("english", "")) + " " + clean_text(d.get("afaa_xonso", ""))).lower(),
            )
        )
        if q_tokens & entry_tokens:
            dict_hits.append(d)
            seen_dict.add(idx)
            if len(dict_hits) >= 12:
                break

    # Fuzzy token expansion for inflections/plurals/typos
    if len(dict_hits) < 12 and q_tokens:
        choices = {
            idx: f"{clean_text(d.get('afaa_xonso', ''))} {clean_text(d.get('english', ''))}"
            for idx, d in enumerate(dictionary)
            if idx not in seen_dict
        }
        for tok in list(q_tokens)[:6]:
            if len(tok) < 3:
                continue
            for _, score, idx in process.extract(tok, choices, scorer=fuzz.WRatio, limit=3, score_cutoff=76):
                if idx not in seen_dict:
                    dict_hits.append(dictionary[idx])
                    seen_dict.add(idx)
                    if len(dict_hits) >= 12:
                        break
            if len(dict_hits) >= 12:
                break

    # Textbook context (up to 3 passages)
    lesson_hits = []
    for l in corpus:
        l_text = clean_text(get_lesson_text(l))
        l_tokens = set(re.findall(r"[a-zA-Z’']+", l_text.lower()))
        if q_tokens & l_tokens:
            lesson_hits.append(l_text[:600])
            if len(lesson_hits) >= 3:
                break

    return dict_hits, lesson_hits

# ---------------------------------------------------------------------------
# 4. Keyboards & Grounded Gemini AI Tutor (Zero-Hallucination Prompt)
# ---------------------------------------------------------------------------
def get_start_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🔍 Search Afaa Xonso Word",
                switch_inline_query_current_chat="",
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

def get_inline_action_keyboard(qid: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🌐 Translate", callback_data=f"ai_tr:{qid}"),
            InlineKeyboardButton("✍️ Grammar Check", callback_data=f"ai_gr:{qid}"),
        ],
        [
            InlineKeyboardButton("🔍 Search Another Word", switch_inline_query_current_chat=""),
        ],
    ])

def _sync_ask_tutor(user_text: str, task_mode: str = "Translate to/from English") -> tuple[list[dict], str]:
    """Mirrors streamlit_app.py ask_tutor() with strict anti-hallucination guardrails."""
    spell_issues = check_spelling_structured(user_text)
    dict_hits, lesson_hits = retrieve_grounded_context(user_text)

    if not client:
        return spell_issues, "⚠️ Missing GEMINI_API_KEY."

    prompt = f"""You are an expert Afaa Xonso (Konso) language tutor and writing assistant.
Task: {task_mode}
STRICT RULES:
1. Use ONLY the verified Afaa Xonso dictionary entries and Grade 1 textbook excerpts below.
2. NEVER invent, guess, or borrow words from Oromo, Somali, or other languages. If a word is not in DICTIONARY CONTEXT or TEXTBOOK CONTEXT, explicitly say that word is not in the verified dictionary and list only the closest verified words provided below.
3. Pay close attention to vowel length (a vs aa) and consonant doubling (t vs tt, n vs nn), and forbid non-standard letters (g, v, z).
4. Keep explanations concise, structured, and easy to read on Telegram mobile screens (use plain text, no markdown asterisks).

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
        return spell_issues, esc(interaction.output_text)
    except Exception as e:
        logger.error(f"Gemini API error: {e}")
        return spell_issues, "⚠️ AI Tutor is temporarily busy. Please try again in a moment."

# ---------------------------------------------------------------------------
# 5. Inline Query, Chosen Inline Result & Callback Handlers
# ---------------------------------------------------------------------------
async def inline_query_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = clean_text(update.inline_query.query)
    results = []

    if not query:
        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title="🇪🇹 Type an English, Afaa Xonso, or Amharic word...",
                description="Example: bishaa, water, or Saara tika kolumaati ante",
                thumbnail_url=DICT_THUMB_URL,
                thumbnail_width=96,
                thumbnail_height=96,
                input_message_content=InputTextMessageContent(
                    "🇪🇹 <b>Afaa Xonso AI</b> — Tap below to search any word or translate a sentence!",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("🔍 Search Word", switch_inline_query_current_chat="")
                ]]),
            )
        )
        await update.inline_query.answer(results, cache_time=5)
        return

    issues = check_spelling_structured(query)
    spell_html = format_spell_issues_html(issues)
    plain_spell_preview = re.sub(r"<[^>]+>", "", spell_html).replace("\n", " | ")[:95]

    qid_tr = store_query(query, "Translate to/from English")
    qid_gr = store_query(query, "Check grammar & spelling")
    preview = query if len(query) <= 42 else query[:39] + "..."

    # 1. Instant Spellcheck Card (when 2+ words or spelling issues detected)
    if len(query.split()) >= 2 or issues:
        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title="✍️ Spellcheck Result (Tap to send)",
                description=plain_spell_preview,
                thumbnail_url=SPELL_THUMB_URL,
                thumbnail_width=96,
                thumbnail_height=96,
                input_message_content=InputTextMessageContent(
                    f"✍️ <b>Afaa Xonso Spellcheck</b>\nInput: <code>{esc(query)}</code>\n\n{spell_html}",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=get_inline_action_keyboard(qid_gr),
            )
        )

    # 2. Grounded AI Tutor: Translate Card
    results.append(
        InlineQueryResultArticle(
            id=f"tr_{qid_tr}",
            title=f"🌐 Translate with AI Tutor: '{preview}'",
            description="Grounded in verified dictionary & Grade 1 textbook",
            thumbnail_url=AI_THUMB_URL,
            thumbnail_width=96,
            thumbnail_height=96,
            input_message_content=InputTextMessageContent(
                f"🌐 <b>Afaa Xonso AI Translation</b>\n"
                f"<i>Query:</i> <code>{esc(query)}</code>\n\n"
                f"⏳ <i>Generating verified translation... (or tap Translate below)</i>",
                parse_mode=ParseMode.HTML,
            ),
            reply_markup=get_inline_action_keyboard(qid_tr),
        )
    )

    # 3. Grounded AI Tutor: Grammar & Word Explanation Card (for phrases/sentences)
    if len(query.split()) >= 2:
        results.append(
            InlineQueryResultArticle(
                id=f"gr_{qid_gr}",
                title=f"🤖 Check Grammar & Explain: '{preview}'",
                description="Analyze orthography, vowel length & word meanings",
                thumbnail_url=AI_THUMB_URL,
                thumbnail_width=96,
                thumbnail_height=96,
                input_message_content=InputTextMessageContent(
                    f"🤖 <b>Afaa Xonso AI Grammar &amp; Spelling</b>\n"
                    f"<i>Query:</i> <code>{esc(query)}</code>\n\n"
                    f"⏳ <i>Analyzing with verified dictionary... (or tap Grammar Check below)</i>",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=get_inline_action_keyboard(qid_gr),
            )
        )

    # 4. Instant Trilingual Dictionary Cards (up to 15 matches)
    matches = search_dictionary_entries(query, limit=15)
    for d in matches:
        ax = clean_text(d.get("afaa_xonso", ""))
        en = clean_text(d.get("english", ""))
        am = clean_text(d.get("amharic", ""))
        pos_raw = clean_text(d.get("pos", ""))
        subj_raw = clean_text(d.get("subject", ""))

        pos = f" ({pos_raw})" if pos_raw else ""
        subj = f" • {subj_raw}" if subj_raw else ""
        word_qid = store_query(ax or en, "Explain words & build sentences")

        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title=f"📖 {ax}{pos}{subj}",
                description=f"🇬🇧 {en} | 🇪🇹 {am}",
                thumbnail_url=DICT_THUMB_URL,
                thumbnail_width=96,
                thumbnail_height=96,
                input_message_content=InputTextMessageContent(
                    f"📖 <b>{esc(ax)}</b>{esc(pos)}{esc(subj)}\n"
                    f"🇬🇧 {esc(en)}\n"
                    f"🇪🇹 {esc(am)}",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=get_inline_action_keyboard(word_qid),
            )
        )

    await update.inline_query.answer(results, cache_time=5)

async def chosen_inline_result_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Edits the sent inline card live when /setinlinefeedback is enabled."""
    chosen = update.chosen_inline_result
    if not chosen or not chosen.inline_message_id:
        return

    res_id = chosen.result_id
    if not (res_id.startswith("tr_") or res_id.startswith("gr_")):
        return

    qid = res_id.split("_", 1)[1]
    cached = fetch_query(qid)
    query_text = cached[0] if cached else clean_text(chosen.query)
    task_mode = "Translate to/from English" if res_id.startswith("tr_") else "Check grammar & spelling"
    header_label = "🌐 <b>Afaa Xonso AI Translation</b>" if res_id.startswith("tr_") else "🤖 <b>Afaa Xonso AI Grammar &amp; Spelling</b>"

    issues, ai_reply = await asyncio.to_thread(_sync_ask_tutor, query_text, task_mode)
    spell_block = f"\n{format_spell_issues_html(issues)}" if issues else ""

    try:
        await context.bot.edit_message_text(
            inline_message_id=chosen.inline_message_id,
            text=(
                f"{header_label}\n"
                f"<i>Input:</i> <code>{esc(query_text)}</code>"
                f"{spell_block}\n\n"
                f"{ai_reply}"
            ),
            parse_mode=ParseMode.HTML,
            reply_markup=get_inline_action_keyboard(qid),
        )
    except Exception as e:
        logger.warning(f"Could not edit inline message: {e}")

async def button_callback_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handles Translate / Grammar Check buttons on any sent inline or direct message."""
    query = update.callback_query
    if not query or not query.data:
        return

    await query.answer("Analyzing with Afaa Xonso AI...")

    if ":" not in query.data:
        return

    action, qid = query.data.split(":", 1)
    cached = fetch_query(qid)
    if not cached:
        await query.answer("Session expired — please search again.", show_alert=True)
        return

    query_text, _ = cached
    if action == "ai_tr":
        task_mode = "Translate to/from English"
        header_label = "🌐 <b>Afaa Xonso AI Translation</b>"
    else:
        task_mode = "Check grammar & spelling"
        header_label = "✍️ <b>Afaa Xonso AI Grammar &amp; Spelling</b>"

    issues, ai_reply = await asyncio.to_thread(_sync_ask_tutor, query_text, task_mode)
    spell_block = f"\n{format_spell_issues_html(issues)}" if issues else ""

    new_text = (
        f"{header_label}\n"
        f"<i>Input:</i> <code>{esc(query_text)}</code>"
        f"{spell_block}\n\n"
        f"{ai_reply}"
    )

    try:
        if query.inline_message_id:
            await context.bot.edit_message_text(
                inline_message_id=query.inline_message_id,
                text=new_text,
                parse_mode=ParseMode.HTML,
                reply_markup=get_inline_action_keyboard(qid),
            )
        elif query.message:
            await query.message.edit_text(
                text=new_text,
                parse_mode=ParseMode.HTML,
                reply_markup=get_inline_action_keyboard(qid),
            )
    except Exception as e:
        logger.warning(f"Button edit error: {e}")

# ---------------------------------------------------------------------------
# 6. Direct Chat Commands & Grounded AI Tutor
# ---------------------------------------------------------------------------
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "🇪🇹 <b>Nagaa! Welcome to Afaa Xonso AI!</b>\n\n"
        "• Tap <b>🔍 Search Afaa Xonso Word</b> below to look up words or translate sentences in any chat.\n"
        "• Or send any sentence directly here for verified AI grammar, spelling &amp; translation help.",
        parse_mode=ParseMode.HTML,
        reply_markup=get_start_keyboard(),
    )

async def chat_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_text = clean_text(update.message.text)
    if not user_text:
        return

    qid = store_query(user_text, "Check grammar & spelling")
    issues, ai_reply = await asyncio.to_thread(_sync_ask_tutor, user_text, "Check grammar & spelling")
    spell_header = format_spell_issues_html(issues) + "\n\n"

    await update.message.reply_text(
        f"{spell_header}{ai_reply}",
        parse_mode=ParseMode.HTML,
        reply_markup=get_inline_action_keyboard(qid),
    )

async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Unhandled Telegram update error:", exc_info=context.error)

# ---------------------------------------------------------------------------
# 7. Health Check Server & Continuous Keep-Alive for Render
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

# ---------------------------------------------------------------------------
# 8. Entry Point with Auto-Restart Resilience
# ---------------------------------------------------------------------------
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
