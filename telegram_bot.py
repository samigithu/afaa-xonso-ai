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

if not TELEGRAM_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN environment variable is missing.")

client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None

# ---------------------------------------------------------------------------
# 1. Persistent SQLite Query Store (No 64-byte Telegram callback truncation)
# ---------------------------------------------------------------------------
DB_PATH = "inline_queries.db"
_db_lock = threading.Lock()

def init_db() -> None:
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS query_store (
                qid TEXT PRIMARY KEY,
                query_text TEXT NOT NULL,
                task_mode TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.commit()
        conn.close()

def save_query(query_text: str, task_mode: str = "Translate to/from English") -> str:
    qid = uuid.uuid4().hex[:12]
    now = time.time()
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("DELETE FROM query_store WHERE created_at < ?", (now - 86400,))
        conn.execute(
            "INSERT OR REPLACE INTO query_store (qid, query_text, task_mode, created_at) VALUES (?, ?, ?, ?)",
            (qid, query_text, task_mode, now),
        )
        conn.commit()
        conn.close()
    return qid

def load_query(qid: str) -> tuple[str, str] | None:
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute(
            "SELECT query_text, task_mode FROM query_store WHERE qid = ?",
            (qid,),
        ).fetchone()
        conn.close()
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

def esc(text: str) -> str:
    """Escape text for Telegram HTML parse mode so special chars never break messages."""
    return html.escape(str(text or ""))

# ---------------------------------------------------------------------------
# 3. Build Spellchecker & Grounded Retrieval Index (Aligned with streamlit_app.py)
# ---------------------------------------------------------------------------
word_counts = Counter()
for entry in dictionary:
    for w in re.findall(r"[a-zA-Z’'`]+", entry.get("afaa_xonso", "").lower()):
        if len(w) > 1:
            word_counts[w.replace("’", "'").replace("`", "'")] += 5

for lesson in corpus:
    for w in re.findall(r"[a-zA-Z’'`]+", get_lesson_text(lesson).lower()):
        if len(w) > 1:
            word_counts[w.replace("’", "'").replace("`", "'")] += 1

VALID_WORDS = list(word_counts.keys())
INVALID_LETTERS = set("gvzGVZ")

DICT_SEARCH_CHOICES = {
    idx: f"{d.get('afaa_xonso', '')} {d.get('english', '')} {d.get('amharic', '')}".lower()
    for idx, d in enumerate(dictionary)
}
CORPUS_TEXTS = [get_lesson_text(l)[:600] for l in corpus]
CORPUS_SEARCH_CHOICES = {idx: txt.lower() for idx, txt in enumerate(CORPUS_TEXTS)}

def check_spelling(sentence: str) -> list[dict]:
    """Mirrors streamlit_app.py spellcheck logic with fuzzy suggestions for all errors."""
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
        sugg_str = ", ".join(f"<code>{esc(s)}</code>" for s in item.get("suggestions", []))
        arrow = f" → {sugg_str}" if sugg_str else ""
        lines.append(f"❌ <b>{esc(item['word'])}</b>: {esc(item['reason'])}{arrow}")
    return "\n".join(lines)

def search_dictionary_entries(query: str, limit: int = 15) -> list[dict]:
    """Instant substring lookup with RapidFuzz fallback."""
    q_lower = query.lower().strip()
    if not q_lower:
        return []

    results = []
    seen = set()

    # 1. Exact/prefix/substring match
    for idx, d in enumerate(dictionary):
        if (
            q_lower in d.get("afaa_xonso", "").lower()
            or q_lower in d.get("english", "").lower()
            or q_lower in d.get("amharic", "").lower()
        ):
            results.append(d)
            seen.add(idx)
            if len(results) >= limit:
                return results

    # 2. Fuzzy fallback
    remaining = {idx: txt for idx, txt in DICT_SEARCH_CHOICES.items() if idx not in seen}
    fuzzy_hits = process.extract(
        q_lower,
        remaining,
        scorer=fuzz.WRatio,
        limit=limit - len(results),
        score_cutoff=70,
    )
    for _, _, idx in fuzzy_hits:
        results.append(dictionary[idx])

    return results

def retrieve_grounded_context(user_text: str) -> tuple[list[dict], list[str]]:
    """
    Hybrid exact + fuzzy retrieval of up to 12 dictionary entries and 3 textbook passages
    so Gemini always receives verified Afaa Xonso vocabulary and never hallucinates.
    """
    q_words = set(re.findall(r"[a-zA-Z’']+", user_text.lower()))
    dict_hits = []
    seen_dict = set()

    # Exact token overlap first
    for idx, d in enumerate(dictionary):
        entry_tokens = set(
            re.findall(
                r"[a-zA-Z’']+",
                (d.get("english", "") + " " + d.get("afaa_xonso", "")).lower(),
            )
        )
        if q_words & entry_tokens:
            dict_hits.append(d)
            seen_dict.add(idx)
            if len(dict_hits) >= 12:
                break

    # Fuzzy token fallback for inflections or vowel-length typos
    if len(dict_hits) < 12:
        for token in q_words:
            if len(token) < 3:
                continue
            fuzzy_matches = process.extract(
                token,
                DICT_SEARCH_CHOICES,
                scorer=fuzz.partial_ratio,
                limit=4,
                score_cutoff=78,
            )
            for _, _, idx in fuzzy_matches:
                if idx not in seen_dict:
                    dict_hits.append(dictionary[idx])
                    seen_dict.add(idx)
                    if len(dict_hits) >= 12:
                        break
            if len(dict_hits) >= 12:
                break

    lesson_hits = []
    seen_lessons = set()
    for idx, txt in enumerate(CORPUS_TEXTS):
        lesson_tokens = set(re.findall(r"[a-zA-Z’']+", txt.lower()))
        if q_words & lesson_tokens:
            lesson_hits.append(txt)
            seen_lessons.add(idx)
            if len(lesson_hits) >= 3:
                break

    if len(lesson_hits) < 3 and user_text.strip():
        fuzzy_lessons = process.extract(
            user_text.lower(),
            CORPUS_SEARCH_CHOICES,
            scorer=fuzz.partial_ratio,
            limit=3 - len(lesson_hits),
            score_cutoff=70,
        )
        for _, _, idx in fuzzy_lessons:
            if idx not in seen_lessons:
                lesson_hits.append(CORPUS_TEXTS[idx])
                seen_lessons.add(idx)

    return dict_hits, lesson_hits

# ---------------------------------------------------------------------------
# 4. Strictly Grounded Gemini AI Tutor (No Hallucination Guardrails)
# ---------------------------------------------------------------------------
def _sync_ask_ai_tutor(
    user_text: str,
    task_mode: str = "Translate to/from English",
) -> tuple[list[dict], str]:
    spell_issues = check_spelling(user_text)
    dict_hits, lesson_hits = retrieve_grounded_context(user_text)

    if not client:
        return spell_issues, "⚠️ Missing GEMINI_API_KEY on server."

    prompt = f"""You are an expert Afaa Xonso (Konso) language tutor and writing assistant.
Task: {task_mode}
STRICT GROUNDING RULES:
1. Use ONLY the verified Afaa Xonso dictionary entries and Grade 1 textbook excerpts below.
2. NEVER invent, guess, or borrow words from Oromo, Somali, or other languages.
3. If an exact translation or word is NOT present in DICTIONARY CONTEXT or TEXTBOOK CONTEXT, explicitly say which word(s) are not in the verified dictionary and show only the closest matching verified entries from context.
4. Pay close attention to vowel length (a vs aa) and consonant doubling (t vs tt, n vs nn), and never use g, v, or z in Afaa Xonso words.
5. Keep explanations concise and clear for Telegram mobile readers using plain text (do not use Markdown asterisks or backticks).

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
        return spell_issues, "⚠️ AI Tutor is temporarily unavailable. Please try again shortly."

# ---------------------------------------------------------------------------
# 5. Inline Keyboards
# ---------------------------------------------------------------------------
def get_direct_chat_keyboard(prefill: str = "") -> InlineKeyboardMarkup:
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

# ---------------------------------------------------------------------------
# 6. Inline Query, Chosen Inline Result & Callback Handlers
# ---------------------------------------------------------------------------
async def inline_query_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = (update.inline_query.query or "").strip()
    results = []

    if not query:
        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title="🇪🇹 Type an English, Afaa Xonso, or Amharic word...",
                description="Example: bishaa, water, or Saara tika kolumaati",
                input_message_content=InputTextMessageContent(
                    "🇪🇹 <b>Afaa Xonso AI</b> — Tap below to search any word or translate a sentence!",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("🔍 Start Typing Query", switch_inline_query_current_chat="")
                ]]),
            )
        )
        await update.inline_query.answer(results, cache_time=5)
        return

    preview = query if len(query) <= 42 else query[:39] + "..."

    # 1. AI Translate Card (Auto-resolves when chosen if inline feedback enabled, or via tap)
    qid_tr = save_query(query, "Translate to/from English")
    results.append(
        InlineQueryResultArticle(
            id=f"tr_{qid_tr}",
            title=f"🌐 Translate: '{preview}'",
            description="Grounded English ↔ Afaa Xonso translation (Tap to send)",
            input_message_content=InputTextMessageContent(
                f"🌐 <b>Translating:</b> <code>{esc(query)}</code>\n<i>⏳ Fetching verified Afaa Xonso translation...</i>",
                parse_mode=ParseMode.HTML,
            ),
            reply_markup=get_inline_result_keyboard(qid_tr, query),
        )
    )

    # 2. Instant Spellcheck & Grammar Card
    issues = check_spelling(query)
    spell_html = format_spell_issues_html(issues)
    plain_spell = re.sub(r"<[^>]+>", "", spell_html).replace("\n", " | ")[:95]
    qid_gr = save_query(query, "Check grammar & spelling")
    results.append(
        InlineQueryResultArticle(
            id=f"gr_{qid_gr}",
            title="✍️ Orthography & Grammar Check",
            description=plain_spell,
            input_message_content=InputTextMessageContent(
                f"✍️ <b>Afaa Xonso Orthography Check</b>\nInput: <code>{esc(query)}</code>\n\n{spell_html}",
                parse_mode=ParseMode.HTML,
            ),
            reply_markup=get_inline_result_keyboard(qid_gr, query),
        )
    )

    # 3. Trilingual Dictionary Cards (up to 15 matches with pos + subject tags)
    matches = search_dictionary_entries(query, limit=15)
    for d in matches:
        ax = d.get("afaa_xonso", "")
        en = d.get("english", "")
        am = d.get("amharic", "")
        pos = f" ({d.get('pos')})" if d.get("pos") else ""
        subj = f" • {d.get('subject')}" if d.get("subject") else ""
        qid_word = save_query(ax or query, "Explain words & build sentences")

        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title=f"📖 {ax}{pos}{subj}",
                description=f"🇬🇧 {en} | 🇪🇹 {am}",
                input_message_content=InputTextMessageContent(
                    f"📖 <b>{esc(ax)}</b>{esc(pos)}{esc(subj)}\n🇬🇧 {esc(en)}\n🇪🇹 {esc(am)}",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=get_inline_result_keyboard(qid_word, ax),
            )
        )

    await update.inline_query.answer(results, cache_time=10)

async def chosen_inline_result_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Automatically replaces the placeholder message when user picks the 🌐 Translate inline card."""
    chosen = update.chosen_inline_result
    if not chosen or not chosen.inline_message_id:
        return

    result_id = chosen.result_id or ""
    if not result_id.startswith("tr_"):
        return

    qid = result_id[3:]
    stored = load_query(qid)
    query_text = stored[0] if stored else (chosen.query or "").strip()
    if not query_text:
        return

    issues, ai_reply = await asyncio.to_thread(
        _sync_ask_ai_tutor, query_text, "Translate to/from English"
    )
    spell_block = f"\n\n{format_spell_issues_html(issues)}" if issues else ""

    await context.bot.edit_message_text(
        inline_message_id=chosen.inline_message_id,
        text=(
            f"🌐 <b>Afaa Xonso AI Translation</b>\n"
            f"Input: <code>{esc(query_text)}</code>{spell_block}\n\n{ai_reply}"
        ),
        parse_mode=ParseMode.HTML,
        reply_markup=get_inline_result_keyboard(qid, query_text),
    )

async def inline_button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handles taps on 🌐 Translate or ✍️ Grammar Check buttons attached to inline messages."""
    cq = update.callback_query
    if not cq or not cq.data:
        return

    parts = cq.data.split(":", 2)
    if len(parts) != 3 or parts[0] != "ai":
        await cq.answer()
        return

    mode_code, qid = parts[1], parts[2]
    stored = load_query(qid)
    if not stored:
        await cq.answer("Session expired — please type @botname again.", show_alert=True)
        return

    query_text, _ = stored
    task_mode = "Translate to/from English" if mode_code == "tr" else "Check grammar & spelling"
    header_label = "🌐 Afaa Xonso AI Translation" if mode_code == "tr" else "✍️ Afaa Xonso AI Grammar Check"

    await cq.answer("Analyzing with verified dictionary...")

    issues, ai_reply = await asyncio.to_thread(_sync_ask_ai_tutor, query_text, task_mode)
    spell_block = f"\n\n{format_spell_issues_html(issues)}" if issues else ""
    final_text = (
        f"<b>{header_label}</b>\n"
        f"Input: <code>{esc(query_text)}</code>{spell_block}\n\n{ai_reply}"
    )

    if cq.inline_message_id:
        await context.bot.edit_message_text(
            inline_message_id=cq.inline_message_id,
            text=final_text,
            parse_mode=ParseMode.HTML,
            reply_markup=get_inline_result_keyboard(qid, query_text),
        )
    elif cq.message:
        await cq.edit_message_text(
            text=final_text,
            parse_mode=ParseMode.HTML,
            reply_markup=get_inline_result_keyboard(qid, query_text),
        )

# ---------------------------------------------------------------------------
# 7. Direct Chat Commands & Non-Blocking AI Tutor
# ---------------------------------------------------------------------------
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "🇪🇹 <b>Nagaa! Welcome to Afaa Xonso AI!</b>\n\n"
        "• Tap <b>🔍 Search Afaa Xonso Word</b> below to look up any English, Afaa Xonso, or Amharic word right in the chat bar.\n"
        "• Or send any sentence directly here for grounded AI grammar &amp; translation feedback.",
        parse_mode=ParseMode.HTML,
        reply_markup=get_direct_chat_keyboard(""),
    )

async def chat_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_text = (update.message.text or "").strip()
    if not user_text:
        return

    issues, ai_reply = await asyncio.to_thread(
        _sync_ask_ai_tutor, user_text, "Check grammar & spelling"
    )
    spell_header = (format_spell_issues_html(issues) + "\n\n") if issues else ""

    await update.message.reply_text(
        f"{spell_header}{ai_reply}",
        parse_mode=ParseMode.HTML,
        reply_markup=get_direct_chat_keyboard(""),
    )

async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Unhandled Telegram update error:", exc_info=context.error)

# ---------------------------------------------------------------------------
# 8. Health Check Server & Continuous Polling Loop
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
        except Exception:
            pass

def main() -> None:
    threading.Thread(target=run_health_server, daemon=True).start()
    threading.Thread(target=keep_alive_pinger, daemon=True).start()

    while True:
        try:
            app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
            app.add_handler(CommandHandler("start", start_cmd))
            app.add_handler(InlineQueryHandler(inline_query_handler))
            app.add_handler(ChosenInlineResultHandler(chosen_inline_result_handler))
            app.add_handler(CallbackQueryHandler(inline_button_callback))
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
