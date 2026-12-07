import asyncio
import html
import json
import logging
import os
import re
import threading
import time
import urllib.request
import uuid
from collections import Counter, OrderedDict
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
# 1. Load Verified Afaa Xonso Datasets (Exact Parity with streamlit_app.py)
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
    """Safely escape text for Telegram HTML parse mode."""
    return html.escape(str(text or ""))


# ---------------------------------------------------------------------------
# 2. Build Spellchecker Index (Exact Parity with streamlit_app.py)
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


def check_spelling(sentence: str) -> list[dict]:
    """
    Mirrors streamlit_app.py check_spelling() with top-3 RapidFuzz suggestions
    for both invalid orthography letters (g, v, z) and vowel/consonant doubling.
    """
    words = re.findall(r"[a-zA-Z’'`]+", sentence)
    issues = []
    for w in words:
        w_norm = w.lower().replace("’", "'").replace("`", "'")
        bad_chars = [c for c in w if c in INVALID_LETTERS]
        if bad_chars:
            suggestions = [
                m[0] for m in process.extract(w_norm, VALID_WORDS, scorer=fuzz.WRatio, limit=3)
            ]
            issues.append({
                "word": w,
                "reason": f"Non-Afaa Xonso letter(s): {', '.join(bad_chars)}",
                "suggestions": suggestions,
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


def format_spell_issues_plain(issues: list[dict]) -> str:
    if not issues:
        return "✅ Orthography looks good!"
    parts = []
    for item in issues:
        sugg = ", ".join(item.get("suggestions", []))
        parts.append(f"{item['word']}: {item['reason']}" + (f" -> {sugg}" if sugg else ""))
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# 3. Dictionary Search & Bounded Query Cache (Bypasses 64-byte Telegram limit)
# ---------------------------------------------------------------------------
QUERY_CACHE: OrderedDict[str, str] = OrderedDict()
MAX_CACHE_SIZE = 500


def store_query(text: str) -> str:
    token = uuid.uuid4().hex[:12]
    QUERY_CACHE[token] = text
    while len(QUERY_CACHE) > MAX_CACHE_SIZE:
        QUERY_CACHE.popitem(last=False)
    return token


def get_cached_query(token: str) -> str:
    return QUERY_CACHE.get(token, "")


def search_dictionary_entries(query: str, limit: int = 15) -> list[dict]:
    """Exact substring match first (matching streamlit_app.py), with fuzzy fallback."""
    q = query.strip().lower()
    if not q:
        return []

    exact_or_sub = []
    seen = set()

    for idx, d in enumerate(dictionary):
        if (
            q in d.get("english", "").lower()
            or q in d.get("afaa_xonso", "").lower()
            or q in d.get("amharic", "").lower()
        ):
            exact_or_sub.append(d)
            seen.add(idx)
            if len(exact_or_sub) >= limit:
                return exact_or_sub

    if len(exact_or_sub) < limit:
        choices = {
            idx: f"{d.get('afaa_xonso', '')} {d.get('english', '')} {d.get('amharic', '')}"
            for idx, d in enumerate(dictionary)
            if idx not in seen
        }
        fuzzy_hits = process.extract(
            q,
            choices,
            scorer=fuzz.WRatio,
            limit=limit - len(exact_or_sub),
            score_cutoff=70,
        )
        for _, _, idx in fuzzy_hits:
            exact_or_sub.append(dictionary[idx])

    return exact_or_sub


# ---------------------------------------------------------------------------
# 4. Grounded Gemini AI Tutor (Exact Parity with streamlit_app.py)
# ---------------------------------------------------------------------------
def _sync_ask_tutor(user_text: str, task_mode: str = "Check grammar, spelling & translate") -> tuple[list[dict], str]:
    q_words = set(re.findall(r"[a-zA-Z’']+", user_text.lower()))
    dict_hits = [
        d for d in dictionary
        if q_words & set(
            re.findall(
                r"[a-zA-Z’']+",
                (d.get("english", "") + " " + d.get("afaa_xonso", "")).lower(),
            )
        )
    ][:12]

    lesson_hits = [
        get_lesson_text(l)[:600]
        for l in corpus
        if q_words & set(re.findall(r"[a-zA-Z’']+", get_lesson_text(l).lower()))
    ][:3]

    spell_issues = check_spelling(user_text)

    if not client:
        return spell_issues, "⚠️ Missing <code>GEMINI_API_KEY</code> on the server."

    prompt = f"""You are an expert Afaa Xonso (Konso) language tutor and writing assistant on Telegram.
Task: {task_mode}
Use ONLY the verified Afaa Xonso dictionary entries and Grade 1 textbook excerpts below. Do not invent Afaa Xonso words. Pay close attention to vowel length (a vs aa) and consonant doubling (t vs tt, n vs nn). Keep explanations concise and clear for Telegram chat using plain text (avoid markdown asterisks).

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
        return spell_issues, f"⚠️ AI Tutor error: {esc(e)}"


# ---------------------------------------------------------------------------
# 5. Inline Keyboards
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


def get_inline_result_keyboard(query_token: str = "", prefill: str = "") -> InlineKeyboardMarkup:
    buttons = []
    if query_token:
        buttons.append([
            InlineKeyboardButton(
                "🤖 Ask AI Tutor (Grammar & Translate)",
                callback_data=f"ai:{query_token}",
            )
        ])
    buttons.append([
        InlineKeyboardButton(
            "🔍 Search Word",
            switch_inline_query_current_chat=prefill,
        ),
        InlineKeyboardButton(
            "📱 Mini App",
            url=MINI_APP_URL,
        ),
    ])
    return InlineKeyboardMarkup(buttons)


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
                title="🇪🇹 Type an English, Afaa Xonso, or Amharic word or sentence...",
                description="Example: bishaa, water, or Saara tika kolumaati ante",
                input_message_content=InputTextMessageContent(
                    "🇪🇹 <b>Afaa Xonso AI</b> — Tap below to search any word or check spelling!",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=get_inline_result_keyboard(prefill=""),
            )
        )
        await update.inline_query.answer(results, cache_time=5)
        return

    q_token = store_query(query)
    issues = check_spelling(query)
    spell_html = format_spell_issues_html(issues)
    spell_plain = format_spell_issues_plain(issues)

    # Card 1: Instant Orthography & Spellcheck Card
    results.append(
        InlineQueryResultArticle(
            id=f"sp_{q_token}",
            title="✍️ Spellcheck & Orthography (Tap to send)",
            description=spell_plain[:95],
            input_message_content=InputTextMessageContent(
                f"✍️ <b>Afaa Xonso Spellcheck</b>\n"
                f"Input: <code>{esc(query)}</code>\n\n"
                f"{spell_html}",
                parse_mode=ParseMode.HTML,
            ),
            reply_markup=get_inline_result_keyboard(query_token=q_token, prefill=query),
        )
    )

    # Card 2: Live AI Tutor Card (auto-updates via ChosenInlineResultHandler OR button tap)
    preview = query if len(query) <= 38 else query[:35] + "..."
    results.append(
        InlineQueryResultArticle(
            id=f"ai_{q_token}",
            title=f"🤖 Ask AI Tutor: '{preview}'",
            description="Tap to translate, check grammar, and explain words with Gemini AI",
            input_message_content=InputTextMessageContent(
                f"🤖 <b>Afaa Xonso AI Tutor</b>\n"
                f"Input: <code>{esc(query)}</code>\n\n"
                f"{spell_html}\n\n"
                f"⏳ <i>Analyzing with Gemini AI... (or tap button below)</i>",
                parse_mode=ParseMode.HTML,
            ),
            reply_markup=get_inline_result_keyboard(query_token=q_token, prefill=""),
        )
    )

    # Card 3+: Instant Trilingual Dictionary Matches (matching streamlit_app.py)
    matches = search_dictionary_entries(query, limit=15)
    for d in matches:
        ax = d.get("afaa_xonso", "")
        en = d.get("english", "")
        am = d.get("amharic", "")
        pos = f" ({d.get('pos')})" if d.get("pos") else ""
        subj = f" • {d.get('subject')}" if d.get("subject") else ""
        word_token = store_query(ax or query)

        results.append(
            InlineQueryResultArticle(
                id=f"dc_{uuid.uuid4().hex[:12]}",
                title=f"📖 {ax}{pos}{subj}",
                description=f"🇬🇧 {en} | 🇪🇹 {am}",
                input_message_content=InputTextMessageContent(
                    f"📖 <b>{esc(ax)}</b>{esc(pos)}<i>{esc(subj)}</i>\n"
                    f"🇬🇧 {esc(en)}\n"
                    f"🇪🇹 {esc(am)}",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=get_inline_result_keyboard(query_token=word_token, prefill=""),
            )
        )

    await update.inline_query.answer(results, cache_time=5, is_personal=True)


async def chosen_inline_result_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Fires automatically when a user selects the 'Ask AI Tutor' inline card."""
    chosen = update.chosen_inline_result
    if not chosen or not chosen.result_id.startswith("ai_"):
        return

    token = chosen.result_id[3:]
    user_text = get_cached_query(token) or (chosen.query or "").strip()
    if not user_text or not chosen.inline_message_id:
        return

    issues, ai_reply = await asyncio.to_thread(_sync_ask_tutor, user_text)
    spell_html = format_spell_issues_html(issues)

    try:
        await context.bot.edit_message_text(
            inline_message_id=chosen.inline_message_id,
            text=(
                f"🤖 <b>Afaa Xonso AI Tutor</b>\n"
                f"Input: <code>{esc(user_text)}</code>\n\n"
                f"{spell_html}\n\n"
                f"{ai_reply}"
            ),
            parse_mode=ParseMode.HTML,
            reply_markup=get_inline_result_keyboard(prefill=""),
        )
    except Exception as e:
        logger.warning(f"Could not edit inline message: {e}")


async def inline_button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Fallback button handler so AI Tutor works in ANY chat even without /setinlinefeedback."""
    cq = update.callback_query
    if not cq or not cq.data or not cq.data.startswith("ai:"):
        return

    await cq.answer("🤖 Generating AI Tutor analysis...")
    token = cq.data[3:]
    user_text = get_cached_query(token)
    if not user_text:
        await cq.answer("Query expired — please search again.", show_alert=True)
        return

    issues, ai_reply = await asyncio.to_thread(_sync_ask_tutor, user_text)
    spell_html = format_spell_issues_html(issues)
    updated_text = (
        f"🤖 <b>Afaa Xonso AI Tutor</b>\n"
        f"Input: <code>{esc(user_text)}</code>\n\n"
        f"{spell_html}\n\n"
        f"{ai_reply}"
    )

    try:
        if cq.inline_message_id:
            await context.bot.edit_message_text(
                inline_message_id=cq.inline_message_id,
                text=updated_text,
                parse_mode=ParseMode.HTML,
                reply_markup=get_inline_result_keyboard(prefill=""),
            )
        elif cq.message:
            await cq.edit_message_text(
                text=updated_text,
                parse_mode=ParseMode.HTML,
                reply_markup=get_main_keyboard(""),
            )
    except Exception as e:
        logger.warning(f"Callback edit failed: {e}")


# ---------------------------------------------------------------------------
# 7. Direct Chat Commands & AI Tutor
# ---------------------------------------------------------------------------
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "🇪🇹 <b>Nagaa! Welcome to Afaa Xonso AI!</b>\n\n"
        "• Tap <b>🔍 Search Afaa Xonso Word</b> below to look up any English, Afaa Xonso, or Amharic word, run spellcheck, or ask the AI Tutor right in any chat.\n"
        "• Or send any sentence directly here for instant orthography &amp; AI grammar feedback.",
        parse_mode=ParseMode.HTML,
        reply_markup=get_main_keyboard(""),
    )


async def chat_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_text = (update.message.text or "").strip()
    if not user_text:
        return

    issues, ai_reply = await asyncio.to_thread(_sync_ask_tutor, user_text)
    spell_header = f"{format_spell_issues_html(issues)}\n\n"

    await update.message.reply_text(
        f"{spell_header}{ai_reply}",
        parse_mode=ParseMode.HTML,
        reply_markup=get_main_keyboard(""),
    )


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Unhandled Telegram update error:", exc_info=context.error)


# ---------------------------------------------------------------------------
# 8. Health Check Server & Continuous Keep-Alive for Render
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
# 9. Entry Point with Auto-Restart Resilience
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
