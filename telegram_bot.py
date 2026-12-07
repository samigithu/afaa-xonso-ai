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
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer

from google import genai
from rapidfuzz import fuzz, process
from telegram import (
    ChosenInlineResult,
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

# Cache for pending inline AI queries (result_id -> user_query)
PENDING_INLINE_AI: dict[str, str] = {}

# ---------------------------------------------------------------------------
# 1. Load Verified Afaa Xonso Datasets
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
    """Safely escape text for Telegram HTML parse mode so special chars never crash replies."""
    return html.escape(str(text or ""))


# ---------------------------------------------------------------------------
# 2. Build Spellchecker & Fast Search Index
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


def check_spelling(sentence: str) -> list[str]:
    """Returns HTML-formatted orthography and gemination/vowel-length hints."""
    words = re.findall(r"[a-zA-Z’'`]+", sentence)
    issues = []
    for w in words:
        w_norm = w.lower().replace("’", "'").replace("`", "'")
        bad_chars = [c for c in w if c in INVALID_LETTERS]
        if bad_chars:
            issues.append(
                f"❌ <b>{esc(w)}</b>: non-Afaa Xonso letter(s) <code>{esc(', '.join(bad_chars))}</code>"
            )
        elif w_norm not in word_counts and len(w_norm) > 2:
            matches = process.extract(w_norm, VALID_WORDS, scorer=fuzz.WRatio, limit=3)
            if matches and matches[0][1] >= 75:
                sugg = ", ".join(f"<code>{esc(m[0])}</code>" for m in matches)
                issues.append(f"⚠️ <b>{esc(w)}</b>: check double vowels/consonants → {sugg}")
    return issues


def search_dictionary_entries(query: str, limit: int = 12) -> list[dict]:
    """Combines instant substring matching with fuzzy fallback for typos."""
    q_lower = query.lower().strip()
    if not q_lower:
        return []

    exact_or_sub = []
    seen_indices = set()

    # 1. Prioritize prefix/substring matches
    for idx, d in enumerate(dictionary):
        ax = d.get("afaa_xonso", "").lower()
        en = d.get("english", "").lower()
        am = d.get("amharic", "").lower()
        if q_lower in ax or q_lower in en or q_lower in am:
            exact_or_sub.append(d)
            seen_indices.add(idx)
            if len(exact_or_sub) >= limit:
                return exact_or_sub

    # 2. Fuzzy fallback if fewer than `limit` matches found
    if len(exact_or_sub) < limit:
        choices = {
            idx: f"{d.get('afaa_xonso', '')} {d.get('english', '')} {d.get('amharic', '')}"
            for idx, d in enumerate(dictionary)
            if idx not in seen_indices
        }
        fuzzy_hits = process.extract(
            q_lower,
            choices,
            scorer=fuzz.WRatio,
            limit=limit - len(exact_or_sub),
            score_cutoff=68,
        )
        for _, _, idx in fuzzy_hits:
            exact_or_sub.append(dictionary[idx])

    return exact_or_sub


# ---------------------------------------------------------------------------
# 3. Keyboards & Non-Blocking AI Tutor
# ---------------------------------------------------------------------------
def get_search_keyboard(prefill: str = "") -> InlineKeyboardMarkup:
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


def _sync_ask_ai_tutor(user_text: str, spell_issues: list[str]) -> str:
    """Synchronous Gemini call executed inside a worker thread."""
    if not client:
        return "⚠️ Missing GEMINI_API_KEY."

    q_words = set(re.findall(r"[a-zA-Z’']+", user_text.lower()))
    dict_hits = [
        d for d in dictionary
        if q_words & set(
            re.findall(
                r"[a-zA-Z’']+",
                (d.get("english", "") + " " + d.get("afaa_xonso", "")).lower(),
            )
        )
    ][:10]

    lesson_hits = [
        get_lesson_text(l)[:500]
        for l in corpus
        if q_words & set(re.findall(r"[a-zA-Z’']+", get_lesson_text(l).lower()))
    ][:2]

    prompt = f"""You are an expert Afaa Xonso (Konso) tutor on Telegram.
Use ONLY the verified dictionary and Grade 1 textbook context below. Do not invent Afaa Xonso words.
Keep replies concise, clear, and use plain text (no markdown asterisks).

DICTIONARY: {json.dumps(dict_hits, ensure_ascii=False)}
TEXTBOOK: {json.dumps(lesson_hits, ensure_ascii=False)}
SPELLCHECK: {json.dumps(spell_issues, ensure_ascii=False)}

USER INPUT: {user_text}"""

    try:
        res = client.interactions.create(model="gemini-3.5-flash-lite", input=prompt)
        return esc(res.output_text)
    except Exception as e:
        logger.error(f"Gemini API error: {e}")
        return "⚠️ AI Tutor is temporarily busy. Please try again in a moment."


# ---------------------------------------------------------------------------
# 4. Inline Query & Live Inline AI Result Handlers (@bot_username query)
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

    # A. Live AI Tutor Inline Card (edits message automatically after user taps it)
    if client:
        ai_result_id = f"ai_{uuid.uuid4().hex[:16]}"
        PENDING_INLINE_AI[ai_result_id] = query
        if len(PENDING_INLINE_AI) > 500:
            PENDING_INLINE_AI.pop(next(iter(PENDING_INLINE_AI)))

        preview_text = query[:40]
        results.append(
            InlineQueryResultArticle(
                id=ai_result_id,
                title=f"🤖 Ask AI Tutor: '{preview_text}'",
                description="Tap to translate or explain grammar live in this chat",
                input_message_content=InputTextMessageContent(
                    f"🤖 <b>Afaa Xonso AI Tutor</b>\n<i>Query:</i> {esc(query)}\n\n⏳ <i>Thinking...</i>",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("🔍 Search Another Word", switch_inline_query_current_chat="")
                ]]),
            )
        )

    # B. Instant Spellcheck Card (shown whenever user types 2+ words or has spelling issues)
    issues = check_spelling(query)
    if len(query.split()) >= 2 or issues:
        spell_summary = "\n".join(issues) if issues else "✅ Orthography looks good!"
        plain_preview = re.sub(r"<[^>]+>", "", spell_summary).replace("\n", " | ")[:95]
        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title="✍️ Spellcheck Result (Tap to send)",
                description=plain_preview,
                input_message_content=InputTextMessageContent(
                    f"✍️ <b>Afaa Xonso Spellcheck</b>\nInput: <code>{esc(query)}</code>\n\n{spell_summary}",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("🔍 Search Word", switch_inline_query_current_chat="")
                ]]),
            )
        )

    # C. Instant Trilingual Dictionary Cards (up to 12 matches)
    matches = search_dictionary_entries(query, limit=12)
    for d in matches:
        ax = d.get("afaa_xonso", "")
        en = d.get("english", "")
        am = d.get("amharic", "")
        pos_raw = d.get("pos", "")
        pos = f" ({pos_raw})" if pos_raw else ""

        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title=f"📖 {ax}{pos}",
                description=f"🇬🇧 {en} | 🇪🇹 {am}",
                input_message_content=InputTextMessageContent(
                    f"📖 <b>{esc(ax)}</b>{esc(pos)}\n🇬🇧 {esc(en)}\n🇪🇹 {esc(am)}",
                    parse_mode=ParseMode.HTML,
                ),
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("🔍 Search Another Word", switch_inline_query_current_chat="")
                ]]),
            )
        )

    await update.inline_query.answer(results, cache_time=5)


async def chosen_inline_result_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Edits the inline message live once Gemini finishes generating the AI Tutor response."""
    chosen: ChosenInlineResult = update.chosen_inline_result
    if not chosen or not chosen.result_id.startswith("ai_"):
        return

    query = PENDING_INLINE_AI.pop(chosen.result_id, chosen.query or "").strip()
    if not query or not chosen.inline_message_id:
        return

    issues = check_spelling(query)
    spell_header = ("\n".join(issues) + "\n\n") if issues else ""
    ai_reply = await asyncio.to_thread(_sync_ask_ai_tutor, query, issues)

    final_text = (
        f"🤖 <b>Afaa Xonso AI Tutor</b>\n"
        f"<i>Query:</i> {esc(query)}\n\n"
        f"{spell_header}{ai_reply}"
    )

    try:
        await context.bot.edit_message_text(
            inline_message_id=chosen.inline_message_id,
            text=final_text[:4096],
            parse_mode=ParseMode.HTML,
            reply_markup=InlineKeyboardMarkup([[
                InlineKeyboardButton("🔍 Search Another Word", switch_inline_query_current_chat="")
            ]]),
        )
    except Exception as e:
        logger.error(f"Failed to edit inline AI message: {e}")


# ---------------------------------------------------------------------------
# 5. Direct Chat Commands & Non-Blocking AI Tutor
# ---------------------------------------------------------------------------
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "🇪🇹 <b>Nagaa! Welcome to Afaa Xonso AI!</b>\n\n"
        "• Tap <b>🔍 Search Afaa Xonso Word</b> below to look up any English, Afaa Xonso, or Amharic word right in the chat bar.\n"
        "• Or send any sentence directly here for AI grammar &amp; spelling feedback.",
        parse_mode=ParseMode.HTML,
        reply_markup=get_search_keyboard(""),
    )


async def chat_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_text = (update.message.text or "").strip()
    if not user_text:
        return

    issues = check_spelling(user_text)
    spell_header = ("\n".join(issues) + "\n\n") if issues else ""

    ai_reply = await asyncio.to_thread(_sync_ask_ai_tutor, user_text, issues)

    await update.message.reply_text(
        f"{spell_header}{ai_reply}",
        parse_mode=ParseMode.HTML,
        reply_markup=get_search_keyboard(""),
    )


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Prevents unhandled exceptions from crashing the polling loop."""
    logger.error("Unhandled Telegram update error:", exc_info=context.error)


# ---------------------------------------------------------------------------
# 6. Health Check Server & Continuous Keep-Alive for Render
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
    """Pings Render's external URL every 10 minutes to help prevent idle sleep."""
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
# 7. Entry Point with Auto-Restart Resilience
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
