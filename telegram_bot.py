I cannot directly access the raw code of telegram_bot.py or afaa_xonso_dictionary_final.json from your GitHub repository. Because I cannot view your existing file, below is a complete, standalone telegram_bot.py built around your repository's exact architecture (google-genai, rapidfuzz, python-telegram-bot, and your JSON datasets) with inline query support, orthography checking, and continuous 24/7 polling.

Complete telegram_bot.py

Save this as telegram_bot.py in the root of your repository alongside afaa_xonso_dictionary_final.json. Ensure python-telegram-bot>=20.0 is listed in your requirements.txt.
python
import json
import logging
import os
import re
from pathlib import Path
from uuid import uuid4

from google import genai
from rapidfuzz import fuzz, process
from telegram import (
    InlineQueryResultArticle,
    InputTextMessageContent,
    Update,
)
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    InlineQueryHandler,
    MessageHandler,
    filters,
)

# ---------------------------------------------------------------------------
# Configuration & Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

DICT_PATH = Path("afaa_xonso_dictionary_final.json")
CORPUS_PATH = Path("afaa_xonso_grade1_corpus.json")

# Initialize Gemini client if API key is provided
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


# ---------------------------------------------------------------------------
# Data Loading & Flexible Schema Extraction
# ---------------------------------------------------------------------------
def load_json_data(path: Path) -> list:
    if not path.exists():
        logger.warning(f"Dataset not found at {path}")
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        # Flatten dictionary if keyed by word/ID
        return [{"key": k, **v} if isinstance(v, dict) else {"key": k, "value": v} for k, v in data.items()]
    return data if isinstance(data, list) else []


DICTIONARY = load_json_data(DICT_PATH)
CORPUS = load_json_data(CORPUS_PATH)


def extract_entry_fields(entry: dict) -> tuple[str, str, str, str]:
    """
    Safely extracts (afaa_xonso, english, amharic, pos) regardless of exact JSON key names.
    Adjust the key candidates below if your JSON uses different field names.
    """
    xonso = (
        entry.get("afaa_xonso")
        or entry.get("xonso")
        or entry.get("konso")
        or entry.get("word")
        or entry.get("key")
        or ""
    )
    english = (
        entry.get("english")
        or entry.get("en")
        or entry.get("meaning")
        or entry.get("definition")
        or ""
    )
    amharic = (
        entry.get("amharic")
        or entry.get("am")
        or ""
    )
    pos = (
        entry.get("pos")
        or entry.get("part_of_speech")
        or entry.get("category")
        or ""
    )
    return str(xonso).strip(), str(english).strip(), str(amharic).strip(), str(pos).strip()


# Pre-build search index for fast inline lookup
SEARCH_INDEX = []
for idx, item in enumerate(DICTIONARY):
    xonso, english, amharic, pos = extract_entry_fields(item)
    searchable_text = f"{xonso} {english} {amharic}".strip()
    if searchable_text:
        SEARCH_INDEX.append((idx, searchable_text, xonso, english, amharic, pos))


# ---------------------------------------------------------------------------
# Core NLP: Orthography Check, Dictionary Search & Gemini RAG
# ---------------------------------------------------------------------------
def check_orthography(text: str) -> list[str]:
    """Checks Afaa Xonso text against standard Latin orthography rules."""
    warnings = []
    forbidden = set(re.findall(r"[gvzGVZ]", text))
    if forbidden:
        letters = ", ".join(sorted(forbidden))
        warnings.append(f"Non-standard letters detected: `{letters}` (avoid g, v, z in standard Afaa Xonso).")
    return warnings


def search_dictionary(query: str, limit: int = 8) -> list[tuple[str, str, str, str, float]]:
    """Performs fuzzy matching across Afaa Xonso, English, and Amharic entries."""
    if not SEARCH_INDEX or not query:
        return []

    choices = {i: row[1] for i, row in enumerate(SEARCH_INDEX)}
    matches = process.extract(
        query,
        choices,
        scorer=fuzz.WRatio,
        limit=limit,
        score_cutoff=55,
    )

    results = []
    for _, score, idx in matches:
        _, xonso, english, amharic, pos = SEARCH_INDEX[idx]
        results.append((xonso, english, amharic, pos, score))
    return results


def ask_gemini_tutor(user_prompt: str, context_entries: list[tuple[str, str, str, str, float]]) -> str:
    """Grounded AI response using retrieved dictionary entries."""
    if not gemini_client:
        return "AI Tutor is offline (missing `GEMINI_API_KEY`)."

    context_lines = [
        f"- Afaa Xonso: {x} | English: {en} | Amharic: {am} ({pos})"
        for x, en, am, pos, _ in context_entries[:6]
    ]
    context_block = "\n".join(context_lines) if context_lines else "No exact dictionary matches found."

    system_instruction = (
        "You are an Afaa Xonso (Konso) language tutor. Answer concisely using ONLY the provided "
        "verified dictionary context. Do not invent Afaa Xonso words. Keep standard orthography "
        "(no g, v, z; preserve vowel length and consonant gemination)."
    )

    prompt = f"Verified Dictionary Context:\n{context_block}\n\nUser Question: {user_prompt}"

    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={"system_instruction": system_instruction, "temperature": 0.2},
        )
        return response.text or "No response generated."
    except Exception as e:
        logger.error(f"Gemini API error: {e}")
        return "Sorry, I encountered an error reaching the AI tutor."


# ---------------------------------------------------------------------------
# Telegram Handlers (Direct Chat + Inline Mode)
# ---------------------------------------------------------------------------
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    bot_username = context.bot.username
    welcome = (
        "🇪🇹 *Afaa Xonso (Konso) AI Assistant*\n\n"
        "• *Direct Chat:* Send any word in Afaa Xonso, English, or Amharic to look it up and check spelling.\n"
        "• *AI Tutor:* Use `/ask <question>` for grammar or sentence help.\n"
        f"• *Inline Mode:* Type `@{bot_username} <word>` in *any* Telegram chat to search and share definitions instantly!"
    )
    await update.message.reply_text(welcome, parse_mode=ParseMode.MARKDOWN)


async def ask_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = " ".join(context.args).strip()
    if not query:
        await update.message.reply_text("Usage: `/ask How do you say good morning in Afaa Xonso?`", parse_mode=ParseMode.MARKDOWN)
        return

    matches = search_dictionary(query, limit=6)
    reply = ask_gemini_tutor(query, matches)
    await update.message.reply_text(reply)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (update.message.text or "").strip()
    if not text:
        return

    ortho_warnings = check_orthography(text)
    matches = search_dictionary(text, limit=5)

    lines = []
    if ortho_warnings:
        lines.append("⚠️ *Orthography Check:*\n" + "\n".join(ortho_warnings) + "\n")

    if matches:
        lines.append("📖 *Dictionary Matches:*")
        for xonso, english, amharic, pos, _ in matches:
            pos_tag = f" _({pos})_" if pos else ""
            am_tag = f" | 🇪🇹 {amharic}" if amharic else ""
            lines.append(f"• *{xonso}*{pos_tag} — {english}{am_tag}")
    else:
        lines.append("No direct dictionary match found. Try `/ask` for AI tutor assistance.")

    await update.message.reply_text("\n".join(lines), parse_mode=ParseMode.MARKDOWN)


async def inline_query_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handles @botusername <query> inline requests in any chat."""
    query = update.inline_query.query.strip()
    if not query:
        return

    results = []
    ortho_warnings = check_orthography(query)

    # 1. Show orthography warning card if non-standard letters are typed
    if ortho_warnings:
        results.append(
            InlineQueryResultArticle(
                id=str(uuid4()),
                title="⚠️ Orthography Warning",
                description=ortho_warnings[0].replace("`", ""),
                input_message_content=InputTextMessageContent(
                    f"⚠️ *Afaa Xonso Orthography Check for* `{query}`:\n{ortho_warnings[0]}",
                    parse_mode=ParseMode.MARKDOWN,
                ),
            )
        )

    # 2. Add top dictionary matches for instant insertion into chat
    matches = search_dictionary(query, limit=10)
    for xonso, english, amharic, pos, _ in matches:
        title = f"{xonso} ({pos})" if pos else xonso
        subtitle = f"{english} • {amharic}" if amharic else english

        formatted_message = f"📖 *{xonso}*"
        if pos:
            formatted_message += f" _({pos})_"
        formatted_message += f"\n• *English:* {english}"
        if amharic:
            formatted_message += f"\n• *Amharic:* {amharic}"

        results.append(
            InlineQueryResultArticle(
                id=str(uuid4()),
                title=title,
                description=subtitle,
                input_message_content=InputTextMessageContent(
                    formatted_message,
                    parse_mode=ParseMode.MARKDOWN,
                ),
            )
        )

    # 3. Fallback card if nothing matched
    if not results:
        results.append(
            InlineQueryResultArticle(
                id=str(uuid4()),
                title=f"No dictionary entry for '{query}'",
                description="Tap to send query anyway",
                input_message_content=InputTextMessageContent(
                    f"🔍 No Afaa Xonso dictionary entry found for *{query}*.",
Use code with caution.
parse_mode=ParseMode.MARKDOWN,
),
)
)
await update.inline_query.answer(results, cache_time=60)
async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
logger.error("Exception while handling an update:", exc_info=context.error)

---------------------------------------------------------------------------


Entry Point (Continuous 24/7 Polling)


---------------------------------------------------------------------------

def main() -> None:
if not TELEGRAM_BOT_TOKEN:
raise RuntimeError("TELEGRAM_BOT_TOKEN environment variable is not set.")
application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
# Register handlers
application.add_handler(CommandHandler("start", start_command))
application.add_handler(CommandHandler("help", start_command))
application.add_handler(CommandHandler("ask", ask_command))
application.add_handler(InlineQueryHandler(inline_query_handler))
application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
application.add_error_handler(error_handler)
logger.info("Afaa Xonso Telegram Bot started in continuous polling mode...")
application.run_polling(
allowed_updates=Update.ALL_TYPES,
drop_pending_updates=True,
)
if name == "main":
main()
