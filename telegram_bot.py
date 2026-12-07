import os
import json
import re
import uuid
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from collections import Counter
from rapidfuzz import process, fuzz
from google import genai
from telegram import (
    Update,
    InlineQueryResultArticle,
    InputTextMessageContent,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    WebAppInfo,
)
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    InlineQueryHandler,
    ContextTypes,
    filters,
)

# 1. Load your verified Afaa Xonso datasets
with open("afaa_xonso_dictionary_final.json", "r", encoding="utf-8") as f:
    dictionary = json.load(f)

with open("afaa_xonso_grade1_corpus.json", "r", encoding="utf-8") as f:
    corpus = json.load(f)

def get_lesson_text(item):
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return item.get("text") or item.get("sentence") or item.get("content") or " ".join(str(v) for v in item.values())
    return str(item)

# 2. Build Spellchecker Index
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

def check_spelling(sentence):
    words = re.findall(r"[a-zA-Z’'`]+", sentence)
    issues = []
    for w in words:
        w_norm = w.lower().replace("’", "'").replace("`", "'")
        bad_chars = [c for c in w if c in INVALID_LETTERS]
        if bad_chars:
            issues.append(f"❌ *{w}*: non-Afaa Xonso letter(s) `{', '.join(bad_chars)}`")
        elif w_norm not in word_counts and len(w_norm) > 2:
            matches = process.extract(w_norm, VALID_WORDS, scorer=fuzz.WRatio, limit=3)
            if matches and matches[0][1] >= 75:
                sugg = ", ".join(f"`{m[0]}`" for m in matches)
                issues.append(f"⚠️ *{w}*: check double vowels/consonants → {sugg}")
    return issues

# 3. Initialize Gemini Client & App URL
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
MINI_APP_URL = "https://afaa-xonso-ai-learn.streamlit.app"
client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None

def get_search_keyboard(prefill=""):
    """Creates clickable inline buttons that trigger inline word search right in the chat bar."""
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(
                "🔍 Search Afaa Xonso Word",
                switch_inline_query_current_chat=prefill
            )
        ],
        [
            InlineKeyboardButton(
                "📤 Share Dictionary in Another Chat",
                switch_inline_query=""
            ),
            InlineKeyboardButton(
                "🚀 Open Full Learning App",
                web_app=WebAppInfo(url=MINI_APP_URL)
            )
        ]
    ])

def ask_ai_tutor(user_text):
    spell_issues = check_spelling(user_text)
    q_words = set(re.findall(r"[a-zA-Z’']+", user_text.lower()))
    dict_hits = [
        d for d in dictionary
        if q_words & set(re.findall(r"[a-zA-Z’']+", (d.get("english", "") + " " + d.get("afaa_xonso", "")).lower()))
    ][:10]
    lesson_hits = [
        get_lesson_text(l)[:500] for l in corpus
        if q_words & set(re.findall(r"[a-zA-Z’']+", get_lesson_text(l).lower()))
    ][:2]

    if not client:
        return "⚠️ Missing GEMINI_API_KEY."

    prompt = f"""You are an expert Afaa Xonso (Konso) tutor on Telegram.
Use ONLY the verified dictionary and Grade 1 textbook context below. Do not invent Afaa Xonso words. Keep replies short and clear for Telegram chat.

DICTIONARY: {json.dumps(dict_hits, ensure_ascii=False)}
TEXTBOOK: {json.dumps(lesson_hits, ensure_ascii=False)}
SPELLCHECK: {json.dumps(spell_issues, ensure_ascii=False)}

USER INPUT: {user_text}"""
    try:
        res = client.interactions.create(model="gemini-3.5-flash-lite", input=prompt)
        return res.output_text
    except Exception as e:
        return f"AI Tutor error: {e}"

# 4. Handle Inline Queries (@bot_username query)
async def inline_query_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.inline_query.query.strip()
    results = []

    if not query:
        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title="🇪🇹 Type an English, Afaa Xonso, or Amharic word...",
                description="Example: bishaa, water, or Saara tika kolumaati",
                input_message_content=InputTextMessageContent(
                    "🇪🇹 *Afaa Xonso AI* — Tap below to search any word or check spelling!",
                    parse_mode="Markdown"
                ),
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("🔍 Search Another Word", switch_inline_query_current_chat="")
                ]])
            )
        )
        await update.inline_query.answer(results, cache_time=5)
        return

    q_lower = query.lower()

    # A. Instant Spellcheck Card (if user types 2+ words)
    issues = check_spelling(query)
    if len(query.split()) >= 2:
        spell_summary = "\n".join(issues) if issues else "✅ Orthography looks good!"
        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title="✍️ Spellcheck Result (Tap to send)",
                description=spell_summary.replace("*", "").replace("`", "")[:90],
                input_message_content=InputTextMessageContent(
                    f"✍️ *Afaa Xonso Spellcheck*\nInput: `{query}`\n\n{spell_summary}",
                    parse_mode="Markdown"
                ),
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("🔍 Search Word", switch_inline_query_current_chat="")
                ]])
            )
        )

    # B. Instant Trilingual Dictionary Cards (top 15 matches)
    matches = [
        d for d in dictionary
        if q_lower in d.get("english", "").lower()
        or q_lower in d.get("afaa_xonso", "").lower()
        or q_lower in d.get("amharic", "").lower()
    ][:15]

    for d in matches:
        ax = d.get("afaa_xonso", "")
        en = d.get("english", "")
        am = d.get("amharic", "")
        pos = f" ({d.get('pos')})" if d.get("pos") else ""
        results.append(
            InlineQueryResultArticle(
                id=str(uuid.uuid4()),
                title=f"📖 {ax}{pos}",
                description=f"🇬🇧 {en} | 🇪🇹 {am}",
                input_message_content=InputTextMessageContent(
                    f"📖 *{ax}*{pos}\n🇬🇧 {en}\n🇪🇹 {am}",
                    parse_mode="Markdown"
                ),
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("🔍 Search Another Word", switch_inline_query_current_chat="")
                ]])
            )
        )

    await update.inline_query.answer(results, cache_time=10)

# 5. Direct Chat Commands & AI Tutor
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🇪🇹 *Nagaa! Welcome to Afaa Xonso AI!*\n\n"
        "• Tap *🔍 Search Afaa Xonso Word* below to look up any English, Afaa Xonso, or Amharic word right in the chat bar.\n"
        "• Or send any sentence directly here for AI grammar & spelling feedback.",
        parse_mode="Markdown",
        reply_markup=get_search_keyboard("")
    )

async def chat_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text
    issues = check_spelling(user_text)
    spell_header = ("\n".join(issues) + "\n\n") if issues else ""
    ai_reply = ask_ai_tutor(user_text)
    await update.message.reply_text(
        f"{spell_header}{ai_reply}",
        parse_mode="Markdown",
        reply_markup=get_search_keyboard("")
    )

# 6. Health Check Server for Render
class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Afaa Xonso Telegram Inline Bot is running!")
    def log_message(self, format, *args):
        pass

def run_health_server():
    port = int(os.environ.get("PORT", 10000))
    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    server.serve_forever()

if __name__ == "__main__":
    threading.Thread(target=run_health_server, daemon=True).start()
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(InlineQueryHandler(inline_query_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, chat_handler))
    print("Afaa Xonso Inline Bot is running...")
    app.run_polling()
