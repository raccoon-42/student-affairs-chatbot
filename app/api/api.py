import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Lock

import anyio
import requests

from fastapi import Cookie, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import auth, storage
from app.conversation import Conversation, QueryRewriter, STAGE_MARKERS
from app.ratelimit import RateLimiter
from app.guardrails import ScopeGate, ABUSE_MESSAGE, REFUSALS
from app.llm import OpenRouterLLM
from app.retrieval import default_retriever
from config import settings

# Worker threads for plain def endpoints and answer streams: a stream holds
# one while it waits for its next token. 100 cut a 50-student burst's full
# answer from 10.9 s to 9.8 s, but every thread counts toward the api
# container's pids_limit (256, docker-compose.prod.yml), which 50 students
# nearly reached already (253 threads). anyio's 40 until the threads each
# question starts fit within it.
WORKER_THREADS = 40


@asynccontextmanager
async def _lifespan(app):
    """Once a day, rows past their retention period go (storage.purge_expired)."""
    anyio.to_thread.current_default_thread_limiter().total_tokens = WORKER_THREADS
    async def purge_daily():
        while True:
            try:
                purged = await asyncio.to_thread(storage.purge_expired)
                if any(purged.values()):
                    print(f"[purge] deleted {purged}", file=sys.stderr)
            except Exception as error:  # a failed purge must not stop the app
                print(f"[purge] failed: {error}", file=sys.stderr)
            await asyncio.sleep(24 * 3600)

    task = asyncio.create_task(purge_daily())
    yield
    task.cancel()


app = FastAPI(
    title="Student Affairs Chatbot API",
    description="API for querying academic calendar and regulations information",
    version="1.0.0",
    lifespan=_lifespan,
)

SESSION_TTL_SECONDS = 30 * 60


# --- localized error messages -------------------------------------------
# Every user-facing HTTP error is a key here; LocalizedError carries the key
# and _localized_error renders it in the caller's language. Language is taken
# from ?lang=, then the X-Lang header (the web UI sets it on every call),
# then Accept-Language — defaulting to Turkish.
MESSAGES = {
    "model_unsupported": {"tr": "Bu model desteklenmiyor",
                          "en": "This model is not supported"},
    "query_too_long": {"tr": "Mesaj çok uzun.",
                       "en": "The message is too long."},
    "service_unavailable": {
        "tr": "Şu anda yanıt veremiyorum — hizmette geçici bir sorun var. "
              "Lütfen daha sonra tekrar dene.",
        "en": "I can't answer right now — the service is having a temporary "
              "issue. Please try again later."},
    "google_auth_failed": {"tr": "Google kimliği doğrulanamadı",
                           "en": "Google sign-in could not be verified"},
    "no_session": {"tr": "Oturum bulunamadı", "en": "No active session"},
    "invalid_education": {"tr": "Geçersiz eğitim türü",
                          "en": "Invalid education type"},
    "not_your_conversation": {"tr": "Bu konuşma size ait değil",
                              "en": "This conversation isn't yours"},
    "invalid_conversation": {"tr": "Geçersiz konuşma içeriği",
                             "en": "Invalid conversation content"},
    "admin_forbidden": {"tr": "Bu sayfaya erişim yetkin yok",
                        "en": "You don't have access to this page"},
    "abuse_blocked": {
        "tr": "Uygunsuz dil nedeniyle mesaj gönderimin geçici olarak engellendi.",
        "en": "Messaging is temporarily blocked due to inappropriate language."},
    "spam_brake": {
        "tr": "Art arda çok fazla konu dışı ya da uygunsuz mesaj gönderdin. "
              "Lütfen bir süre sonra tekrar dene.",
        "en": "You've sent too many off-topic or inappropriate messages in a "
              "row. Please try again later."},
    "limit_user": {
        "tr": "Mesaj limitine ulaştın. Lütfen bir süre sonra tekrar dene.",
        "en": "You've reached the message limit. Please try again later."},
    "limit_anon": {
        "tr": "Mesaj limitine ulaştın. Google ile giriş yaparak daha yüksek "
              "bir limitle devam edebilirsin.",
        "en": "You've reached the message limit. Sign in with Google to "
              "continue with a higher limit."},
    "stt_not_configured": {"tr": "Ses tanıma yapılandırılmamış.",
                           "en": "Speech recognition isn't configured."},
    "stt_limit": {
        "tr": "Ses tanıma limitine ulaştın. Lütfen bir süre sonra tekrar dene.",
        "en": "You've reached the speech-recognition limit. Please try "
              "again later."},
    "title_limit": {
        "tr": "Sohbet başlığı limitine ulaştın. Lütfen bir süre sonra tekrar dene.",
        "en": "You've reached the chat-title limit. Please try again later."},
    "no_audio": {"tr": "Ses verisi yok.", "en": "No audio data."},
    "audio_too_long": {"tr": "Kayıt çok uzun.", "en": "The recording is too long."},
    "stt_failed": {"tr": "Ses tanıma başarısız oldu.",
                   "en": "Speech recognition failed."},
    "invalid_image": {"tr": "Geçersiz görsel.", "en": "Invalid image."},
    "image_too_large": {"tr": "Görsel çok büyük.", "en": "The image is too large."},
    "empty_message": {"tr": "Boş mesaj.", "en": "Empty message."},
    "busy": {
        "tr": "Şu anda çok fazla soru var. Birkaç saniye sonra tekrar dene.",
        "en": "Many students are asking right now. Please try again in a few seconds."},
    "turn_in_progress": {
        "tr": "Bu sohbette bir cevap hâlâ yazılıyor. Bitince tekrar gönder.",
        "en": "An answer is still being written in this chat. Send again once it's done."},
    "import_limit": {
        "tr": "Çok fazla konuşma aktardın. Lütfen bir süre sonra tekrar dene.",
        "en": "Too many conversations imported. Please try again later."},
    "import_quota": {
        "tr": "Kayıtlı konuşmaların depolama sınırına ulaştı.",
        "en": "Your saved conversations have reached the storage limit."},
    "invalid_feedback": {"tr": "Geçersiz değerlendirme.", "en": "Invalid rating."},
    "feedback_exists": {
        "tr": "Bu yanıtı zaten değerlendirdin.",
        "en": "You've already rated this answer."},
    "feedback_expired": {
        "tr": "Bu yanıt artık değerlendirilemiyor.",
        "en": "This answer can no longer be rated."},
    "feedback_limit": {
        "tr": "Çok fazla değerlendirme gönderdin. Lütfen bir süre sonra tekrar dene.",
        "en": "Too many ratings. Please try again later."},
}

# suffix appended to a partial streamed answer when the upstream drops
BROKE_OFF = {
    "tr": "\n\n*(Bağlantı hatası — yanıtın devamı alınamadı.)*",
    "en": "\n\n*(Connection error — the rest of the answer could not be retrieved.)*",
}


def _lang(request: Request) -> str:
    lang = request.query_params.get("lang") or request.headers.get("x-lang")
    if lang in ("tr", "en"):
        return lang
    accept = (request.headers.get("accept-language") or "").lower()
    return "en" if accept.startswith("en") else "tr"


class LocalizedError(HTTPException):
    """An HTTP error whose detail is a MESSAGES key; _localized_error renders
    it in the caller's language, so routes never hardcode a language."""
    def __init__(self, status_code: int, key: str, headers: dict | None = None):
        super().__init__(status_code=status_code, detail=key, headers=headers)
        self.key = key


@app.exception_handler(LocalizedError)
async def _localized_error(request: Request, exc: LocalizedError):
    return JSONResponse(status_code=exc.status_code,
                        content={"detail": MESSAGES[exc.key][_lang(request)]},
                        headers=exc.headers)


class ChatResponse(BaseModel):
    query: str
    response: str
    model: str
    session_id: str


@lru_cache
def _backend(name: str):
    """LLM, retriever and model names are shared by every session;
    only the conversation history is per-session."""
    retriever = default_retriever()
    llm = OpenRouterLLM()
    return llm, retriever, settings.OPENROUTER_MODEL, settings.GUARD_MODEL


_sessions: dict = {}  # (backend, session_id) -> (Conversation, last_used)
_sessions_lock = Lock()


def get_conversation(session_id: str, backend: str = "openrouter") -> Conversation:
    """One conversation per session id, evicted after SESSION_TTL_SECONDS
    of inactivity. On a cache miss the history of a persisted conversation
    is rehydrated from SQLite, so restarts don't lose context."""
    now = time.time()
    with _sessions_lock:
        for key in [k for k, (_, last_used) in _sessions.items()
                    if now - last_used > SESSION_TTL_SECONDS]:
            del _sessions[key]

        key = (backend, session_id)
        if key not in _sessions:
            llm, retriever, model, small_model = _backend(backend)
            conversation = Conversation(llm, retriever, model,
                                        gate=ScopeGate(llm, small_model),
                                        rewriter=QueryRewriter(llm, small_model, settings.IMAGE_MODEL))
            stored = storage.conversation_messages(session_id)
            if stored:
                conversation.load_history(stored)
            _sessions[key] = (conversation, now)
        conversation, _ = _sessions[key]
        _sessions[key] = (conversation, now)
        return conversation


_anon_limiter = RateLimiter(settings.CHAT_LIMIT_ANON)
_user_limiter = RateLimiter(settings.CHAT_LIMIT_USER)
# spam brake: repeated gate refusals (gibberish, off-topic floods, abuse)
_refusal_limiter = RateLimiter(settings.CHAT_REFUSAL_LIMIT, window_seconds=600)
# abuse block: a single abusive message locks the sender out for the window
_abuse_limiter = RateLimiter(limit=1, window_seconds=settings.ABUSE_BLOCK_MINUTES * 60)
# voice input has its own quota so a transcription doesn't eat a chat slot
_stt_limiter = RateLimiter(settings.STT_LIMIT)
# each title is a model call; a reply the model rambled into is no title,
# so nothing stops a client asking again but this quota
_title_limiter = RateLimiter(settings.TITLE_LIMIT)


def _limit_key(request: Request, user) -> str:
    return user["email"] if user else (request.client.host if request.client else "unknown")


def _enforce_rate_limit(request: Request, user) -> None:
    """Per-email for signed-in users, per-IP for anonymous. The anonymous
    429 message doubles as the sign-in nudge shown by the UI."""
    if _limit_key(request, user) in settings.RATELIMIT_EXEMPT:
        return  # judge suite / local eval runs
    if (_limit_key(request, user) not in settings.ABUSE_EXEMPT
            and _abuse_limiter.is_blocked(_limit_key(request, user))):
        raise LocalizedError(429, "abuse_blocked", headers={"X-Block-Reason": "abuse"})
    if _refusal_limiter.is_blocked(_limit_key(request, user)):
        raise LocalizedError(429, "spam_brake")
    if user:
        if not _user_limiter.allow(user["email"]):
            raise LocalizedError(429, "limit_user")
    else:
        if not _anon_limiter.allow(request.client.host if request.client else "unknown"):
            raise LocalizedError(429, "limit_anon")


def _refund_rate_limit(request: Request, user) -> None:
    """A turn that failed on our side (the LLM down, another turn still
    running) gives its slot back. During an outage the retries used up an
    anonymous visitor's few messages an hour on error replies."""
    if _limit_key(request, user) in settings.RATELIMIT_EXEMPT:
        return
    if user:
        _user_limiter.release(user["email"])
    else:
        _anon_limiter.release(request.client.host if request.client else "unknown")


SAVE_RETRY_SECONDS = (1, 5)  # the waits before a failed write's second and third try
# the writes after an answer, off the request; a few threads, not one per
# answer: every thread counts toward the container's pids_limit
_SAVES = ThreadPoolExecutor(max_workers=4, thread_name_prefix="save")


def _save(what: str, write, *args, **kwargs) -> bool:
    """A write that survives a passing failure (no file handle free, the
    database locked): 200 students at once lost 26 conversations' answers
    to one try. After the last try, an error line naming `what`, never the
    student's words."""
    for wait in (*SAVE_RETRY_SECONDS, None):
        try:
            write(*args, **kwargs)
            return True
        except Exception as error:
            if wait is None:
                print(f"[error] {what} not saved after {len(SAVE_RETRY_SECONDS) + 1} tries: "
                      f"{error}", file=sys.stderr)
                return False
            time.sleep(wait)


def _record_turn_usage(key: str, entries: list) -> None:
    """One usage_log row per LLM call of a finished turn (gate, rewrite,
    image, chat), written off-thread. Anonymous traffic counts too, and
    gate rows exist even for refused turns."""
    if not entries:
        return

    def write():
        for entry in entries:  # each row its own retry, so none is written twice
            _save(f"{entry['kind']} usage row", storage.record_usage, key, entry["model"],
                  entry["kind"], entry["prompt_tokens"], entry["completion_tokens"],
                  entry.get("cost"))
    _SAVES.submit(write)


def _register_refusal(request: Request, user, response_text: str) -> None:
    """Called after the answer is known — canned refusals count toward
    the spam brake; abuse additionally triggers the immediate block."""
    if response_text in REFUSALS.values():
        _refusal_limiter.record(_limit_key(request, user))
    if response_text == ABUSE_MESSAGE and _limit_key(request, user) not in settings.ABUSE_EXEMPT:
        _abuse_limiter.record(_limit_key(request, user))


TURN_TIMEOUT_SECONDS = 300  # an answer takes seconds; an older claim was never released


def _claim_turn(conversation) -> None:
    """One turn at a time per conversation. A second tab sending while an
    answer was still being written shared the first turn's history,
    sources and citation check. The claim lapses on its own, so a stream
    that never started (the browser left at once) can't lock the chat."""
    with _sessions_lock:
        started = conversation.turn_started
        if started is not None and time.time() - started < TURN_TIMEOUT_SECONDS:
            raise LocalizedError(409, "turn_in_progress")
        conversation.turn_started = time.time()


def _release_turn(conversation) -> None:
    conversation.turn_started = None


class AnswerSlots:
    """At most `limit` answers worked on at once, server-wide. A slot
    lapses on its own after `timeout` seconds, like a turn's claim, so a
    stream that never started can't keep one."""

    def __init__(self, limit: int, timeout: float = TURN_TIMEOUT_SECONDS):
        self._limit, self._timeout = limit, timeout
        self._held = {}  # slot -> when taken
        self._lock = Lock()

    def take(self):
        """A slot, or None when all are taken."""
        with self._lock:
            now = time.time()
            for slot in [s for s, taken in self._held.items() if now - taken > self._timeout]:
                del self._held[slot]
            if len(self._held) >= self._limit:
                return None
            slot = object()
            self._held[slot] = now
            return slot

    def give_back(self, slot) -> None:
        with self._lock:
            self._held.pop(slot, None)


_answer_slots = AnswerSlots(settings.MAX_CONCURRENT_ANSWERS)
BUSY_RETRY_SECONDS = 10


def _take_answer_slot(request: Request, user):
    """A slot for this answer, or 503 "busy" with the rate-limit slot given
    back: the production server's core answered about 1.6 questions a
    second, and past that every answer queued for minutes instead."""
    slot = _answer_slots.take()
    if slot is None:
        _refund_rate_limit(request, user)
        raise LocalizedError(503, "busy", headers={"Retry-After": str(BUSY_RETRY_SECONDS)})
    return slot


def _authorize_conversation(session_id: str, user) -> None:
    """A persisted conversation may only be continued or read by its
    owner. Anonymous conversation ids never reach the database, so they
    can't collide with anyone's history."""
    owner = storage.conversation_owner(session_id)
    if owner and (user is None or user["email"] != owner):
        raise LocalizedError(403, "not_your_conversation")


class GoogleCredential(BaseModel):
    credential: str


@app.get("/auth/config")
def auth_config(request: Request, auth_token: str = Cookie(None)):
    # the client id is public by design; null tells the UI to hide sign-in.
    # abuse_message lets the UI recognize the abuse refusal without
    # duplicating the string; abuse_exempt lets a dev skip the client lock.
    user = auth.sessions.get(auth_token)
    return {"client_id": settings.GOOGLE_CLIENT_ID, "abuse_message": ABUSE_MESSAGE,
            "abuse_block_seconds": settings.ABUSE_BLOCK_MINUTES * 60,
            "abuse_exempt": _limit_key(request, user) in settings.ABUSE_EXEMPT,
            "stt": bool(settings.GROQ_API_KEY),
            "context_window": settings.LLM_CONTEXT_WINDOW}


@app.post("/auth/google")
def auth_google(body: GoogleCredential, response: Response):
    try:
        user = auth.verify_google_token(body.credential)
    except ValueError:
        raise LocalizedError(401, "google_auth_failed")
    token = auth.sessions.create(user)
    response.set_cookie("auth_token", token, httponly=True, samesite="lax",
                        secure=settings.COOKIE_SECURE,
                        max_age=settings.AUTH_SESSION_TTL_DAYS * 24 * 3600)
    # read back from storage: a returning user already has education_type
    return auth.sessions.get(token)


@app.get("/auth/me")
def auth_me(auth_token: str = Cookie(None)):
    return auth.sessions.get(auth_token)


class Profile(BaseModel):
    education_type: str


@app.post("/auth/profile")
def auth_profile(body: Profile, auth_token: str = Cookie(None)):
    user = auth.sessions.get(auth_token)
    if user is None:
        raise LocalizedError(401, "no_session")
    if body.education_type not in auth.EDUCATION_TYPES:
        raise LocalizedError(422, "invalid_education")
    storage.set_education_type(user["email"], body.education_type)
    return auth.sessions.get(auth_token)


@app.post("/auth/logout")
def auth_logout(response: Response, auth_token: str = Cookie(None)):
    auth.sessions.drop(auth_token)
    response.delete_cookie("auth_token")
    return {"ok": True}


@app.get("/conversations")
def conversations(auth_token: str = Cookie(None)):
    user = auth.sessions.get(auth_token)
    if user is None:
        raise LocalizedError(401, "no_session")
    return storage.list_conversations(user["email"])


# the UI imports once per sign-in; a loop of imports filled the disk
_import_limiter = RateLimiter(settings.IMPORT_LIMIT)


class ImportedMessage(BaseModel):
    role: str
    text: str


class ConversationImport(BaseModel):
    id: str
    messages: list[ImportedMessage]
    title: str | None = None  # the model-written title the browser already has


@app.post("/conversations/import")
def conversation_import(body: ConversationImport, auth_token: str = Cookie(None)):
    """Adopt the anonymous conversation a browser kept locally, so it
    continues seamlessly after sign-in."""
    user = auth.sessions.get(auth_token)
    if user is None:
        raise LocalizedError(401, "no_session")
    owner = storage.conversation_owner(body.id)
    if owner == user["email"]:
        return {"ok": True}  # already adopted (e.g. repeated sign-in)
    if owner:
        raise LocalizedError(403, "not_your_conversation")
    if (len(body.id) > MAX_CONVERSATION_ID_CHARS or not (0 < len(body.messages) <= 200)
            or any(len(m.text) > 20000 for m in body.messages)):
        raise LocalizedError(422, "invalid_conversation")
    size = sum(len(m.text.encode()) for m in body.messages)
    if storage.stored_message_bytes(user["email"]) + size > settings.IMPORT_MAX_MB * 1_000_000:
        raise LocalizedError(413, "import_quota")
    if not _import_limiter.allow(user["email"]):
        raise LocalizedError(429, "import_limit")
    storage.import_conversation(body.id, user["email"], [
        {"role": "assistant" if m.role == "bot" else "user", "content": m.text}
        for m in body.messages
    ], title=body.title[:80] if body.title else None)
    return {"ok": True}


@app.get("/conversations/{conversation_id}")
def conversation_detail(conversation_id: str, auth_token: str = Cookie(None)):
    user = auth.sessions.get(auth_token)
    _authorize_conversation(conversation_id, user)
    return {"id": conversation_id, "messages": storage.conversation_messages(conversation_id)}


@app.delete("/conversations/{conversation_id}")
def conversation_delete(conversation_id: str, auth_token: str = Cookie(None)):
    user = auth.sessions.get(auth_token)
    if user is None:
        raise LocalizedError(401, "no_session")
    _authorize_conversation(conversation_id, user)
    storage.delete_conversation(conversation_id, user["email"])
    with _sessions_lock:
        _sessions.pop(("openrouter", conversation_id), None)
    return {"ok": True}


@app.get("/chat/sources")
def chat_sources(session_id: str, auth_token: str = Cookie(None)):
    """What the current conversation's latest answer was grounded on.
    Reads the cached conversation only — never creates one."""
    user = auth.sessions.get(auth_token)
    _authorize_conversation(session_id, user)
    with _sessions_lock:
        cached = _sessions.get(("openrouter", session_id))
    # a refusal has no sources but a turn id: its thumbs need one
    if cached and (cached[0].last_sources or cached[0].last_turn_id):
        # usage rides along: the UI fetches this after every answer, so the
        # token counter needs no extra request. So does the answer after the
        # citation check, which can differ from the streamed tokens
        return {"sources": cached[0].last_sources, "usage": cached[0].last_usage,
                "answer": cached[0].last_answer,
                # what the answer's like/dislike buttons send (POST /feedback)
                "turn_id": cached[0].last_turn_id}
    # the cache is per-process: a restart (e.g. --reload in dev) between
    # streaming and this call would lose the sources — fall back to the
    # persisted transcript's latest assistant message
    for message in reversed(storage.conversation_messages(session_id)):
        if message["role"] == "assistant" and message["sources"]:
            return {"sources": message["sources"], "usage": None}
    return {"sources": [], "usage": None}


@app.get("/chat/title")
def chat_title(request: Request, session_id: str, auth_token: str = Cookie(None)):
    """A short LLM-written title for the conversation's first exchange —
    the UI swaps its localized placeholder for it. Uses the cached
    conversation, rehydrating persisted ones on a cache miss. A titled
    conversation gets its stored title back without a model call; the
    calls that reach the model have their own quota (TITLE_LIMIT). A
    plain def: FastAPI runs it in a worker thread, so the LLM call
    doesn't stall every other request on the event loop."""
    user = auth.sessions.get(auth_token)
    _authorize_conversation(session_id, user)
    stored = storage.conversation_title(session_id)
    if stored:  # titled already: the stored title, no model call
        return {"title": stored}
    with _sessions_lock:
        cached = _sessions.get(("openrouter", session_id))
    if cached:
        conversation = cached[0]
    elif storage.conversation_owner(session_id):
        # a restart or the 30-min eviction lost the cache between the answer
        # and this call — the transcript is persisted, so rehydrate instead
        # of stranding the conversation on the placeholder title. Unpersisted
        # ids never get here (no owner), so the cache can't be grown blindly.
        conversation = get_conversation(session_id)
    else:
        return {"title": None}
    key = _limit_key(request, user)
    limited = key not in settings.RATELIMIT_EXEMPT
    if limited and not _title_limiter.allow(key):
        raise LocalizedError(429, "title_limit")
    _, _, _, small_model = _backend("openrouter")
    try:
        title, usage = conversation.suggest_title(small_model)
    except Exception as error:  # a failed title is not worth an error state
        print(f"[title] generation failed: {error}", file=sys.stderr)
        return {"title": None}
    if limited and title is None and usage is None:
        _title_limiter.release(key)  # no exchange yet: no model call, no slot
    # both writes off the request, retried like the answer's: under load a
    # locked database failed them, and the title with them (docs/adr/0032)
    if usage:
        _SAVES.submit(_save, "title usage row", storage.record_usage, _limit_key(request, user),
                      small_model, "title", usage["prompt_tokens"], usage["completion_tokens"],
                      usage.get("cost"))
    if not title or len(title) > 80:  # a rambling model is not a title
        return {"title": None}
    _SAVES.submit(_save, f"title of conversation {session_id}",
                  storage.set_conversation_title, session_id, title)  # no-op for anonymous
    return {"title": title}


@app.get("/chat/debug")
def chat_debug(session_id: str, auth_token: str = Cookie(None)):
    """CLI-style log lines for the current conversation's latest turn —
    shown in the UI when developer mode is on. Cached conversation only."""
    user = auth.sessions.get(auth_token)
    _authorize_conversation(session_id, user)
    with _sessions_lock:
        cached = _sessions.get(("openrouter", session_id))
    return {"debug": cached[0].last_debug if cached else [],
            "reference": cached[0].last_reference if cached else [],
            "usage": cached[0].last_usage if cached else None,
            # before the citation checks: the judge logs it, so a new check
            # can be replayed on old failures without a judge run
            "raw_answer": cached[0].last_raw_answer if cached else None}


_feedback_limiter = RateLimiter(settings.FEEDBACK_LIMIT)


class Feedback(BaseModel):
    session_id: str
    turn_id: str
    rating: int  # 1 like, -1 dislike; once per answer


@app.post("/feedback")
def feedback(request: Request, body: Feedback, auth_token: str = Cookie(None)):
    """A like or dislike under an answer. A dislike keeps what the answer
    was made from (Conversation.turns) for the admin page. A rating can't
    be changed or taken back. Only answers still in the conversation cache
    can be rated, which also keeps made-up turn ids out."""
    if (len(body.session_id) > MAX_CONVERSATION_ID_CHARS or len(body.turn_id) > 32
            or body.rating not in (-1, 1)):
        raise LocalizedError(422, "invalid_feedback")
    user = auth.sessions.get(auth_token)
    _authorize_conversation(body.session_id, user)
    key = _limit_key(request, user)
    if key not in settings.RATELIMIT_EXEMPT and not _feedback_limiter.allow(key):
        raise LocalizedError(429, "feedback_limit")
    with _sessions_lock:
        cached = _sessions.get(("openrouter", body.session_id))
    turn = cached[0].turns.get(body.turn_id) if cached else None
    if turn is None:
        raise LocalizedError(410, "feedback_expired")
    context = {k: v for k, v in turn.items() if k not in ("query", "response")}
    if not storage.record_feedback(body.turn_id, body.session_id, key, body.rating,
                                   turn["query"], turn["response"],
                                   context if body.rating < 0 else None):
        raise LocalizedError(409, "feedback_exists")
    return {"ok": True}


@app.get("/usage/me")
def usage_me(request: Request, days: float = 30, auth_token: str = Cookie(None)):
    """The caller's own LLM spend, broken down by pipeline step — feeds
    the settings Usage tab. Anonymous callers see their IP's usage."""
    user = auth.sessions.get(auth_token)
    return {"days": days, "usage": storage.usage_by_kind(_limit_key(request, user), days)}


def _require_admin(auth_token) -> None:
    user = auth.sessions.get(auth_token)
    if user is None or user["email"] not in settings.ADMIN_EMAILS:
        raise LocalizedError(403, "admin_forbidden")


@app.get("/admin/usage")
def admin_usage(days: float = 7, kind: str = None, auth_token: str = Cookie(None)):
    """Per-person token totals (email or IP) over the last `days`, biggest
    spender first — for spotting outliers. `kind` narrows to one call
    type (chat/gate/rewrite/image/title). ADMIN_EMAILS only; the pretty
    face is /admin.html."""
    _require_admin(auth_token)
    return {"days": days, "kind": kind, "usage": storage.usage_by_key(days, kind)}


@app.get("/admin/feedback")
def admin_feedback(days: float = 30, rating: int = None, refused: bool = False,
                         auth_token: str = Cookie(None)):
    """Rated answers, newest first; `rating` -1 for dislikes only, `refused`
    for the disliked refusals: questions the gate turned away."""
    _require_admin(auth_token)
    return {"days": days, "feedback": storage.list_feedback(days, rating, refused)}


@app.get("/admin/feedback/{feedback_id}")
def admin_feedback_detail(feedback_id: int, auth_token: str = Cookie(None)):
    """One rated answer with what it was made from: the search query, every
    chunk, the answer before the checks and the turn's log."""
    _require_admin(auth_token)
    row = storage.feedback_detail(feedback_id)
    if row is None:
        raise HTTPException(404)
    return row


@app.get("/admin/questions")
def admin_questions(days: float = 7, auth_token: str = Cookie(None)):
    """Signed-in users' questions, newest first."""
    _require_admin(auth_token)
    return {"days": days, "questions": storage.recent_questions(days)}


# the judge suites' results (tests/evaluators/llm_judge.record_case), one
# file per run, named by its start time; a case run again from the review
# page lands in <run>.attempts.jsonl beside it, no run of its own
EVAL_RUNS = settings.ROOT / "data" / "eval_results" / "runs"
_RUN_NAME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}")
# Ali's own verdict on a judged message, one line per click: "confirm" the
# judge was right, "deny" it was wrong (a pass included), with a note
EVAL_REVIEWS = settings.ROOT / "data" / "eval_results" / "reviews.jsonl"
_RERUNS = {}  # (run, suite, category, description) -> the pytest process
_SUITE_FILES = {"single": "tests/test_llm_judge.py", "conversation": "tests/test_conversations.py"}


def _run_cases(path) -> list:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _run_path(run):
    """The run's file; 404 for a name that isn't a run's, before any file access."""
    path = EVAL_RUNS / f"{run}.jsonl"
    if not _RUN_NAME.fullmatch(run) or not path.is_file():
        raise HTTPException(404)
    return path


def _attempts(run) -> list:
    return _run_cases(EVAL_RUNS / f"{run}.attempts.jsonl")


def _case_key(case):
    return (case.get("suite") or "single", case.get("category"), case.get("description"))


def _find_case(run, session_id):
    """A case of the run, or one of its attempts, by its session."""
    return next((case for case in _run_cases(_run_path(run)) + _attempts(run)
                 if case.get("session_id") == session_id), None)


def _case_id(key) -> str:
    return "|".join("" if part is None else str(part) for part in key)


def _live(run, key) -> list:
    """The steps of the case's latest run again, as its test reports them
    (tests/evaluators/llm_judge.progress): the review page shows them live."""
    case_id = _case_id(key)
    events = [e for e in _run_cases(EVAL_RUNS / f"{run}.live.jsonl") if e.get("case") == case_id]
    starts = [i for i, event in enumerate(events) if event.get("step") == "started"]
    return events[starts[-1]:] if starts else []


def _running(run, key) -> bool:
    job = _RERUNS.get((run, *key))
    return job is not None and job.poll() is None


def _can_rerun() -> bool:
    """Only where the suites and their judge are: Ali's machine, not the
    image (tests/ stays out of it)."""
    return (settings.ROOT / "tests").is_dir() and (
        settings.JUDGE_BACKEND != "claude-cli" or shutil.which("claude") is not None)


def _reviews(run=None) -> dict:
    """The latest verdict per message, (run, session_id, turn) -> entry;
    one taken back (verdict None) is gone."""
    latest = {}
    if EVAL_REVIEWS.is_file():
        for line in EVAL_REVIEWS.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line) if line else None
            if entry and (run is None or entry["run"] == run):
                latest[(entry["run"], entry["session_id"], entry["turn"])] = entry
    return {key: entry for key, entry in latest.items() if entry.get("verdict")}


def _with_reviews(run, case, reviews):
    for number, turn in enumerate(case.get("turns", [])):
        entry = reviews.get((run, case.get("session_id"), number))
        if entry:
            turn["review"] = {key: entry[key] for key in ("verdict", "note", "at")}
    return case


@app.get("/admin/evals")
def admin_evals(auth_token: str = Cookie(None)):
    """Judge runs for /review.html, newest first, with how many messages failed."""
    _require_admin(auth_token)
    runs = []
    for path in sorted(EVAL_RUNS.glob("*.jsonl"), reverse=True):
        if not _RUN_NAME.fullmatch(path.stem):
            continue
        cases = _run_cases(path)
        turns = [turn for case in cases for turn in case.get("turns", [])]
        runs.append({"run": path.stem, "cases": len(cases), "turns": len(turns),
                     "failed": sum(not turn.get("passed") for turn in turns)})
    return {"runs": runs, "can_rerun": _can_rerun()}


@app.get("/admin/evals/{run}")
def admin_eval_run(run: str, auth_token: str = Cookie(None)):
    """One run: every case with its questions, answers, sources, verdicts,
    and the attempts it was run again in."""
    _require_admin(auth_token)
    cases = _run_cases(_run_path(run))
    reviews = _reviews(run)
    attempts = [_with_reviews(run, attempt, reviews) for attempt in _attempts(run)]
    for case in cases:
        _with_reviews(run, case, reviews)
        key = _case_key(case)
        case["attempts"] = [attempt for attempt in attempts if _case_key(attempt) == key]
        case["running"] = _running(run, key)
        if case["running"]:
            case["live"] = _live(run, key)
    return {"run": run, "cases": cases}


class EvalReview(BaseModel):
    session_id: str
    turn: int  # 0-based, as the run file lists them
    verdict: str | None = None  # "confirm", "deny", or None to take it back
    note: str = ""


@app.post("/admin/evals/{run}/reviews")
def admin_eval_review(run: str, body: EvalReview, auth_token: str = Cookie(None)):
    _require_admin(auth_token)
    if body.verdict not in (None, "confirm", "deny") or len(body.note) > 2000:
        raise HTTPException(422)
    case = _find_case(run, body.session_id)
    if case is None or not 0 <= body.turn < len(case.get("turns", [])):
        raise HTTPException(404)
    EVAL_REVIEWS.parent.mkdir(parents=True, exist_ok=True)
    with EVAL_REVIEWS.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"run": run, "session_id": body.session_id, "turn": body.turn,
                            "verdict": body.verdict, "note": body.note.strip(),
                            "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False) + "\n")
    return {"ok": True}


@app.get("/admin/eval-reviews")
def admin_eval_reviews(verdict: str = None, auth_token: str = Cookie(None)):
    """Every reviewed message across runs, newest first, with what the judge
    saw: the denials, gone over later, say where the judge or a case is off."""
    _require_admin(auth_token)
    found = []
    for (run, session_id, number), entry in _reviews().items():
        if verdict and entry["verdict"] != verdict:
            continue
        try:
            case = _find_case(run, session_id)
        except HTTPException:  # the run's file is gone
            continue
        if case is None or number >= len(case.get("turns", [])):
            continue
        turn = case["turns"][number]
        found.append({"run": run, "session_id": session_id, "turn": number,
                      "category": case.get("category"), "description": case.get("description"),
                      **{key: turn.get(key) for key in ("query", "response", "expected",
                                                        "reasoning", "passed")},
                      "verdict": entry["verdict"], "note": entry.get("note", ""),
                      "at": entry["at"]})
    return {"reviews": sorted(found, key=lambda item: item["at"], reverse=True)}


@app.get("/admin/evals/{run}/live")
def admin_eval_live(run: str, session_id: str, auth_token: str = Cookie(None)):
    """A case run again, while it runs: its steps so far, answers streaming
    in as pieces. Polled twice a second, so not the whole run."""
    _require_admin(auth_token)
    case = next((c for c in _run_cases(_run_path(run)) if c.get("session_id") == session_id), None)
    if case is None:
        raise HTTPException(404)
    key = _case_key(case)
    return {"running": _running(run, key), "live": _live(run, key)}


class EvalRerun(BaseModel):
    session_id: str


@app.post("/admin/evals/{run}/rerun")
def admin_eval_rerun(run: str, body: EvalRerun, auth_token: str = Cookie(None)):
    """Run one case of a run again, in the background: its suite, narrowed
    to it (EVAL_ONLY_CASE), judged as in a full run, written beside the run
    as an attempt. A single run passes or fails by chance now and then;
    attempts side by side tell a real failure from a fluke."""
    _require_admin(auth_token)
    if not _can_rerun():
        raise HTTPException(501)
    case = next((c for c in _run_cases(_run_path(run)) if c.get("session_id") == body.session_id),
                None)
    if case is None or _case_key(case)[0] not in _SUITE_FILES:
        raise HTTPException(404)
    key = _case_key(case)
    if _running(run, key):
        raise HTTPException(409)
    suite, category, description = key
    live = EVAL_RUNS / f"{run}.live.jsonl"
    with live.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"case": _case_id(key), "step": "started",
                            "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False) + "\n")
    env = {**os.environ,
           "EVAL_ONLY_CASE": json.dumps({"suite": suite, "category": category,
                                         "description": description}, ensure_ascii=False),
           "EVAL_RUN_FILE": str(EVAL_RUNS / f"{run}.attempts.jsonl"),
           "EVAL_PROGRESS_FILE": str(live), "EVAL_PROGRESS_CASE": _case_id(key)}
    log = (EVAL_RUNS / f"{run}.reruns.log").open("a", encoding="utf-8")
    _RERUNS[(run, *key)] = subprocess.Popen(
        [sys.executable, "-m", "pytest", "-m", "integration", "-q", _SUITE_FILES[suite]],
        cwd=settings.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    return {"started": True}


@app.get("/admin/usage/detail")
def admin_usage_detail(key: str, days: float = 7, kind: str = None,
                             auth_token: str = Cookie(None)):
    """One person's spend broken down by pipeline step and model — the
    expandable row in /admin.html."""
    _require_admin(auth_token)
    return {"key": key, "days": days, "usage": storage.usage_by_kind(key, days, kind)}


def _validate_model(model_name: str) -> None:
    """model_name is client-supplied — only allowlisted models may run,
    so the public API can't burn the OpenRouter key on arbitrary models."""
    if model_name and model_name not in settings.ALLOWED_CHAT_MODELS:
        raise LocalizedError(400, "model_unsupported")


class ChatBody(BaseModel):
    query: str
    session_id: str | None = None
    model_name: str | None = None


# POST only, like /chat/stream: a GET carrying the auth cookie could be set
# off by any link (SameSite=Lax sends it on a top-level GET), sending a
# message as the signed-in student; an abusive one locked them out.
# A plain def like chat_title: the whole turn runs synchronously
@app.post("/chat", response_model=ChatResponse)
def chat(request: Request, body: ChatBody, auth_token: str = Cookie(None)):
    query, session_id, model_name = body.query, body.session_id, body.model_name
    if len(query) > MAX_QUERY_CHARS:
        raise LocalizedError(413, "query_too_long")
    if session_id and len(session_id) > MAX_CONVERSATION_ID_CHARS:
        raise LocalizedError(422, "invalid_conversation")
    session_id = session_id or uuid.uuid4().hex
    user = auth.sessions.get(auth_token)
    _enforce_rate_limit(request, user)
    _authorize_conversation(session_id, user)
    _validate_model(model_name)
    model = model_name or settings.OPENROUTER_MODEL
    continuing = storage.conversation_owner(session_id) is not None
    conversation = get_conversation(session_id)
    slot = _take_answer_slot(request, user)
    try:
        _claim_turn(conversation)
    except LocalizedError:
        _answer_slots.give_back(slot)
        _refund_rate_limit(request, user)
        raise
    try:
        response = conversation.respond(
            query, model, education_type=user["education_type"] if user else None)
    except Exception as error:  # upstream LLM stall/failure — not a server bug
        print(f"[error] chat failed: {error}", file=sys.stderr)  # detail stays server-side
        _record_turn_usage(_limit_key(request, user), list(conversation.turn_usage))
        _refund_rate_limit(request, user)
        raise LocalizedError(503, "service_unavailable")
    finally:
        _release_turn(conversation)
        _answer_slots.give_back(slot)
    _register_refusal(request, user, response)
    _record_turn_usage(_limit_key(request, user), list(conversation.turn_usage))
    if user and response not in REFUSALS.values():  # refusals aren't part of the transcript
        storage.record_exchange(session_id, user["email"], query, response,
                                sources=conversation.last_sources, continuing=continuing)
    return ChatResponse(query=query, response=response, model=model, session_id=session_id)


MAX_IMAGE_CHARS = 8_000_000  # ~6 MB of image as a base64 data URL
MAX_QUERY_CHARS = 4_000  # matches the composer's maxlength; a query
# beyond this is either abuse or a paste that belongs in an image
MAX_CONVERSATION_ID_CHARS = 64  # the browser sends 32 hex; every message
# row repeats the id, so a long one multiplied what a turn wrote to disk


class ChatStreamBody(BaseModel):
    query: str
    session_id: str | None = None
    model_name: str | None = None
    image: str | None = None  # data URL, current turn only
    lang: str | None = None  # UI language, for error messages


class _Prepared:
    """What Conversation.prepare_answer returned: the gate's verdict."""

    def __init__(self, verdict):
        self.verdict = verdict


def _next_step(steps):
    """A stage marker of prepare_answer, or _Prepared once it has returned."""
    try:
        return next(steps)
    except StopIteration as done:
        return _Prepared(done.value)


def _stream_chat(request, query, session_id, model_name, auth_token, image=None, lang="tr"):
    lang = lang if lang in ("tr", "en") else "tr"
    if len(query) > MAX_QUERY_CHARS:
        raise LocalizedError(413, "query_too_long")
    if session_id and len(session_id) > MAX_CONVERSATION_ID_CHARS:
        raise LocalizedError(422, "invalid_conversation")
    session_id = session_id or uuid.uuid4().hex
    user = auth.sessions.get(auth_token)
    _enforce_rate_limit(request, user)
    _authorize_conversation(session_id, user)
    _validate_model(model_name)
    # deleted while the answer streams, it must stay deleted
    continuing = storage.conversation_owner(session_id) is not None
    conversation = get_conversation(session_id)
    slot = _take_answer_slot(request, user)
    try:
        _claim_turn(conversation)
    except LocalizedError:
        _answer_slots.give_back(slot)
        _refund_rate_limit(request, user)
        raise
    model = model_name or settings.OPENROUTER_MODEL
    preparing = conversation.prepare_answer(
        query, model, education_type=user["education_type"] if user else None, image=image)

    async def recorded():
        tokens = []
        finished = False
        writing = None
        try:
            # rewrite, gate and search block and are short: a worker thread
            # runs them a step at a time, so each stage marker reaches the
            # browser (cursor animation) as it happens
            while not isinstance(step := await anyio.to_thread.run_sync(_next_step, preparing),
                                 _Prepared):
                yield step
            if step.verdict != "ok":
                tokens.append(REFUSALS[step.verdict])
                yield REFUSALS[step.verdict]
            else:
                # the answer streams on the event loop, no thread held while
                # it waits for the model
                writing = conversation.write_answer(model)
                async for token in writing:
                    # stage markers go to the browser but must stay out of
                    # the persisted/refusal-checked answer
                    if token not in STAGE_MARKERS:
                        tokens.append(token)
                    yield token
            finished = True
        except Exception as error:
            # an upstream failure (e.g. out of OpenRouter credits) must not
            # abort the HTTP stream — the browser would show a raw
            # NetworkError instead of a readable message
            print(f"[error] llm stream failed: {error}", file=sys.stderr)
            _refund_rate_limit(request, user)
            # partial answer already on screen: say it broke instead of
            # stopping silently mid-sentence
            yield BROKE_OFF[lang] if tokens else MESSAGES["service_unavailable"][lang]
            return
        finally:
            # also when the student presses Stop and the server closes this
            # generator: closing the conversation's streams now makes it
            # forget the unfinished turn, and the gate and rewrite calls the
            # turn made are still counted. Shielded: a stopped stream's
            # cancellation would cut the close short
            with anyio.CancelScope(shield=True):
                if writing is not None:
                    await writing.aclose()
            try:
                preparing.close()
            except ValueError:
                pass  # its step still runs on a thread; it ends there
            _record_turn_usage(_limit_key(request, user), list(conversation.turn_usage))
            _answer_slots.give_back(slot)
            if not finished:
                _release_turn(conversation)
        answer = "".join(tokens)
        _register_refusal(request, user, answer)
        # persist only after the full answer arrived; refusals aren't
        # part of the transcript. The write happens off-thread: the HTTP
        # stream stays open until this generator returns, so a slow SQLite
        # write would show as a hang after the last visible token.
        if user and answer not in REFUSALS.values():
            # image-only messages have no text; the image itself isn't stored.
            # The stored answer is the one after the citation check
            _SAVES.submit(_save, f"answer in conversation {session_id}", storage.record_exchange,
                          session_id, user["email"], query or "(görsel)",
                          conversation.last_answer or answer,
                          sources=conversation.last_sources, usage=conversation.last_usage,
                          continuing=continuing)
        # only now: the save above reads this turn's sources off the conversation
        _release_turn(conversation)

    return StreamingResponse(
        recorded(),
        media_type="text/plain; charset=utf-8",
        headers={"X-Session-Id": session_id},
    )


@app.post("/chat/stream")
def chat_stream_post(request: Request, body: ChatStreamBody,
                           auth_token: str = Cookie(None)):
    """The streamed turn; the JSON body can carry an image (data URL)
    that the model sees for this turn. POST only, see /chat."""
    if body.image is not None:
        if not body.image.startswith("data:image/"):
            raise LocalizedError(400, "invalid_image")
        if len(body.image) > MAX_IMAGE_CHARS:
            raise LocalizedError(413, "image_too_large")
    query = body.query.strip()
    if not query and body.image is None:
        raise LocalizedError(400, "empty_message")
    # an image-only message is fine: the conversation extracts the search
    # query from the image itself (see QueryRewriter.image_query)
    return _stream_chat(request, query, body.session_id, body.model_name,
                        auth_token, image=body.image, lang=body.lang or "tr")


MAX_AUDIO_BYTES = 10 * 1024 * 1024  # a minute of browser opus is ~0.5 MB


@app.post("/transcribe")
async def transcribe(request: Request, auth_token: str = Cookie(None)):
    """Voice input: the UI posts the recorded audio blob as the raw request
    body (no multipart, so no extra dependency) and gets back the text to
    put in the composer. Groq hosts the Whisper model. No language param:
    forcing one makes Whisper translate into it — the UI language says
    nothing about which language the student speaks, so auto-detect."""
    if not settings.GROQ_API_KEY:
        raise LocalizedError(503, "stt_not_configured")

    user = await asyncio.to_thread(auth.sessions.get, auth_token)  # SQLite: off the loop
    key = _limit_key(request, user)
    if key not in settings.ABUSE_EXEMPT and _abuse_limiter.is_blocked(key):
        raise LocalizedError(429, "abuse_blocked", headers={"X-Block-Reason": "abuse"})
    if not _stt_limiter.allow(key):
        raise LocalizedError(429, "stt_limit")

    audio = await request.body()
    if not audio:
        raise LocalizedError(400, "no_audio")
    if len(audio) > MAX_AUDIO_BYTES:
        raise LocalizedError(413, "audio_too_long")

    content_type = request.headers.get("content-type") or "audio/webm"
    extension = "mp4" if "mp4" in content_type else "ogg" if "ogg" in content_type else "webm"

    # off the event loop: the upload can wait up to a minute on Groq
    groq = await asyncio.to_thread(
        requests.post,
        "https://api.groq.com/openai/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
        files={"file": (f"audio.{extension}", audio, content_type)},
        data={"model": settings.GROQ_WHISPER_MODEL},
        timeout=60,
    )
    if groq.status_code != 200:
        raise LocalizedError(502, "stt_failed")
    return {"text": groq.json().get("text", "").strip()}


@app.get("/health", include_in_schema=False)
async def health():
    """For the container healthcheck: the server answers. Qdrant and the
    LLM are not checked here; an outage there is reported per request and
    shouldn't mark the container unhealthy."""
    return {"ok": True}


_LOCAL_ASSET = re.compile(r'(src|href)="([\w.-]+\.(?:js|css))"')


@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
def index_page():
    """The UI page with each local asset URL carrying a hash of the file:
    a normal reload rechecks only the page, so a stale app.js cached before
    no-cache existed kept overwriting the new model labels. A changed file
    gets a new URL, which no cache can answer."""
    web = settings.ROOT / "web"

    def versioned(match):
        attr, name = match.groups()
        path = web / name
        if not path.is_file():
            return match.group(0)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
        return f'{attr}="{name}?v={digest}"'

    page = _LOCAL_ASSET.sub(versioned, (web / "index.html").read_text(encoding="utf-8"))
    return HTMLResponse(page, headers={"Cache-Control": "no-cache"})


class RevalidatedStaticFiles(StaticFiles):
    """UI files the browser must revalidate on every load (a 304 when
    unchanged): without it a cached index.html / app.js outlived updates,
    e.g. still showing the old model names after the 5.5 upgrade."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


# the web UI — mounted last so the API routes above win the match first
app.mount("/", RevalidatedStaticFiles(directory=settings.ROOT / "web", html=True), name="web")
