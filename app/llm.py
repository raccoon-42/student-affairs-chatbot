"""The LLM seam: one interface, one real adapter.

Anything that needs a language model (conversation, judge) depends on the
interface `chat(model, messages) -> str` — plus `chat_stream(model, messages)`
yielding text deltas, whose generator return value is a token-usage dict
(or None) — and never on a concrete provider. Tests pass in a fake with
the same methods. An adapter may also have `chat_stream_async`, the same
stream for the event loop (see stream_async).
"""
import sys

from config import settings


async def stream_async(llm, model, messages):
    """An answer as an async stream: text deltas, then the usage dict last
    (an async generator can't return a value). The adapter's own
    chat_stream_async when it has one: it holds no thread while it waits
    for the model. Otherwise its chat_stream, read a step at a time on a
    worker thread (fakes in tests)."""
    if hasattr(llm, "chat_stream_async"):
        async for item in llm.chat_stream_async(model, messages):
            yield item
        return

    import anyio
    stream = llm.chat_stream(model, messages)
    ended = object()

    def step():
        try:
            return next(stream)
        except StopIteration as end:
            return ended, end.value

    try:
        while True:
            item = await anyio.to_thread.run_sync(step)
            if isinstance(item, tuple) and item[0] is ended:
                if item[1]:
                    yield item[1]
                return
            yield item
    finally:
        stream.close()


def chat_with_usage(llm, model, messages, max_tokens=None):
    """(text, usage) from any adapter: uses the adapter's usage-aware call
    when it has one, plain chat otherwise (fakes in tests). `max_tokens`
    lowers the reply cap for short calls (titles)."""
    if hasattr(llm, "chat_with_usage"):
        if max_tokens:
            return llm.chat_with_usage(model, messages, max_tokens=max_tokens)
        return llm.chat_with_usage(model, messages)
    return llm.chat(model, messages), None


def _extra_body(model, effort=None):
    # OpenRouter extensions: the charged cost (USD) in usage, thinking off
    # for the models listed in REASONING_OFF_MODELS, else the adapter's effort
    body = {"usage": {"include": True}}
    if model in settings.REASONING_OFF_MODELS:
        body["reasoning"] = {"effort": "none"}
    elif effort:
        body["reasoning"] = {"effort": effort}
    return body


def _cacheable(model, messages):
    """The messages with the system prompt marked for Anthropic's prompt
    cache: ~1.9k tokens, identical on every answer call and for every user,
    so a call within 5 minutes of another reads it at 0.1x the input price
    (writing it costs 1.25x). Other models, and calls with no system
    prompt (rewrite), go as they are. The gate's system prompt is cached
    too: its cost per message fell about 4x in the gate eval, where calls
    came back to back."""
    if (not model.startswith("anthropic/") or not messages
            or messages[0].get("role") != "system" or not isinstance(messages[0]["content"], str)):
        return messages
    marked = {"role": "system", "content": [{"type": "text", "text": messages[0]["content"],
                                             "cache_control": {"type": "ephemeral"}}]}
    return [marked, *messages[1:]]


def _usage(usage):
    """Tokens, the charged USD (cache discounts included) and what the
    prompt cache read and wrote."""
    details = getattr(usage, "prompt_tokens_details", None)
    return {"prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "cost": getattr(usage, "cost", None),
            "cached_tokens": getattr(details, "cached_tokens", None) or 0,
            "cache_write_tokens": getattr(details, "cache_write_tokens", None) or 0}


class OpenRouterLLM:
    """Adapter for OpenRouter (OpenAI-compatible API)."""

    def __init__(self, api_key=None, base_url=None, reasoning_effort=None):
        self._api_key = api_key or settings.OPENROUTER_API_KEY
        self._base_url = base_url or settings.OPENROUTER_BASE_URL
        self._effort = reasoning_effort  # thinking effort for models that think
        self._client = None  # created on first use, not at import
        self._async_client = None  # likewise, on the event loop that uses it

    def _ensure_client(self):
        if self._client is None:
            from openai import OpenAI
            # the SDK default is 600s x 3 attempts — a stalled connection
            # froze a judge run for many minutes before this cap
            self._client = OpenAI(base_url=self._base_url, api_key=self._api_key,
                                  timeout=settings.LLM_TIMEOUT_SECONDS)

    def chat(self, model, messages):
        return self.chat_with_usage(model, messages)[0]

    def chat_with_usage(self, model, messages, max_tokens=None):
        """(text, usage) — usage carries prompt/completion tokens and the
        charged USD, so every call kind (gate, rewrite, title, …) can be
        accounted, not just the streamed main answer."""
        self._ensure_client()
        completion = self._client.chat.completions.create(
            model=model, messages=_cacheable(model, messages),
            max_tokens=max_tokens or settings.LLM_MAX_TOKENS,
            extra_body=_extra_body(model, self._effort))
        if not completion.choices:
            raise RuntimeError(f"OpenRouter returned no choices: {completion}")
        usage = _usage(completion.usage) if completion.usage else None
        return completion.choices[0].message.content, usage

    def _stream_args(self, model, messages):
        # without an explicit max_tokens OpenRouter picks its own cap, which
        # has cut answers mid-sentence on large (image) requests
        return dict(model=model, messages=_cacheable(model, messages), stream=True,
                    max_tokens=settings.LLM_MAX_TOKENS,
                    stream_options={"include_usage": True},
                    extra_body=_extra_body(model, self._effort))

    def chat_stream(self, model, messages):
        self._ensure_client()
        stream = self._client.chat.completions.create(**self._stream_args(model, messages))
        finish_reason = usage = None
        for chunk in stream:
            text, finish_reason, usage = _read_chunk(chunk, finish_reason, usage)
            if text:
                yield text
        _note_early_end(finish_reason)
        return usage  # the generator's StopIteration value; None if absent

    async def chat_stream_async(self, model, messages):
        """chat_stream for the event loop: while it waits for the next
        tokens it holds no thread. The usage comes last, as a dict."""
        if self._async_client is None:
            from openai import AsyncOpenAI
            self._async_client = AsyncOpenAI(base_url=self._base_url, api_key=self._api_key,
                                             timeout=settings.LLM_TIMEOUT_SECONDS)
        stream = await self._async_client.chat.completions.create(
            **self._stream_args(model, messages))
        finish_reason = usage = None
        async with stream:  # the connection is closed when the student stops the answer too
            async for chunk in stream:
                text, finish_reason, usage = _read_chunk(chunk, finish_reason, usage)
                if text:
                    yield text
        _note_early_end(finish_reason)
        if usage:
            yield usage


def _read_chunk(chunk, finish_reason, usage):
    """(text delta, finish reason, usage) after one streamed chunk; with
    include_usage the last chunk has no choices, only usage."""
    if getattr(chunk, "usage", None):
        usage = _usage(chunk.usage)
    text = None
    if chunk.choices:
        finish_reason = chunk.choices[0].finish_reason or finish_reason
        text = chunk.choices[0].delta.content
    return text, finish_reason, usage


def _note_early_end(finish_reason):
    if finish_reason and finish_reason != "stop":
        print(f"[llm] stream ended early, finish_reason={finish_reason}", file=sys.stderr)
