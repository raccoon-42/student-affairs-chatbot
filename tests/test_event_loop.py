"""Blocking work stays off the event loop: one loop serves every request
and every answer stream, so a blocking call there stalls them all."""
import inspect

import anyio
from fastapi.routing import APIRoute

from app.api import api


def test_only_endpoints_that_await_their_slow_work_are_async():
    # 26 async endpoints called SQLite directly. A plain def runs on a
    # worker thread; an async one must hand its blocking calls to a thread
    # (transcribe: asyncio.to_thread) or have none (health)
    on_the_loop = {route.endpoint.__name__ for route in api.app.routes
                   if isinstance(route, APIRoute) and inspect.iscoroutinefunction(route.endpoint)}
    assert on_the_loop == {"health", "transcribe"}


def test_answer_streams_get_more_worker_threads_than_the_default():
    # each streaming answer holds a worker thread while it waits for a
    # token: anyio's default 40 ran short with 50 students asking at once
    async def started():
        async with api._lifespan(api.app):
            return anyio.to_thread.current_default_thread_limiter().total_tokens

    assert anyio.run(started) == api.WORKER_THREADS > 40
