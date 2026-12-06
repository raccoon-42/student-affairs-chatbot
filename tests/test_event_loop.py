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


def test_the_worker_pool_is_sized_at_startup():
    # each streaming answer holds a worker thread while it waits for a
    # token, and every thread counts toward the container's pids_limit: the
    # pool's size is a decision (WORKER_THREADS), not anyio's default
    async def started():
        async with api._lifespan(api.app):
            return anyio.to_thread.current_default_thread_limiter().total_tokens

    assert anyio.run(started) == api.WORKER_THREADS
