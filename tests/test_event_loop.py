"""Blocking work stays off the event loop: one loop serves every request
and every answer stream, so a blocking call there stalls them all."""
import inspect

from fastapi.routing import APIRoute

from app.api import api


def test_only_endpoints_that_await_their_slow_work_are_async():
    # 26 async endpoints called SQLite directly. A plain def runs on a
    # worker thread; an async one must hand its blocking calls to a thread
    # (transcribe: asyncio.to_thread) or have none (health)
    on_the_loop = {route.endpoint.__name__ for route in api.app.routes
                   if isinstance(route, APIRoute) and inspect.iscoroutinefunction(route.endpoint)}
    assert on_the_loop == {"health", "transcribe"}
