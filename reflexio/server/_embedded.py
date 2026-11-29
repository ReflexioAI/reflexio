"""Internal process entry point for the embedded Reflexio application."""

import argparse
import asyncio
import contextlib
import errno
import multiprocessing
import os
import socket
import time
from collections.abc import Callable

import uvicorn

from reflexio.removed_env import reject_removed_env
from reflexio.server import initialize_server_runtime
from reflexio.server.__main__ import _prepare_local_backend
from reflexio.server.uvicorn_logging import UVICORN_LOG_CONFIG
from reflexio.startup_signals import (
    EMBEDDED_BACKEND_DRAINING,
    EMBEDDED_BACKEND_PROGRESS,
    report_sqlite_startup,
)


def _prepare_fork_listener(
    config: uvicorn.Config, stack: contextlib.ExitStack
) -> tuple[list[socket.socket], socket.socket]:
    # Own the actual socket objects so a forked child can close its copies.
    # Binding here reserves the port. Uvicorn starts listening after lifespan.
    addresses = socket.getaddrinfo(
        config.host, config.port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
    )
    listeners = []
    for family, kind, protocol, _, address in dict.fromkeys(addresses):
        listener = stack.enter_context(socket.socket(family, kind, protocol))
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        try:
            listener.bind(address)
        except OSError as exc:
            if exc.errno != errno.EADDRNOTAVAIL:
                raise
            listener.close()
        else:
            listeners.append(listener)
    if not listeners:
        raise OSError(errno.EADDRNOTAVAIL, "No address available for embedded listener")

    receiver, writer = socket.socketpair()
    stack.enter_context(receiver)
    stack.enter_context(writer)

    def release_listener_handles() -> None:
        writer.close()
        for listener in listeners:
            listener.close()

    os.register_at_fork(after_in_child=release_listener_handles)
    return listeners, receiver


class _EmbeddedServer(uvicorn.Server):
    _last_progress_report = float("-inf")
    report_progress: Callable[[bytes], None] | None = None

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        with report_sqlite_startup():
            await super().startup(sockets=sockets)
        if self.started and sockets:
            self._log_started_message(sockets)

    async def on_tick(self, counter: int) -> bool:
        should_exit = await super().on_tick(counter)
        now = time.monotonic()
        if (
            self.report_progress is not None
            and not should_exit
            and now - self._last_progress_report >= 1.0
        ):
            self._last_progress_report = now
            self.report_progress(EMBEDDED_BACKEND_PROGRESS)
        return should_exit

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        reporter = self.report_progress
        if reporter is None:
            await super().shutdown(sockets=sockets)
            return

        async def monitor_drain() -> None:
            while True:
                await asyncio.sleep(1.0)
                reporter(EMBEDDED_BACKEND_PROGRESS)

        reporter(EMBEDDED_BACKEND_DRAINING)
        progress = asyncio.create_task(monitor_drain())
        try:
            await super().shutdown(sockets=sockets)
        finally:
            progress.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await progress


def main() -> None:
    """Serve one local application under the caller's process supervisor."""
    parser = argparse.ArgumentParser(prog="reflexio.server._embedded")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--supervisor-heartbeat",
        nargs=2,
        metavar=("PORT", "TOKEN"),
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    initialize_server_runtime()
    reject_removed_env(os.environ, canonical="services start")
    _prepare_local_backend(args.host, args.port, require_sqlite=True)
    config = uvicorn.Config(
        "reflexio.server.api:app",
        host=args.host,
        port=args.port,
        workers=1,
        log_config=UVICORN_LOG_CONFIG,
        proxy_headers=False,
    )
    server = _EmbeddedServer(config)
    with contextlib.ExitStack() as stack:
        listeners = None
        if args.supervisor_heartbeat is not None:
            from reflexio.server.llm._litellm_text_generation import (
                configure_embedded_completion_workers,
            )

            lifetime = None
            if multiprocessing.get_start_method() == "fork":
                listeners, lifetime = _prepare_fork_listener(config, stack)
            configure_embedded_completion_workers(lifetime)
            port, token = args.supervisor_heartbeat
            endpoint = ("127.0.0.1", int(port))
            generation = bytes.fromhex(token)
            transport = stack.enter_context(
                socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            )
            transport.setblocking(False)

            def report_progress(event: bytes) -> None:
                with contextlib.suppress(OSError):
                    transport.sendto(generation + event, endpoint)

            server.report_progress = report_progress
        if listeners is None:
            server.run()
        else:
            server.run(sockets=listeners)
    if not server.started:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
