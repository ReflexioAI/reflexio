"""Internal process entry point for the embedded Reflexio application."""

import argparse
import os
import socket
import time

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


class _EmbeddedServer(uvicorn.Server):
    _last_progress_report = float("-inf")

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        with report_sqlite_startup():
            await super().startup(sockets=sockets)

    async def on_tick(self, counter: int) -> bool:
        should_exit = await super().on_tick(counter)
        now = time.monotonic()
        if not should_exit and now - self._last_progress_report >= 1.0:
            self._last_progress_report = now
            print(EMBEDDED_BACKEND_PROGRESS, flush=True)
        return should_exit

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        print(EMBEDDED_BACKEND_DRAINING, flush=True)
        await super().shutdown(sockets=sockets)


def main() -> None:
    """Serve one local application under the caller's process supervisor."""
    parser = argparse.ArgumentParser(prog="reflexio.server._embedded")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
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
    server.run()
    if not server.started:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
