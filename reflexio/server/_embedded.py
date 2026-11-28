"""Internal process entry point for the embedded Reflexio application."""

import argparse
import os
import socket

import uvicorn

from reflexio.removed_env import reject_removed_env
from reflexio.server import initialize_server_runtime
from reflexio.server.__main__ import _prepare_local_backend
from reflexio.server.uvicorn_logging import UVICORN_LOG_CONFIG
from reflexio.startup_signals import (
    SQLITE_MIGRATION_FINISHED,
    SQLITE_MIGRATION_STARTED,
    sqlite_migration_observer,
)


class _EmbeddedServer(uvicorn.Server):
    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        def report_migration(starting: bool) -> None:
            if not self.started:
                message = (
                    SQLITE_MIGRATION_STARTED if starting else SQLITE_MIGRATION_FINISHED
                )
                print(message, flush=True)

        token = sqlite_migration_observer.set(report_migration)
        try:
            await super().startup(sockets=sockets)
        finally:
            sqlite_migration_observer.reset(token)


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
        log_config=UVICORN_LOG_CONFIG,
        proxy_headers=False,
    )
    server = _EmbeddedServer(config)
    server.run()
    if not server.started:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
