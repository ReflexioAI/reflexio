"""Backend server entrypoint.

Run the FastAPI backend with Reflexio's uvicorn log config applied upfront::

    # Dev mode (autoreload, single process):
    python -m reflexio.server --port 8061 --reload

    # Daemon mode (multi-worker with recycling):
    python -m reflexio.server --port 8061 --workers 2 --max-requests 10000

Flags mirror the subset of ``uvicorn`` CLI options that
:func:`reflexio.cli.run_services.build_backend_service` uses.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import uvicorn

from reflexio.removed_env import reject_removed_env
from reflexio.server import initialize_server_runtime
from reflexio.server.uvicorn_logging import UVICORN_LOG_CONFIG

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        argparse.ArgumentParser: Configured parser for ``reflexio.server``.
    """
    parser = argparse.ArgumentParser(prog="reflexio.server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument(
        "--reload-include",
        action="append",
        default=[],
        help="Glob pattern to watch for reload (repeatable).",
    )
    parser.add_argument(
        "--app",
        default="reflexio.server.api:app",
        help="ASGI app module path.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of uvicorn worker processes. Default 1. "
            "Must be 1 when --reload is set (incompatible with autoreload)."
        ),
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        default=10000,
        help=(
            "Worker exits after this many requests (daemon mode only). "
            "Set to 0 to disable recycling. Default 10000."
        ),
    )
    parser.add_argument(
        "--max-requests-jitter",
        type=int,
        default=1000,
        help="Random 0..jitter added to --max-requests per worker. Default 1000.",
    )
    parser.add_argument(
        "--graceful-shutdown-sec",
        type=int,
        default=30,
        help="Seconds to drain in-flight requests on shutdown. Default 30.",
    )
    return parser


def _prepare_local_backend(
    host: str, port: int, *, require_sqlite: bool = False
) -> None:
    from reflexio.cli.config_upgrade import prepare_local_config
    from reflexio.cli.env_loader import local_worker_env
    from reflexio.cli.utils import ensure_requested_ports_available

    ensure_requested_ports_available({"backend": port}, host=host)
    prepare_local_config(require_sqlite=require_sqlite)
    os.environ.update(local_worker_env())


def main(argv: list[str] | None = None) -> None:
    """Parse args and hand off to ``uvicorn.run``.

    Args:
        argv (list[str] | None): Optional argument list (defaults to ``sys.argv[1:]``).

    Raises:
        SystemExit: When ``--reload`` is combined with ``--workers > 1``, or when
            ``--workers < 1`` is specified.
    """
    initialize_server_runtime()
    parser = _build_parser()
    args = parser.parse_args(argv)
    reject_removed_env(os.environ, canonical="server --workers N")

    if args.workers < 1:
        print("error: --workers must be >= 1", file=sys.stderr)
        raise SystemExit(2)
    if args.reload and args.workers > 1:
        print(
            "error: --workers N (N>1) is incompatible with --reload; "
            "pass --no-reload or remove --workers",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if args.app == "reflexio.server.api:app":
        _prepare_local_backend(args.host, args.port)

    if args.workers > 1:
        logger.warning(
            "event=multi_worker_daemons workers=%d — background daemons, when "
            "enabled, run in every worker process (duplicate ticking; core ticks "
            "are concurrent-safe by design)",
            args.workers,
        )

    if args.reload:
        uvicorn.run(
            args.app,
            host=args.host,
            port=args.port,
            reload=True,
            reload_includes=args.reload_include or None,
            log_config=UVICORN_LOG_CONFIG,
            proxy_headers=args.app != "reflexio.server.api:app",
            reset_contextvars=True,
        )
        return

    # uvicorn treats limit_max_requests=0 as "recycle after 0 requests" (i.e. the
    # worker exits on its first served request). Translate the operator-facing
    # "0 disables recycling" semantics into uvicorn's None to actually disable.
    limit_max_requests = args.max_requests if args.max_requests > 0 else None
    uvicorn.run(
        args.app,
        host=args.host,
        port=args.port,
        reload=False,
        workers=args.workers,
        limit_max_requests=limit_max_requests,
        limit_max_requests_jitter=args.max_requests_jitter,
        timeout_graceful_shutdown=args.graceful_shutdown_sec,
        log_config=UVICORN_LOG_CONFIG,
        proxy_headers=args.app != "reflexio.server.api:app",
        reset_contextvars=True,
    )


if __name__ == "__main__":
    main()
