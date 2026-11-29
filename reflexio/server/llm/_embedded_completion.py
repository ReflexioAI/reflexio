"""Clean process entry point for a replaceable local listener's completion."""

import multiprocessing
import os
import pickle
import socket
import threading
from multiprocessing.connection import wait
from typing import Any


def watch_embedded_listener() -> None:
    """Keep watching through result queue shutdown, including a blocked feeder."""
    parent = multiprocessing.parent_process()
    if parent is None:
        raise RuntimeError("An embedded completion requires an owning listener")
    sentinel = parent.sentinel

    def stop_after_listener_exit() -> None:
        wait([sentinel])
        os._exit(1)

    if wait([sentinel], timeout=0):
        os._exit(1)
    threading.Thread(
        target=stop_after_listener_exit,
        name="reflexio-completion-listener",
        daemon=True,
    ).start()


def run_embedded_completion(
    payload: bytes,
    result_queue: Any,
    deadline: float,
    directory: str,
    response_socket: socket.socket,
) -> None:
    watch_embedded_listener()
    # The listener owns the live catalog. Import the bundled map in this
    # worker so a metadata download cannot consume the provider deadline.
    catalog_setting = "LITELLM_LOCAL_MODEL_COST_MAP"
    prior_setting = os.environ.get(catalog_setting)
    os.environ[catalog_setting] = "true"
    try:
        import reflexio.provider_bootstrap  # noqa: F401

        # isort: split
        from litellm.litellm_core_utils.fallback_generalizations import (
            set_fallback_generalizations,
        )
        from litellm.litellm_core_utils.get_model_cost_map import (
            GetModelCostMap,
            adopt_model_cost_map,
        )

        from reflexio.server.llm._litellm_subprocess import _litellm_completion_worker
        from reflexio.server.llm._model_compat import (
            enable_configured_braintrust,
            ensure_model_capabilities,
        )
        from reflexio.server.llm._native_cli import NativeCLIContext
    finally:
        if prior_setting is None:
            os.environ.pop(catalog_setting, None)
        else:
            os.environ[catalog_setting] = prior_setting

    params, loaded, active, rules = pickle.loads(payload)  # noqa: S301 — owned spawn transport
    GetModelCostMap._snapshot_loaded_catalog(loaded)
    set_fallback_generalizations(rules)
    adopt_model_cost_map(active)
    ensure_model_capabilities(params["model"])
    if not params.get("reflexio_private_provider_io"):
        enable_configured_braintrust()
    _litellm_completion_worker(
        params, result_queue, deadline, NativeCLIContext(directory, response_socket)
    )
