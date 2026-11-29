"""Clean process entry point for a replaceable local listener's completion."""

import json
import multiprocessing
import os
import pickle
import socket
import threading
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler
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


def capture_embedded_call(params: dict[str, Any]) -> bytes:
    """Send the listener's catalog and routing state together with the request."""
    import litellm
    from litellm.litellm_core_utils.fallback_generalizations import (
        get_fallback_generalization_rules,
    )
    from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap

    loaded = {
        key: dict(entry)
        for key, entry in GetModelCostMap.loaded_model_cost_map().items()
    }
    memberships = {
        name: models.copy()
        for name, models in vars(litellm).items()
        if name.endswith("_models") and isinstance(models, set)
    }
    return bytes(
        ForkingPickler.dumps(
            (
                params,
                loaded,
                litellm.model_cost.copy(),
                get_fallback_generalization_rules(),
                memberships,
                litellm.models_by_provider,
            )
        )
    )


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
        import litellm
        from litellm.litellm_core_utils import get_model_cost_map as catalog
        from litellm.litellm_core_utils.fallback_generalizations import (
            set_fallback_generalizations,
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

    # The Python and native LiteLLM catalogs use different installation APIs.
    params, loaded, active, rules, memberships, providers = pickle.loads(payload)  # noqa: S301 — owned spawn transport
    install_document = getattr(catalog, "install_model_cost_map", None)
    if install_document is None:
        catalog.GetModelCostMap._snapshot_loaded_catalog(loaded)
    else:
        document = {**loaded, "fallback_generalizations": {"rules": rules}}
        result = install_document(json.dumps(document).encode())
        if not isinstance(result, catalog.ModelCostMapReloaded):
            raise RuntimeError(
                "Embedded completion could not install its listener catalog"
            )
    set_fallback_generalizations(rules)
    catalog.adopt_model_cost_map(active)
    # Adoption adds model memberships. Replace them with the listener's sets
    # so a bundled provider cannot win for a removed or reclassified model.
    for name, models in memberships.items():
        membership = getattr(litellm, name)
        membership.clear()
        membership.update(models)
    litellm.models_by_provider.clear()
    litellm.models_by_provider.update(providers)
    ensure_model_capabilities(params["model"])
    if not params.get("reflexio_private_provider_io"):
        enable_configured_braintrust()
    _litellm_completion_worker(
        params, result_queue, deadline, NativeCLIContext(directory, response_socket)
    )
