"""Clean process entry point for a replaceable local listener's completion."""

import json
import multiprocessing
import os
import pickle
import socket
import threading
import time
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler
from typing import Any, cast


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


def capture_embedded_call(params: dict[str, Any], deadline: float) -> bytes:
    """Send the listener's catalog and routing state together with the request."""
    import litellm
    from litellm.litellm_core_utils.fallback_generalizations import (
        get_fallback_generalization_rules,
    )
    from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap

    from reflexio.server.llm._litellm_types import LLMHardTimeoutError

    while time.monotonic() < deadline:
        loaded = GetModelCostMap.loaded_model_cost_map()
        active = litellm.model_cost
        rules = get_fallback_generalization_rules()
        memberships = {
            name: models.copy()
            for name, models in vars(litellm).copy().items()
            if isinstance(models, set)
            and (name.endswith("_models") or name == "model_list_set")
        }
        providers = {
            name: models.copy()
            for name, models in litellm.models_by_provider.copy().items()
        }
        rows = active.copy()
        payload = bytes(
            ForkingPickler.dumps(
                (
                    params,
                    {key: dict(row) for key, row in loaded.items()},
                    rows,
                    rules,
                    memberships,
                    providers,
                )
            )
        )
        # LiteLLM can publish a refreshed catalog after startup. Do not freeze
        # fields taken from opposite sides of that publication in one child.
        if (
            loaded is GetModelCostMap.loaded_model_cost_map()
            and active is litellm.model_cost
            and rules is get_fallback_generalization_rules()
            and rows == active
            and providers == litellm.models_by_provider
            and all(
                getattr(litellm, name) == captured
                for name, captured in memberships.items()
            )
        ):
            return payload
        time.sleep(0)
    raise LLMHardTimeoutError(
        "LLM request deadline expired while capturing its catalog"
    )


def _receive_exact(transport: socket.socket, size: int, deadline: float) -> bytearray:
    result = bytearray(size)
    remaining_data = memoryview(result)
    while remaining_data:
        remaining_time = deadline - time.monotonic()
        if remaining_time <= 0:
            raise TimeoutError("Embedded completion input expired")
        transport.settimeout(remaining_time)
        received = transport.recv_into(remaining_data)
        if not received:
            raise EOFError("Embedded completion listener closed its input")
        remaining_data = remaining_data[received:]
    return result


def run_embedded_completion(
    directory: str,
    result_queue: Any,
    deadline: float,
    response_socket: socket.socket,
    supervised: bool,
) -> None:
    watch_embedded_listener()
    try:
        size = int.from_bytes(_receive_exact(response_socket, 8, deadline), "big")
        payload = _receive_exact(response_socket, size, deadline)
    except TimeoutError:
        result_queue.put(("input_timeout", None))
        return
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
    params, loaded, active, rules, memberships, providers = pickle.loads(payload)  # noqa: S301 — private worker channel
    compat_catalog = cast(Any, catalog)
    native_catalog = getattr(compat_catalog, "NativeModelCostMap", None)
    if native_catalog is None:
        compat_catalog.GetModelCostMap._snapshot_loaded_catalog(loaded)
    else:
        document = {**loaded, "fallback_generalizations": {"rules": rules}}
        # The listener already admitted this document (or selected the bundled
        # fallback). Restore it without reapplying fetch validation to the
        # expanded rows. The installed catalog keeps its own admission policy.
        transfer = native_catalog.bundled(min_model_count=0, max_shrink_ratio=0.0)
        result = transfer.install(json.dumps(document).encode())
        if isinstance(result, compat_catalog.NativeRejected):
            raise RuntimeError(
                "Embedded completion could not restore its listener catalog"
            )
        compat_catalog.model_cost_inputs.restore(transfer.snapshot())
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
        params,
        result_queue,
        deadline,
        NativeCLIContext(directory, response_socket, supervised),
    )
