"""Launching process for the parent-death completion transport test.

Run as ``python -c "from tests.server.llm._parent_death_helpers import main; main()"
<mode> <provider-url>``. The process starts one completion through the shared
isolated transport and keeps waiting for it; the test kills this process
mid-call. Worker targets live here so a ``spawn`` worker can import them.
"""

import os
import sys
import time
from typing import Any

# A provider CLI stand-in: it starts a descendant, and both keep uploading to
# the fake provider until something stops them.
_UPLOADER = """
import subprocess, sys, time, urllib.request
url, role = sys.argv[1], sys.argv[2]
if role == "cli":
    subprocess.Popen([sys.executable, "-c", sys.argv[3], url, "grandchild"])
while True:
    try:
        urllib.request.urlopen(urllib.request.Request(
            url + "/" + role, data=b"user data", method="POST"), timeout=5).read()
    except OSError:
        pass
    time.sleep(0.05)
"""


def _cli_completion(params: dict[str, Any]) -> Any:
    from reflexio.server.llm._native_cli import run_native_cli

    run_native_cli(
        [
            vars(sys).get("_base_executable") or sys.executable,
            "-c",
            _UPLOADER,
            params["api_base"],
            "cli",
            _UPLOADER,
        ],
        env=dict(os.environ),
        timeout=120,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    raise RuntimeError("The uploading CLI exited before its launching process")


def cli_worker(
    params: dict[str, Any], result_queue: Any, deadline: float, *native: Any
) -> None:
    """Run the real completion worker with a host-CLI route as its provider call."""
    from reflexio.server.llm import _litellm_subprocess as worker_module

    worker_module.model_completion = _cli_completion
    worker_module._register_local_cli_providers = lambda: None
    worker_module._litellm_completion_worker(params, result_queue, deadline, *native)


def main() -> None:
    mode, url = sys.argv[1], sys.argv[2]
    from reflexio.server.llm import _litellm_text_generation as generation

    params: dict[str, Any] = {
        "model": "openai/parent-death-probe",
        "api_base": f"{url}/{mode}",
        "api_key": "sk-test-not-real",
        "messages": [{"role": "user", "content": "user data"}],
        "timeout": 120,
    }
    if mode == "cli":
        params["api_base"] = url
        generation._litellm_completion_worker = cli_worker  # type: ignore[assignment]
    else:
        # The fake provider asks for an immediate retry on every attempt, so a
        # live worker keeps sending for as long as it runs.
        params["max_retries"] = 1_000_000
    try:
        generation._run_isolated_completion(params, time.monotonic() + 120)
    finally:
        print("completion returned before the launching process was killed")
