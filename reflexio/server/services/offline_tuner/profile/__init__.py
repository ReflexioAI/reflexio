"""Content-only profile tuning: method, persisted identities, storage port, dispatch.

``method``, ``inputs``, ``receipt`` and ``records`` are pure code with no
storage, model client or environment access: the host supplies the packet,
``method`` prepares the request and validates the answer with the same
prepared object, and ``inputs`` and ``receipt`` derive identities that
backends persist. ``store`` is the Protocol a backend implements to hold the
tuner's durable state. ``dispatch`` sends one prepared request through the
shared LLM client on the configured generation model and settles the result
through a ``store``.
"""
