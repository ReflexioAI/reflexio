"""Content-only profile tuning: method, persisted identities and storage port.

Pure code with no storage, model client or environment access. The host
supplies the packet, dispatches the prepared request to any model and
validates the answer with the same prepared object. ``inputs`` and ``receipt``
derive identities that backends persist; ``store`` is the Protocol a backend
implements to hold the tuner's durable state.
"""
