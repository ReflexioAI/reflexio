"""Content-only profile tuning method: request building and decision validation.

Pure code with no storage, model client or environment access. The host
supplies the packet, dispatches the prepared request to any model and
validates the answer with the same prepared object.
"""
