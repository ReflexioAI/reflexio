"""Malformed keys are optional filtering; unexpected codec failures are not."""

from unittest.mock import Mock, patch

import pytest
from cryptography.fernet import Fernet

from reflexio.server import credential_encryption

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("require_keys", [False, True])
def test_unexpected_constructor_failure_cannot_select_plaintext(require_keys):
    key = Fernet.generate_key().decode()
    with (
        patch.object(
            credential_encryption,
            "Fernet",
            side_effect=RuntimeError("constructor unavailable"),
        ),
        pytest.raises(RuntimeError, match="constructor unavailable"),
    ):
        manager = credential_encryption.EncryptManager(key, require_keys=require_keys)
        manager.encrypt("synthetic-credential")


def test_malformed_rotation_entry_keeps_the_valid_key():
    key = Fernet.generate_key()
    manager = credential_encryption.EncryptManager(
        f"invalid-key,{key.decode()}", require_keys=True
    )
    ciphertext = manager.encrypt("synthetic-credential")
    assert ciphertext is not None
    assert Fernet(key).decrypt(ciphertext.encode()) == b"synthetic-credential"
    assert manager.decrypt(ciphertext) == "synthetic-credential"


def _keys(*keys: bytes) -> str:
    return ",".join(key.decode() for key in keys)


def test_blank_rotation_entries_are_skipped():
    key = Fernet.generate_key()
    manager = credential_encryption.EncryptManager(f" , {key.decode()} ,,")

    ciphertext = manager.encrypt("synthetic-credential")

    assert ciphertext is not None
    assert Fernet(key).decrypt(ciphertext.encode()) == b"synthetic-credential"


def test_rotation_re_encrypts_under_the_primary_key():
    old, new = Fernet.generate_key(), Fernet.generate_key()
    stored = Fernet(old).encrypt(b"synthetic-credential").decode()
    manager = credential_encryption.EncryptManager(_keys(new, old))

    rotated = manager.rotate(stored)

    assert rotated is not None
    assert rotated != stored
    # Readable with the new key alone, so the old key can be retired.
    assert Fernet(new).decrypt(rotated.encode()) == b"synthetic-credential"


def test_rotation_without_keys_returns_the_stored_value():
    manager = credential_encryption.EncryptManager("")

    assert manager.rotate("stored") == "stored"


def test_rotation_drops_a_token_no_configured_key_can_read():
    foreign = Fernet(Fernet.generate_key()).encrypt(b"x").decode()
    manager = credential_encryption.EncryptManager(Fernet.generate_key().decode())

    assert manager.rotate(foreign) is None


@pytest.mark.parametrize("method", ["rotate", "encrypt", "decrypt"])
def test_unexpected_codec_failure_returns_none_and_logs(method, caplog):
    manager = credential_encryption.EncryptManager(Fernet.generate_key().decode())
    failing = Mock()
    getattr(failing, method).side_effect = RuntimeError("codec failure")
    with patch.object(manager, "multi_fernet", failing):
        assert getattr(manager, method)("value") is None
    assert "Failed to" in caplog.text


def test_unkeyed_encrypt_stores_plaintext_only_when_keys_are_optional():
    assert credential_encryption.EncryptManager("").encrypt("plain") == "plain"
    with pytest.raises(RuntimeError, match="refusing to store plaintext"):
        credential_encryption.EncryptManager("", require_keys=True).encrypt("plain")


def test_decrypt_allow_plaintext_separates_its_three_cases():
    key = Fernet.generate_key()
    keyed = credential_encryption.EncryptManager(key.decode())
    token = Fernet(key).encrypt(b'{"db": 1}').decode()
    foreign = Fernet(Fernet.generate_key()).encrypt(b'{"db": 2}').decode()

    assert keyed.decrypt_allow_plaintext(token) == ('{"db": 1}', True)
    assert keyed.decrypt_allow_plaintext('{"db": 3}') == ('{"db": 3}', False)
    # Unreadable ciphertext is dropped, never handed on as if it were plaintext.
    assert keyed.decrypt_allow_plaintext(foreign) == ("", False)


def test_unkeyed_decrypt_allow_plaintext_never_returns_ciphertext():
    unkeyed = credential_encryption.EncryptManager("")
    token = Fernet(Fernet.generate_key()).encrypt(b"x").decode()

    assert unkeyed.decrypt_allow_plaintext(token) == ("", False)
    assert unkeyed.decrypt_allow_plaintext('{"db": 1}') == ('{"db": 1}', False)


def test_decrypt_rejects_expired_and_foreign_tokens():
    key = Fernet.generate_key()
    manager = credential_encryption.EncryptManager(key.decode())
    expired = Fernet(key).encrypt_at_time(b"x", current_time=1).decode()
    foreign = Fernet(Fernet.generate_key()).encrypt(b"x").decode()

    assert manager.decrypt(expired, ttl=60) is None
    assert manager.decrypt(foreign) is None
    assert credential_encryption.EncryptManager("").decrypt("plain") == "plain"


def test_looks_like_fernet_token_ignores_surrounding_whitespace():
    token = Fernet(Fernet.generate_key()).encrypt(b"x").decode()

    assert credential_encryption.looks_like_fernet_token(f"  {token}\n")
    assert not credential_encryption.looks_like_fernet_token('{"gAAAAA": 1}')
