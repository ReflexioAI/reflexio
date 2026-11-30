"""The shared offline-tuner switch lives in a sidecar beside the org config."""

from __future__ import annotations

from pathlib import Path

from reflexio.server.services.configurator.configurator import DefaultConfigurator
from reflexio.server.services.offline_tuner.config import OfflineTunerConfig


def _configurator(tmp_path: Path, org_id: str = "switch-org") -> DefaultConfigurator:
    return DefaultConfigurator(org_id, base_dir=str(tmp_path))


def test_the_switch_defaults_to_off(tmp_path: Path) -> None:
    configurator = _configurator(tmp_path)

    assert configurator.get_offline_tuner_config() == OfflineTunerConfig()
    assert configurator.get_offline_tuner_config(read_saved=True).enabled is False


def test_the_switch_is_a_sidecar_next_to_the_org_config(tmp_path: Path) -> None:
    configurator = _configurator(tmp_path)

    configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=True))

    configs = tmp_path / "configs"
    assert (configs / "config_switch-org.json").is_file()
    assert (configs / "offline_tuner_switch-org.json").is_file()
    assert _configurator(tmp_path).get_offline_tuner_config().enabled is True


def test_rewriting_the_org_config_keeps_the_switch_on(tmp_path: Path) -> None:
    configurator = _configurator(tmp_path)
    configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=True))

    # A reset rewrites the whole org config document; the switch is not in it.
    configurator.set_config(configurator.config_storage.get_default_config())

    assert _configurator(tmp_path).get_offline_tuner_config().enabled is True


def test_read_saved_sees_a_change_made_by_another_configurator(
    tmp_path: Path,
) -> None:
    running = _configurator(tmp_path)
    running.set_offline_tuner_config(OfflineTunerConfig(enabled=True))

    _configurator(tmp_path).set_offline_tuner_config(OfflineTunerConfig(enabled=False))

    assert running.get_offline_tuner_config().enabled is True, "cached value"
    assert running.get_offline_tuner_config(read_saved=True).enabled is False


def test_an_invalid_sidecar_reads_as_off(tmp_path: Path) -> None:
    configurator = _configurator(tmp_path)
    configurator.set_offline_tuner_config(OfflineTunerConfig(enabled=True))
    sidecar = tmp_path / "configs" / "offline_tuner_switch-org.json"

    for garbage in (
        "{not json",
        '{"enabled": "maybe"}',
        '{"enabled": true, "x": 1}',
        # Only a JSON boolean may enable paid calls; lax coercions must not.
        '{"enabled": "true"}',
        '{"enabled": 1}',
    ):
        sidecar.write_text(garbage)
        assert configurator.get_offline_tuner_config(read_saved=True).enabled is False

    sidecar.write_bytes(b'\xff\xfe{"enabled": true}')
    assert configurator.get_offline_tuner_config(read_saved=True).enabled is False

    assert not list(sidecar.parent.glob("*.tmp")), "no temp file left behind"
