from typing import Any

from reflexio.lib._base import ReflexioBase
from reflexio.models.api_schema.retriever_schema import SetConfigResponse
from reflexio.models.config_schema import (
    Config,
    LLMConfig,
    StorageConfigManagedSupabase,
)
from reflexio.server.services.configurator.config_storage import (
    ConfigVersionProbe,
    ConfigWriteConflictError,
)


class ConfigMixin(ReflexioBase):
    def set_config(self, config: Config | dict) -> SetConfigResponse:
        """Set configuration for the organization.

        Args:
            config (Union[Config, dict]): The configuration to set

        Returns:
            dict: Response containing success status and message
        """
        try:
            configurator = self.request_context.configurator
            if isinstance(config, dict):
                normalized = configurator.normalize_config_payload(config)
                config = (
                    normalized
                    if isinstance(normalized, Config)
                    else Config(**normalized)
                )

            elif configurator.get_org_config().extraction_eligibility_disabled:
                models = config.llm_config
                if (
                    models is None
                    or "should_run_model_name" not in models.model_fields_set
                ):
                    preserved = (models or LLMConfig()).model_copy(
                        update={"should_run_model_name": False}
                    )
                    config = config.model_copy(update={"llm_config": preserved})

            # Validate storage connection before setting config.
            # If no storage_config provided, or the caller round-tripped the
            # redacted platform-managed marker that get_config() emits in place
            # of real credentials, preserve the existing storage configuration
            # (callers like get_config() don't expose storage_config for
            # security). Without this, the marker reaches the readiness check as
            # an unfillable StorageConfigManagedSupabase and fails with
            # "Storage configuration is incomplete".
            current_storage_config = configurator.get_current_storage_configuration()
            storage_config = config.storage_config
            if storage_config is None or isinstance(
                storage_config, StorageConfigManagedSupabase
            ):
                storage_config = current_storage_config
                config.storage_config = storage_config

            storage_config_changed = storage_config != current_storage_config
            if storage_config_changed or current_storage_config is None:
                # Storage validation initializes the backend and may run
                # migrations, so only do it when the storage target changes.
                if not configurator.is_storage_config_ready_to_test(
                    storage_config=storage_config
                ):
                    return SetConfigResponse(
                        success=False, msg="Storage configuration is incomplete"
                    )

                (
                    success,
                    error_msg,
                ) = configurator.test_and_init_storage_config(
                    storage_config=storage_config
                )

                if not success:
                    return SetConfigResponse(
                        success=False,
                        msg=f"Failed to validate storage connection: {error_msg}",
                    )

            # Only set config if validation passed
            configurator.set_config(config)

            return SetConfigResponse(success=True, msg="Configuration set successfully")
        except ConfigWriteConflictError:
            raise
        except Exception as e:
            return SetConfigResponse(
                success=False, msg=f"Failed to set configuration: {str(e)}"
            )

    def get_config(self) -> Config:
        """Get a copy of the configuration for the organization.

        Returns:
            Config: The current configuration
        """
        return self.request_context.configurator.get_config().model_copy(deep=True)

    def loaded_config_version(self) -> ConfigVersionProbe:
        """Return the revision captured before this instance loaded its config.

        None identifies unsupported probing or explicitly supplied config. A
        failed probe makes the instance unsuitable for caching until a retry.
        """
        return self.request_context.configurator.loaded_config_version

    def current_config_version(self) -> tuple[str, Any] | None:
        """Cheap probe of the persisted config version.

        Delegates to the underlying ``ConfigStorage.get_version()``.
        Used by the per-org Reflexio cache to detect out-of-band
        configuration changes (file edits, replica writes, direct DB
        updates) without doing a full reload on every request.

        Returns:
            tuple[str, Any] | None: ``("file", mtime)`` for file-backed
            storage, ``("db", version)`` for DB-backed storage, or
            ``None`` only when probing is unsupported. Probe failures raise
            and the cache retains its existing stamp for a later retry.
        """
        return self.request_context.configurator.config_storage.get_version()
