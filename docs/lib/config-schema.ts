// TypeScript mirror of the subset of `reflexio/models/config_schema.py`
// that the interactive /configure page edits. Only SQLite storage is
// represented — this repo does not support Supabase or Disk backends.

export type ExtractionPreset = "quick_chat" | "standard" | "long_form" | "high_volume";

export interface StorageConfigSQLite {
	db_path: string | null;
}

export interface OpenAIConfig {
	api_key: string | null;
	azure_config?: {
		api_key: string;
		endpoint: string;
		api_version: string;
	} | null;
}

export interface SimpleKeyConfig {
	api_key: string;
}

export interface DashScopeConfig {
	api_key: string;
	api_base: string | null;
}

export interface CustomEndpointConfig {
	api_key: string;
	api_base: string;
}

export interface APIKeyConfig {
	custom_endpoint: CustomEndpointConfig | null;
	openai: OpenAIConfig | null;
	anthropic: SimpleKeyConfig | null;
	openrouter: SimpleKeyConfig | null;
	gemini: SimpleKeyConfig | null;
	minimax: SimpleKeyConfig | null;
	deepseek: SimpleKeyConfig | null;
	dashscope: DashScopeConfig | null;
	zai: SimpleKeyConfig | null;
	moonshot: SimpleKeyConfig | null;
	xai: SimpleKeyConfig | null;
}

export interface LLMConfig {
	should_run_model_name: string | false | null;
	generation_model_name: string | null;
	evaluation_model_name?: string | null;
	embedding_model_name: string | null;
	pre_retrieval_model_name: string | null;
	// Must stay listed in cleanLlm below: /api/set_config is a full replacement,
	// so a field this serializer omits is silently wiped whenever the dashboard
	// saves any unrelated setting.
	generation_timeout_seconds: number | null;
}

export interface ProfileExtractorConfig {
	extraction_definition_prompt: string;
	context_prompt: string | null;
	tagging_definition_prompt: string | null;
}

export interface PlaybookAggregatorConfig {
	min_cluster_size: number;
	reaggregation_trigger_count: number;
	clustering_similarity: number | null;
	direction_overlap_threshold: number;
}

export interface DeduplicationConfig {
	search_threshold: number;
	search_top_k: number;
}

export interface UserPlaybookExtractorConfig {
	extraction_definition_prompt: string;
	context_prompt: string | null;
	tagging_definition_prompt: string | null;
	aggregation_config: PlaybookAggregatorConfig;
	deduplication_config: DeduplicationConfig | null;
}

export interface AgentSuccessConfig {
	success_definition_prompt: string;
	tagging_definition_prompt: string | null;
	sampling_rate: number;
}

export interface ToolUseConfig {
	tool_name: string;
	tool_description: string;
}

export interface ReflexioConfig {
	storage_config: StorageConfigSQLite | null;
	agent_context_prompt: string | null;
	tool_can_use: ToolUseConfig[] | null;
	profile_extractor_config: ProfileExtractorConfig | null;
	user_playbook_extractor_config: UserPlaybookExtractorConfig | null;
	agent_success_config: AgentSuccessConfig | null;
	profile_window_size: number;
	profile_stride_size: number;
	playbook_window_size: number;
	playbook_stride_size: number;
	api_key_config: APIKeyConfig | null;
	llm_config: LLMConfig | null;
	enable_document_expansion: boolean;
}

// Preset → (window_size, stride_size). Mirrors _PRESET_VALUES in
// config_migration.py; UI shortcuts save only canonical numeric geometry.
export const PRESET_VALUES: Record<ExtractionPreset, [number, number]> = {
	quick_chat: [5, 3],
	standard: [10, 5],
	long_form: [25, 10],
	high_volume: [15, 8],
};

export function applyExtractionPreset(
	config: ReflexioConfig,
	preset: ExtractionPreset,
): ReflexioConfig {
	const [width, stride] = PRESET_VALUES[preset];
	return {
		...config,
		profile_window_size: width,
		profile_stride_size: config.profile_stride_size === 0 ? 0 : stride,
		playbook_window_size: width,
		playbook_stride_size: stride,
	};
}

export const EXTRACTION_PRESET_LABELS: Record<ExtractionPreset, string> = {
	quick_chat: "Quick chat (support bots, quick Q&A)",
	standard: "Standard (general conversational agents)",
	long_form: "Long form (coding assistants, research)",
	high_volume: "High volume (1000+ daily interactions)",
};

export function defaultConfig(): ReflexioConfig {
	return {
		storage_config: { db_path: null },
		agent_context_prompt: null,
		tool_can_use: null,
		profile_extractor_config: defaultProfileExtractor(),
		user_playbook_extractor_config: defaultPlaybookExtractor(),
		agent_success_config: null,
		profile_window_size: 10,
		profile_stride_size: 8,
		playbook_window_size: 10,
		playbook_stride_size: 8,
		api_key_config: null,
		llm_config: null,
		enable_document_expansion: false,
	};
}

export function defaultProfileExtractor(): ProfileExtractorConfig {
	return {
		extraction_definition_prompt: "",
		context_prompt: null,
		tagging_definition_prompt: null,
	};
}

export function defaultPlaybookExtractor(): UserPlaybookExtractorConfig {
	return {
		extraction_definition_prompt: "",
		context_prompt: null,
		tagging_definition_prompt: null,
		aggregation_config: {
			min_cluster_size: 2,
			reaggregation_trigger_count: 2,
			clustering_similarity: null,
			direction_overlap_threshold: 0.6,
		},
		deduplication_config: null,
	};
}

export function defaultAgentSuccess(): AgentSuccessConfig {
	return {
		success_definition_prompt: "",
		tagging_definition_prompt: null,
		sampling_rate: 1.0,
	};
}

export function defaultTool(): ToolUseConfig {
	return { tool_name: "", tool_description: "" };
}

// Hydration keeps the complete server snapshot while defaults stabilize the UI.
// The editor renders a subset; its full-config save must retain other policies.
export function hydrateConfig(raw: unknown): ReflexioConfig {
	const base = defaultConfig();
	if (!raw || typeof raw !== "object") return base;
	const incoming = raw as Partial<ReflexioConfig>;
	const rawConfig = raw as Record<string, unknown>;
	if (
		["window_size", "stride_size", "skip_should_run_check"].some((key) =>
			Object.hasOwn(rawConfig, key),
		) ||
		["profile_extractor_config", "user_playbook_extractor_config"].some((key) => {
			const extractor = rawConfig[key];
			return (
				extractor !== null &&
				typeof extractor === "object" &&
				["manual_trigger", "window_size_override", "stride_size_override"].some((field) =>
					Object.hasOwn(extractor, field),
				)
			);
		})
	) {
		throw new Error(
			"This server uses retired extraction settings. Upgrade its saved configuration and reload before editing.",
		);
	}
	const gateway = incoming.api_key_config?.custom_endpoint;
	if (gateway && Object.hasOwn(gateway, "model")) {
		throw new Error(
			"This server uses the retired custom endpoint model setting. Upgrade its saved configuration and reload before editing.",
		);
	}
	const models = incoming.llm_config;
	const eligibility = models?.should_run_model_name;
	return {
		...base,
		...incoming,
		...(models && typeof eligibility === "string" && !eligibility.trim()
			? { llm_config: { ...models, should_run_model_name: null } }
			: {}),
		agent_success_config: incoming.agent_success_config ?? null,
	};
}

// Strip empty strings → null and empty arrays → null so the server receives
// a clean payload. The Pydantic model rejects empty strings for `NonEmptyStr`
// fields, so leaving them in would produce confusing 422s.
export function serializeConfig(config: ReflexioConfig) {
	const clean = <T>(v: T): T | null => {
		if (v === null || v === undefined) return null;
		if (typeof v === "string" && v.trim() === "") return null;
		return v;
	};

	const cleanApiKeys = (keys: APIKeyConfig | null): APIKeyConfig | null => {
		if (!keys) return null;
		const out: APIKeyConfig = { ...keys };
		for (const provider of [
			"anthropic",
			"openrouter",
			"gemini",
			"minimax",
			"deepseek",
			"zai",
			"moonshot",
			"xai",
		] as const) {
			const entry = out[provider];
			if (!entry || clean(entry.api_key) === null) out[provider] = null;
		}
		if (out.openai?.azure_config) {
			const azure = { ...out.openai.azure_config };
			// Known retired input, not an opaque extension: the model ID owns routing.
			Reflect.deleteProperty(azure, "deployment_name");
			out.openai = { ...out.openai, azure_config: azure };
		}
		if (out.openai && clean(out.openai.api_key) === null) {
			out.openai = out.openai.azure_config ? { ...out.openai, api_key: null } : null;
		}
		if (out.dashscope && clean(out.dashscope.api_key) === null) {
			out.dashscope = null;
		} else if (out.dashscope) {
			out.dashscope = {
				...out.dashscope,
				api_key: out.dashscope.api_key,
				api_base: clean(out.dashscope.api_base),
			};
		}
		if (out.custom_endpoint) {
			const ce = out.custom_endpoint;
			if (clean(ce.api_key) === null || clean(ce.api_base) === null) {
				out.custom_endpoint = null;
			}
		}
		const hasAny = Object.values(out).some((v) => v !== null);
		return hasAny ? out : null;
	};

	const cleanLlm = (llm: LLMConfig | null): LLMConfig | null => {
		if (!llm) return null;
		const { evaluation_model_name, ...otherModels } = llm;
		const evaluationModel = clean(evaluation_model_name);
		const out: LLMConfig = {
			...otherModels,
			...(evaluation_model_name !== undefined ? { evaluation_model_name: evaluationModel } : {}),
			// A null selector explicitly re-enables the default check.
			should_run_model_name: llm.should_run_model_name,
			generation_model_name: clean(llm.generation_model_name),
			embedding_model_name: clean(llm.embedding_model_name),
			pre_retrieval_model_name: clean(llm.pre_retrieval_model_name),
			generation_timeout_seconds: clean(llm.generation_timeout_seconds),
		};
		return Object.values(out).some((v) => v != null) ||
			llm.should_run_model_name === null ||
			evaluation_model_name !== undefined
			? out
			: null;
	};

	const cleanExtractor = <
		T extends {
			extraction_definition_prompt: string;
			context_prompt: string | null;
			tagging_definition_prompt: string | null;
		},
	>(
		extractor: T | null,
	): T | null => {
		if (!extractor || extractor.extraction_definition_prompt.trim() === "") {
			return null;
		}
		return {
			...extractor,
			context_prompt: clean(extractor.context_prompt),
			tagging_definition_prompt: clean(extractor.tagging_definition_prompt),
		};
	};

	const cleanAgentSuccess = (
		agentSuccess: AgentSuccessConfig | null,
	): AgentSuccessConfig | null => {
		if (!agentSuccess) return null;
		const current: AgentSuccessConfig & Record<string, unknown> = {
			...agentSuccess,
		};
		for (const key of [
			"window_size_override",
			"stride_size_override",
			"batch_size_override",
			"batch_interval_override",
			"extraction_window_size_override",
			"extraction_window_stride_override",
		]) {
			delete current[key];
		}
		return {
			...current,
			tagging_definition_prompt: clean(agentSuccess.tagging_definition_prompt),
		};
	};

	const { extraction_preset: _retiredPreset, ...canonical } = config as ReflexioConfig & {
		extraction_preset?: unknown;
	};
	return {
		...canonical,
		storage_config:
			config.storage_config && "db_path" in config.storage_config
				? {
						...config.storage_config,
						db_path: clean(config.storage_config.db_path),
					}
				: config.storage_config,
		agent_context_prompt: clean(config.agent_context_prompt),
		tool_can_use: config.tool_can_use?.length ? config.tool_can_use : null,
		profile_extractor_config: cleanExtractor(config.profile_extractor_config),
		user_playbook_extractor_config: cleanExtractor(config.user_playbook_extractor_config),
		agent_success_config: cleanAgentSuccess(config.agent_success_config),
		profile_window_size: config.profile_window_size,
		profile_stride_size: config.profile_stride_size,
		playbook_window_size: config.playbook_window_size,
		playbook_stride_size: config.playbook_stride_size,
		api_key_config: cleanApiKeys(config.api_key_config),
		llm_config: cleanLlm(config.llm_config),
		enable_document_expansion: config.enable_document_expansion,
	};
}
