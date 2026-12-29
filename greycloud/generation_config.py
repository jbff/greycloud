"""
Request-config building shared by the sync and async clients.

Both clients used to carry their own copy of this code; one copy keeps a new
option from reaching only one of them.
"""

from typing import Any, Dict, List, Optional

from google.genai import types

from .cache_control import resolve_cache_write_opt_out
from .config import GreyCloudConfig, gemini_4_thinking_levels, is_gemini_4


class GenerateConfigMixin:
    """Builds ``GenerateContentConfig`` from ``self.config`` and call options."""

    config: GreyCloudConfig

    def _build_tools(self) -> List[types.Tool]:
        """Build tools list based on configuration.

        The ``tools.retrieval.vertexAiSearch`` tool is only included in
        ``grounding_mode == "tool"`` (the legacy escape hatch). In the default
        ``"inject"`` mode the retrieval tool is dropped: grounding is performed
        by an explicit Discovery Engine search whose results are injected into
        the prompt (see ``_apply_grounding``).
        """
        tools = []

        if (
            self.config.use_vertex_ai_search
            and self.config.vertex_ai_search_datastore
            and self.config.grounding_mode == "tool"
        ):
            tools.append(
                types.Tool(
                    retrieval=types.Retrieval(
                        vertex_ai_search=types.VertexAISearch(
                            datastore=self.config.vertex_ai_search_datastore
                        )
                    )
                )
            )

        return tools

    def _build_generate_config(
        self,
        model: Optional[str] = None,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        safety_settings: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[types.Tool]] = None,
        thinking_level: Optional[str] = None,
        cached_content: Optional[str] = None,
        request_timeout: Optional[int] = None,
        http_options: Optional[types.HttpOptions] = None,
        *,
        disable_cache_writes: bool = False,
        **kwargs,
    ) -> types.GenerateContentConfig:
        """Build GenerateContentConfig from parameters and config"""
        effective_model = model or self.config.model
        gemini_4 = is_gemini_4(effective_model)
        if disable_cache_writes and (
            kwargs.get("cache_control") is not None
            or kwargs.get("cacheControl") is not None
        ):
            raise ValueError(
                "Pass either disable_cache_writes or cache_control, not both."
            )
        # Decided here, i.e. before any grounding search runs. None means
        # "send nothing": not requested, or not possible yet (and logged).
        cache_control = resolve_cache_write_opt_out(
            disable_cache_writes, effective_model
        )

        # Handle request_timeout / http_options
        if request_timeout is None and "request_timeout" in kwargs:
            request_timeout = kwargs.pop("request_timeout")
        # Same rules as GreyCloudConfig: int (never bool), >= 1. A bad
        # per-call value must fail before any API/grounding work.
        if request_timeout is not None:
            if not isinstance(request_timeout, int) or isinstance(
                request_timeout, bool
            ):
                raise TypeError(
                    f"request_timeout must be an int; got "
                    f"{type(request_timeout).__name__}"
                )
            if request_timeout < 1:
                raise ValueError("request_timeout must be >= 1")
        final_http_options = http_options
        # Coerce REST-style dict options before any merge: dicts have no
        # model_copy and would crash (or pass raw) below.
        if final_http_options is not None and isinstance(final_http_options, dict):
            final_http_options = types.HttpOptions(**final_http_options)
        if request_timeout is not None:
            timeout_ms = request_timeout * 1000
            if final_http_options is not None:
                # Merge: keep caller headers/retry_options while applying the
                # per-call deadline.
                final_http_options = final_http_options.model_copy(
                    update={"timeout": timeout_ms}
                )
            else:
                final_http_options = types.HttpOptions(timeout=timeout_ms)
        elif final_http_options is None and "http_options" in kwargs:
            final_http_options = kwargs.pop("http_options")
            if isinstance(final_http_options, dict):
                final_http_options = types.HttpOptions(**final_http_options)

        if gemini_4:
            allowed_levels = gemini_4_thinking_levels(effective_model)
            choices = ", ".join(allowed_levels)
            # Check thinking budget in kwargs. None means "unset", so only a
            # real value is rejected.
            flat_budget = kwargs.pop("thinking_budget", None)
            flat_budget_camel = kwargs.pop("thinkingBudget", None)
            if flat_budget is not None or flat_budget_camel is not None:
                raise ValueError(
                    "Gemini 4 does not support thinking_budget; use thinking_level instead."
                )

            # Check and pop thinking_config / thinkingConfig in kwargs
            # Always pop so config_dict.update(kwargs) can never overwrite the sanitized thinking_config!
            tc_snake = kwargs.pop("thinking_config", None)
            tc_camel = kwargs.pop("thinkingConfig", None)
            if tc_snake is not None and tc_camel is not None:
                # Pop both unconditionally, then name the conflict: letting
                # the second spelling through yields pydantic's opaque
                # extra_forbidden error instead.
                raise ValueError(
                    "Pass either thinking_config or thinkingConfig, not both: "
                    "they are two spellings of the same option."
                )
            tc = tc_snake if tc_snake is not None else tc_camel

            tc_thinking_level = None
            if tc is not None:
                if getattr(tc, "thinking_budget", None) is not None:
                    raise ValueError(
                        "Gemini 4 does not support thinking_budget; use thinking_level instead."
                    )
                if isinstance(tc, dict):
                    if (
                        tc.get("thinking_budget") is not None
                        or tc.get("thinkingBudget") is not None
                    ):
                        raise ValueError(
                            "Gemini 4 does not support thinking_budget; use thinking_level instead."
                        )
                    tc_thinking_level = tc.get("thinking_level") or tc.get(
                        "thinkingLevel"
                    )
                else:
                    tc_thinking_level = getattr(tc, "thinking_level", None)

                # Validate tc_thinking_level if present
                if tc_thinking_level is not None:
                    chk_lvl = tc_thinking_level
                    if hasattr(chk_lvl, "value"):
                        chk_lvl = chk_lvl.value
                    if str(chk_lvl).upper() == "MINIMAL":
                        raise ValueError(
                            f"Gemini 4 does not support thinking_level='MINIMAL'; choose from {choices}."
                        )

            # Check cached_content (snake_case kwarg and REST-style alias).
            # Pop both unconditionally so neither can leak into config_dict.
            kw_cached = kwargs.pop("cached_content", None)
            kw_cached_camel = kwargs.pop("cachedContent", None)
            effective_cached_content = cached_content or kw_cached or kw_cached_camel
            if effective_cached_content:
                raise ValueError(
                    f"Model {effective_model} does not support explicit cached_content. "
                    "Gemini 4 models rely entirely on automatic implicit durable caching in Vertex AI."
                )

            # Pop unsupported sampling & penalty parameters
            kwargs.pop("frequency_penalty", None)
            kwargs.pop("frequencyPenalty", None)
            kwargs.pop("presence_penalty", None)
            kwargs.pop("presencePenalty", None)
            kwargs.pop("temperature", None)
            kwargs.pop("top_p", None)
            kwargs.pop("topP", None)
            kwargs.pop("top_k", None)
            kwargs.pop("topK", None)

            # Thinking config for Gemini 4: defaults to MEDIUM, rejects MINIMAL
            effective_thinking_level = thinking_level
            if effective_thinking_level is None:
                if "thinking_level" in kwargs:
                    effective_thinking_level = kwargs.pop("thinking_level")
                elif "thinkingLevel" in kwargs:
                    # REST-style alias: honor it instead of dropping it.
                    effective_thinking_level = kwargs.pop("thinkingLevel")
            else:
                kwargs.pop("thinking_level", None)
                kwargs.pop("thinkingLevel", None)

            if effective_thinking_level is None:
                effective_thinking_level = tc_thinking_level
            if effective_thinking_level is None:
                effective_thinking_level = self.config.thinking_level or "MEDIUM"

            if hasattr(effective_thinking_level, "value"):
                effective_thinking_level = effective_thinking_level.value

            level_str = str(effective_thinking_level).upper()
            if level_str == "MINIMAL":
                raise ValueError(
                    f"Gemini 4 does not support thinking_level='MINIMAL'; choose from {choices}."
                )
            if level_str not in allowed_levels:
                raise ValueError(
                    f"Invalid thinking_level '{effective_thinking_level}' for Gemini 4; choose from {choices}."
                )

            thinking_level_enum = getattr(types.ThinkingLevel, level_str, None)
            # A caller-supplied include_thoughts (object or dict, camelCase or
            # snake_case) wins; the config default applies only when the caller
            # is silent.
            # G4 new default: a None config default resolves to True.
            caller_include_thoughts = (
                True
                if self.config.include_thoughts is None
                else self.config.include_thoughts
            )
            if tc is not None:
                if isinstance(tc, dict):
                    ci = tc.get("include_thoughts")
                    if ci is None:
                        ci = tc.get("includeThoughts")
                else:
                    ci = getattr(tc, "include_thoughts", None)
                if ci is not None:
                    caller_include_thoughts = ci
            thinking_cfg = types.ThinkingConfig(
                thinking_level=thinking_level_enum or level_str,  # type: ignore[arg-type]
                include_thoughts=caller_include_thoughts,
            )

            final_max_output_tokens = (
                max_output_tokens
                if max_output_tokens is not None
                else self.config.max_output_tokens
            )
            final_safety_settings = (
                safety_settings
                if safety_settings is not None
                else self.config.safety_settings
            )
            final_system_instruction = (
                system_instruction
                if system_instruction is not None
                else self.config.system_instruction
            )
            final_tools = tools if tools is not None else self._build_tools()

            safety_settings_list: Optional[List[types.SafetySetting]] = None
            if final_safety_settings is not None:
                safety_settings_list = []
                for setting in final_safety_settings:
                    if isinstance(setting, dict):
                        safety_settings_list.append(
                            types.SafetySetting(
                                category=setting["category"],
                                threshold=setting["threshold"],
                            )
                        )
                    else:
                        safety_settings_list.append(setting)

            config_dict: Dict[str, Any] = {
                "max_output_tokens": final_max_output_tokens,
                "tools": final_tools,
                "thinking_config": thinking_cfg,
            }
            if safety_settings_list is not None:
                config_dict["safety_settings"] = safety_settings_list
            if self.config.seed is not None:
                config_dict["seed"] = self.config.seed
            if final_system_instruction:
                config_dict["system_instruction"] = [
                    types.Part.from_text(text=final_system_instruction)
                ]
            if final_http_options is not None:
                config_dict["http_options"] = final_http_options
            config_dict["automatic_continuation"] = self.config.automatic_continuation
            if cache_control is not None:
                config_dict["cache_control"] = cache_control
            config_dict.update(kwargs)
            return types.GenerateContentConfig(**config_dict)

        # Non-Gemini 4: retain current behavior
        final_temperature = (
            temperature if temperature is not None else self.config.temperature
        )
        final_top_p = top_p if top_p is not None else self.config.top_p
        final_max_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else self.config.max_output_tokens
        )
        final_safety_settings = (
            safety_settings
            if safety_settings is not None
            else self.config.safety_settings
        )
        final_system_instruction = (
            system_instruction
            if system_instruction is not None
            else self.config.system_instruction
        )
        final_tools = tools if tools is not None else self._build_tools()
        final_thinking_level = (
            thinking_level if thinking_level is not None else self.config.thinking_level
        )

        # Build safety settings
        # None  -> omit from config, letting Vertex defaults apply.
        # []    -> send an explicit empty list.
        # list  -> convert dicts to SafetySetting as needed.
        safety_settings_list = None
        if final_safety_settings is not None:
            safety_settings_list = []
            for setting in final_safety_settings:
                if isinstance(setting, dict):
                    safety_settings_list.append(
                        types.SafetySetting(
                            category=setting["category"],
                            threshold=setting["threshold"],
                        )
                    )
                else:
                    safety_settings_list.append(setting)

        # Build config dict
        config_dict = {
            "temperature": final_temperature,
            "top_p": final_top_p,
            "max_output_tokens": final_max_output_tokens,
            "tools": final_tools,
        }

        if safety_settings_list is not None:
            config_dict["safety_settings"] = safety_settings_list

        # Add seed if configured
        if self.config.seed is not None:
            config_dict["seed"] = self.config.seed

        # Add system instruction if provided
        if final_system_instruction:
            config_dict["system_instruction"] = [
                types.Part.from_text(text=final_system_instruction)
            ]

        # Add thinking config if configured.
        # include_thoughts is only sent when the config explicitly opts in:
        # a None config default restores the pre-0.5 field omission on
        # non-Gemini-4 models.
        if final_thinking_level:
            tc_kwargs: Dict[str, Any] = {"thinking_level": final_thinking_level}
            if self.config.include_thoughts is not None:
                tc_kwargs["include_thoughts"] = self.config.include_thoughts
            config_dict["thinking_config"] = types.ThinkingConfig(**tc_kwargs)

        # Add cached content reference if provided
        if cached_content:
            config_dict["cached_content"] = cached_content

        if final_http_options is not None:
            config_dict["http_options"] = final_http_options

        # Add any additional kwargs
        config_dict["automatic_continuation"] = self.config.automatic_continuation
        if cache_control is not None:
            config_dict["cache_control"] = cache_control
        config_dict.update(kwargs)

        return types.GenerateContentConfig(**config_dict)

    def _validate_generate_config(
        self,
        request_timeout: Optional[int],
        generate_kwargs: Dict[str, Any],
    ) -> None:
        """Raise deterministic config errors before any API/grounding work.

        ``generate_with_retry`` accepts the grounding options alongside the
        generation options; drop those before building the config so only
        real generation parameters are validated.
        """
        config_kwargs = {
            key: value
            for key, value in generate_kwargs.items()
            if key
            not in ("retry_unquoted", "grounding_query", "grounding", "on_grounding")
        }
        self._build_generate_config(request_timeout=request_timeout, **config_kwargs)
