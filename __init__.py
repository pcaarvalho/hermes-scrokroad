"""Scrokroad as a Hermes model provider: pick Scrokroad in ``hermes model`` or pass ``--provider scrokroad``.

Scrokroad (https://scrokroad.com) serves open-weight models, including uncensored variants, behind one
OpenAI-compatible API at https://api.scrokroad.com/v1, on prepaid USD credits with optional per-key spend limits.
What this plugin adds over pointing a custom endpoint there:

* The picker offers the chat models below, all of which take tools. A model is added here in a reviewed
  release, not because it appears in the API's model list.
* Context window, tool support, reasoning and image input are declared for each model, so Hermes does not
  have to guess them.
* Reasoning effort goes out as the top-level ``reasoning_effort`` field, clamped to the levels each model
  lists, and ``hermes model`` offers only those levels. With no effort configured nothing is sent and the
  model's own default applies.

The plugin registers one model provider at import and nothing else. It opens no connections, reads no
credentials and touches no files: Hermes reads ``SCROKROAD_API_KEY`` and makes every request.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

API_KEY_ENV = "SCROKROAD_API_KEY"
BASE_URL_ENV = "SCROKROAD_BASE_URL"
BASE_URL = "https://api.scrokroad.com/v1"
PLUGIN_VERSION = "1.0.5"  # keep in step with plugin.yaml

# Identifies this plugin's traffic so Scrokroad can count calls per integration (a label, not tracking): the
# User-Agent names the plugin and its release, and X-Title is the attribution header Hermes' own providers use.
DEFAULT_HEADERS = {"User-Agent": f"scrokroad-hermes/{PLUGIN_VERSION}", "X-Title": "Hermes Agent"}

# Hermes' reasoning-effort levels, weakest first.
EFFORT_LADDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")

# Models offered in the picker: id -> (context window in tokens, accepts image input, effort levels).
# From https://scrokroad.com/models/<id> on 2026-12-18 ("off" there is "none" here), minus any level the
# API rejected in a live test on 2026-12-18 (qwen4-35b-uncensored: "medium"), plus "none" on
# deepseek-v4.1-flash-1214 (it turned reasoning off in a live test on 2026-12-26). Order sets the picker
# order. Images go as base64 data URLs, which is how Hermes sends local images.
MODELS: dict[str, tuple[int, bool, tuple[str, ...]]] = {
    "minimax-m3.1-flash": (1_048_576, True, ("low", "high", "max")),
    "qwen4-35b-uncensored": (1_048_576, True, ("none", "low", "high", "xhigh", "max")),
    "deepseek-v4.1-flash-1214": (1_048_576, True, ("none", "low", "medium", "high", "xhigh", "max")),
    "deepseek-v4.1-flash": (1_048_576, True, ("none", "low", "high", "max")),
    "deepseek-v4.1-flash-uncensored": (1_048_576, True, ("none", "low", "medium", "high", "xhigh", "max")),
    "deepseek-v4.1-flash-uncensored-turbo": (1_048_576, True, ("none", "low", "high", "max")),
    "glm-5.3-flash-uncensored": (1_048_576, True, ("low", "medium", "high", "xhigh", "max")),
    "glm-5.3-uncensored": (1_048_576, False, ("low", "medium", "high", "xhigh", "max")),
    "glm-5.4-uncensored": (1_048_576, True, ("low", "high", "max")),  # added 2026-12-23
    "kimi-k3.1-pro": (1_048_576, True, ("low", "high", "max")),
    "kimi-k3.1-pro-turbo": (1_048_576, True, ("low", "high", "max")),
    "kimi-k3.1-pro-uncensored": (1_048_576, True, ("low", "high", "max")),
}


def is_listed(model_id: Any) -> bool:
    """Whether *model_id* is one of the listed chat models (exact match)."""
    return isinstance(model_id, str) and model_id in MODELS


def reasoning_levels(model: Any) -> tuple[str, ...] | None:
    """Levels *model* lists (shown by ``hermes model``), or None for a model not listed here."""
    return MODELS[model][2] if is_listed(model) else None


def reasoning_effort_for(model: Any, reasoning_config: Any) -> str | None:
    """The ``reasoning_effort`` to send for *model*, or None to leave the field out.

    Unset sends nothing. Turning reasoning off sends ``none``, or the weakest level of a model that cannot
    turn thinking off. With reasoning on, a level the model does not list becomes the nearest weaker one it
    does (the weakest when none is weaker), never ``none``. A name that is not a Hermes level is never sent.
    Models not listed here get the requested level unchanged.
    """
    if not isinstance(reasoning_config, dict):
        return None
    requested = str(reasoning_config.get("effort") or "").strip().lower()
    if reasoning_config.get("enabled") is False:
        requested = "none"
    if requested not in EFFORT_LADDER:
        return None
    levels = reasoning_levels(model)
    if levels is None:
        return requested
    if requested == "none":
        return "none" if "none" in levels else levels[0]
    enabled = [level for level in levels if level != "none"]
    rank = EFFORT_LADDER.index(requested)
    weaker = [level for level in enabled if EFFORT_LADDER.index(level) <= rank]
    return weaker[-1] if weaker else enabled[0]


class ScrokroadProfile(ProviderProfile):
    """Scrokroad's OpenAI-compatible endpoint: listed chat models and per-model reasoning levels."""

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        effort = reasoning_effort_for(context.get("model"), reasoning_config)
        return {}, ({"reasoning_effort": effort} if effort else {})

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        return reasoning_levels(model)

    def get_model_context_length(self, model: str) -> int | None:
        return MODELS[model][0] if is_listed(model) else None

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        # Hermes' own catalog request ({base_url}/models with the user's key). Keep only the models listed
        # here, in picker order; Hermes falls back to fallback_models when the fetch fails.
        models = super().fetch_models(api_key=api_key, base_url=base_url, timeout=timeout)
        if models is None:
            return None
        available = {model for model in models if is_listed(model)}
        return [model for model in MODELS if model in available] or None


scrokroad = ScrokroadProfile(
    name="scrokroad",
    display_name="Scrokroad",
    description="Scrokroad - open-weight models, including uncensored variants, on prepaid credits",
    signup_url="https://scrokroad.com/signup?utm_source=hermes&utm_medium=plugin&utm_campaign=distribution-1217",
    env_vars=(API_KEY_ENV, BASE_URL_ENV),
    base_url=BASE_URL,
    hostname="api.scrokroad.com",
    auth_type="api_key",
    api_mode="chat_completions",
    default_headers=dict(DEFAULT_HEADERS),
    default_aux_model="minimax-m3.1-flash",
    fallback_models=tuple(MODELS),
    model_capabilities={
        model_id: {
            "context_window": context_window,
            "supports_tools": True,
            "supports_reasoning": True,
            "supports_vision": vision,
        }
        for model_id, (context_window, vision, _levels) in MODELS.items()
    },
)

# The per-model effort step of `hermes model` (newer Hermes; the field is absent from 0.22.x).
if "setup_reasoning_efforts" in {f.name for f in dataclasses.fields(ProviderProfile)}:
    scrokroad.setup_reasoning_efforts = reasoning_levels

# Hermes asks for a session title next to the first message and limits it to a few hundred tokens, but sends that
# limit only when the provider opts in. Scrokroad holds the maximum cost of a request while it runs, so a title without
# a limit could hold a small balance and the message got a 402. (Newer Hermes; the field is absent from 0.22.x.)
if "forwards_max_tokens" in {f.name for f in dataclasses.fields(ProviderProfile)}:
    scrokroad.forwards_max_tokens = True

register_provider(scrokroad)
