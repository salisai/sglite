"""sglite: a minimal, educational LLM inference engine for Qwen2.5-0.5B."""

# Bump this every time the engine gets a new optimization. The benchmark
# stamps it into every result file so versions can be compared side by side.
VERSION = "v1"

from .engine import DEFAULT_MODEL, Engine, SamplingParams  # noqa: E402

__all__ = ["VERSION", "DEFAULT_MODEL", "Engine", "SamplingParams"]
