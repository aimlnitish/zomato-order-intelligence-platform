"""Compatibility wrappers for the canonical input guard implementation."""

from app.guardrails import InjectionResult, apply_input_guard, detect_prompt_injection

__all__ = ["InjectionResult", "apply_input_guard", "detect_prompt_injection"]
