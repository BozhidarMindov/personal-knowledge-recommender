"""Shared LLM interfaces for recommendation helpers."""

from typing import Any, Protocol


class CompletionLlm(Protocol):
    """Minimal provider-agnostic LLM interface."""

    def complete(self, prompt: str) -> Any:
        """Complete a prompt.

        Args:
            prompt: Prompt text to complete.

        Returns:
            Provider-specific completion response.
        """
        ...
