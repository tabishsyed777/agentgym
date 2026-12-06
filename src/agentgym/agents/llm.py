"""LLM backend adapters for OpenAI-compatible APIs, Anthropic API, and local HF models."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import httpx

from agentgym.agents.config import TransportConfig

_logger = logging.getLogger(__name__)


class ModelResponseError(ValueError):
    """The model endpoint returned an unusable completion."""


async def _post_completion(
    client: httpx.AsyncClient, url: str, headers: dict[str, str], payload: dict[str, Any]
) -> dict[str, Any]:
    try:
        response = await client.post(url, headers=headers, json=payload)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        _logger.warning("model_connect_retry", extra={"attempt": 1})
        await asyncio.sleep(0.25)
        response = await client.post(url, headers=headers, json=payload)
    response.raise_for_status()
    try:
        data = response.json()
    except ValueError as exc:
        raise ModelResponseError("Model endpoint returned invalid JSON") from exc
    if not isinstance(data, dict):
        raise ModelResponseError("Expected a JSON object from the model endpoint")
    return data


# Approximate USD per 1M tokens (input, output) for cost tracking
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
}


def estimate_token_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for API calls using known per-million pricing."""
    for prefix, (in_p, out_p) in _MODEL_PRICING_PER_1M.items():
        if model == prefix or model.startswith(prefix):
            return (prompt_tokens * in_p + completion_tokens * out_p) / 1_000_000.0
    return 0.0


@dataclass(frozen=True, slots=True)
class LLMGeneration:
    """Result from a single chat completion call."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


@runtime_checkable
class LLMBackend(Protocol):
    """Protocol for async chat completion backends."""

    model_name: str

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMGeneration:
        """Generate assistant response for chat `messages`."""
        ...


class OpenAICompatibleBackend:
    """Async adapter for OpenAI, OpenRouter, vLLM, or Ollama chat completions."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.model_name = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.timeout_s = TransportConfig.resolve(timeout_s).timeout_s

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMGeneration:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            data = await _post_completion(
                client, f"{self.base_url}/chat/completions", headers, payload
            )

        try:
            choice = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelResponseError("Missing assistant message in model response") from exc
        if not isinstance(choice, str) or not choice.strip():
            raise ModelResponseError("Expected a nonempty assistant message")
        usage = data.get("usage", {})
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        return LLMGeneration(
            text=str(choice),
            prompt_tokens=pt,
            completion_tokens=ct,
            cost_usd=estimate_token_cost(self.model_name, pt, ct),
        )


class AnthropicBackend:
    """Async adapter for Anthropic `/v1/messages` API."""

    def __init__(
        self,
        model: str = "claude-3-5-haiku-20241022",
        *,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        timeout_s: float | None = None,
    ) -> None:
        self.model_name = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = TransportConfig.resolve(timeout_s).timeout_s

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMGeneration:
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        chat_msgs = [m for m in messages if m["role"] != "system"]
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": chat_msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            data = await _post_completion(client, f"{self.base_url}/v1/messages", headers, payload)

        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise ModelResponseError("Missing content blocks in model response")
        text = "".join(
            block["text"]
            for block in blocks
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
        if not text.strip():
            raise ModelResponseError("Expected a nonempty assistant message")
        usage = data.get("usage", {})
        pt = int(usage.get("input_tokens", 0))
        ct = int(usage.get("output_tokens", 0))
        return LLMGeneration(
            text=text,
            prompt_tokens=pt,
            completion_tokens=ct,
            cost_usd=estimate_token_cost(self.model_name, pt, ct),
        )


class HuggingFaceLocalBackend:
    """Lazy-loaded local HuggingFace causal LM backend (zero API cost)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        *,
        device_map: str = "auto",
        torch_dtype: str = "auto",
    ) -> None:
        self.model_name = model_id
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self._tokenizer: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFaceLocalBackend requires `transformers` and `torch` installed."
            ) from exc

        from pathlib import Path

        dtype: Any = "auto"
        if self.torch_dtype != "auto":
            dtype = getattr(torch, self.torch_dtype)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        adapter_cfg = Path(self.model_name) / "adapter_config.json"
        if adapter_cfg.is_file():
            from peft import AutoPeftModelForCausalLM  # type: ignore[import-not-found]

            self._model = AutoPeftModelForCausalLM.from_pretrained(
                self.model_name,
                device_map=self.device_map,
                torch_dtype=dtype,
            )
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map=self.device_map,
                torch_dtype=dtype,
            )
        self._model.eval()

    def _generate_sync(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMGeneration:
        import torch

        self._ensure_loaded()
        prompt_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt_text, return_tensors="pt").to(self._model.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        do_sample = temperature > 0.0
        with torch.no_grad():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][prompt_len:]
        completion_text = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
        return LLMGeneration(
            text=str(completion_text),
            prompt_tokens=prompt_len,
            completion_tokens=int(gen_ids.shape[0]),
            cost_usd=0.0,
        )

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMGeneration:
        return await asyncio.to_thread(self._generate_sync, messages, temperature, max_tokens)


class CallableLLMBackend:
    """Lightweight backend wrapping a sync/async Python callable (for tests & scripts)."""

    def __init__(
        self,
        fn: Callable[[list[dict[str, str]]], str | LLMGeneration | Awaitable[str | LLMGeneration]],
        *,
        model_name: str = "callable-mock",
    ) -> None:
        self.model_name = model_name
        self._fn = fn

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMGeneration:
        _ = temperature, max_tokens
        res = self._fn(messages)
        if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
            res = await res
        if isinstance(res, LLMGeneration):
            return res
        return LLMGeneration(text=str(res))
