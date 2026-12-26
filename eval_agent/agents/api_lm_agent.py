"""
API-based LM Agent using OpenAI-compatible API (e.g., SiliconFlow, DeepSeek).
Compatible with both old (0.x) and new (1.x+) OpenAI client library versions.
"""
import logging
import time
import backoff

from .base import LMAgent

logger = logging.getLogger("agent_frame")

# Try to import new OpenAI client (v1.x+)
try:
    from openai import OpenAI, APIError, APITimeoutError, RateLimitError, APIConnectionError
    OPENAI_V1 = True
except ImportError:
    # Fall back to old OpenAI client (v0.x)
    import openai
    OPENAI_V1 = False


class APILMAgent(LMAgent):
    """
    API-based LM Agent that uses OpenAI-compatible APIs.

    Config should contain:
    - model_name: The model name (e.g., "deepseek-ai/DeepSeek-V3.2")
    - api_key: API key for authentication
    - api_base: Base URL for the API (e.g., "https://api.siliconflow.cn/v1")
    - temperature: Temperature for generation (default: 0.7)
    - max_tokens: Maximum tokens to generate (default: 2048)
    - extra_body: Optional dict of provider-specific fields to pass through
    - disable_stop: Optional bool to disable stop sequences for this agent
    """

    def __init__(self, config):
        super().__init__(config)
        assert "model_name" in config, "model_name is required in config"
        assert "api_key" in config, "api_key is required in config"
        assert "api_base" in config, "api_base is required in config"

        self.model_name = config["model_name"]
        self.api_key = config["api_key"]
        self.api_base = config["api_base"]
        self.temperature = config.get("temperature", 0.7)
        self.max_tokens = config.get("max_tokens")
        self.extra_body = config.get("extra_body")
        self.reasoning_effort = config.get("reasoning_effort")
        self.disable_stop = config.get("disable_stop", False)
        if self.disable_stop:
            self.stop_words = None

        if OPENAI_V1:
            # Initialize new OpenAI client (v1.x+)
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.api_base
            )
            logger.info(f"Initialized APILMAgent with OpenAI v1.x+ client, model: {self.model_name}")
        else:
            # Configure old OpenAI client (v0.x)
            openai.api_key = self.api_key
            openai.api_base = self.api_base
            logger.info(f"Initialized APILMAgent with OpenAI v0.x client, model: {self.model_name}")
        logger.info(
            "APILMAgent reasoning config: reasoning_effort=%s, extra_body=%s",
            self.reasoning_effort,
            self.extra_body,
        )

    def __call__(self, messages) -> str:
        """
        Call the API to generate a response.

        Args:
            messages: List of message dicts with "role" and "content" keys
                     (e.g., [{"role": "user", "content": "..."}])

        Returns:
            Generated text response
        """
        if OPENAI_V1:
            return self._call_v1(messages)
        else:
            return self._call_v0(messages)

    @backoff.on_exception(
        backoff.fibo,
        Exception,  # Catch all exceptions for compatibility
        max_tries=5,
    )
    def _call_v1(self, messages) -> str:
        """Call using new OpenAI client (v1.x+)"""
        try:
            request_kwargs = {
                "model": self.model_name,
                "messages": messages,
                "temperature": self.temperature,
                "stop": self.stop_words if hasattr(self, 'stop_words') and self.stop_words else None,
            }
            if self.max_tokens is not None:
                request_kwargs["max_tokens"] = self.max_tokens
            if self.reasoning_effort:
                request_kwargs["reasoning_effort"] = self.reasoning_effort
            if self.extra_body:
                request_kwargs["extra_body"] = self.extra_body
            start_ts = time.monotonic()
            response = self.client.chat.completions.create(**request_kwargs)
            latency_s = time.monotonic() - start_ts
            raw = response.model_dump() if hasattr(response, "model_dump") else {}
            usage = raw.get("usage")
            logger.info(
                "API(v1) response: latency=%.2fs finish_reason=%s usage=%s",
                latency_s,
                (raw.get("choices") or [{}])[0].get("finish_reason"),
                usage,
            )
            content = response.choices[0].message.content
            if content:
                return content
            # Fallback for provider-specific fields
            content = self._extract_fallback_content(raw)
            if not content:
                finish_reason = None
                try:
                    finish_reason = raw["choices"][0].get("finish_reason")
                except Exception:
                    finish_reason = None
                logger.warning(f"Empty content returned by API (v1). finish_reason={finish_reason}")
            return content
        except Exception as e:
            logger.error(f"Error calling API (v1): {e}")
            raise

    @backoff.on_exception(
        backoff.fibo,
        Exception,  # Catch all exceptions for compatibility
        max_tries=5,
    )
    def _call_v0(self, messages) -> str:
        """Call using old OpenAI client (v0.x)"""
        try:
            request_kwargs = {
                "model": self.model_name,
                "messages": messages,
                "temperature": self.temperature,
                "stop": self.stop_words if hasattr(self, 'stop_words') and self.stop_words else None,
            }
            if self.max_tokens is not None:
                request_kwargs["max_tokens"] = self.max_tokens
            if self.reasoning_effort:
                request_kwargs["reasoning_effort"] = self.reasoning_effort
            if self.extra_body:
                # v0 client doesn't support extra_body; merge provider fields at top-level
                if isinstance(self.extra_body, dict):
                    request_kwargs.update(self.extra_body)
                else:
                    request_kwargs["extra_body"] = self.extra_body
            start_ts = time.monotonic()
            response = openai.ChatCompletion.create(**request_kwargs)
            latency_s = time.monotonic() - start_ts
            finish_reason = None
            usage = None
            try:
                finish_reason = response["choices"][0].get("finish_reason")
            except Exception:
                finish_reason = None
            try:
                usage = dict(response.get("usage") or {})
            except Exception:
                usage = None
            logger.info(
                "API(v0) response: latency=%.2fs finish_reason=%s usage=%s",
                latency_s,
                finish_reason,
                usage,
            )
            # response is an OpenAIObject (dict-like)
            try:
                choice = response["choices"][0]
            except Exception:
                choice = None
            content = ""
            if choice:
                message = choice.get("message") or {}
                content = message.get("content") or ""
                if not content:
                    content = self._extract_fallback_content({"choices": [choice]})
            if not content:
                logger.warning(f"Empty content returned by API (v0). finish_reason={finish_reason}")
            return content
        except Exception as e:
            logger.error(f"Error calling API (v0): {e}")
            raise

    @staticmethod
    def _extract_fallback_content(raw_response) -> str:
        """Try provider-specific fields when content is empty."""
        try:
            choice = raw_response["choices"][0]
        except Exception:
            return ""
        message = choice.get("message") or {}
        for key in ("reasoning_content", "reasoning", "thinking", "thoughts"):
            val = message.get(key)
            if val:
                return val
        # Some providers use top-level 'text' on choice
        text = choice.get("text")
        return text or ""
