"""Base LLM provider interface."""

import asyncio
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from loguru import logger


@dataclass
class ToolCallRequest:
    """A tool call request from the LLM."""
    id: str # 唯一的工具调用 ID，供后续调用结果关联使用。
    name: str # 模型请求调用的工具名称，对应提供给模型的工具列表中的 name 字段。
    arguments: dict[str, Any]
    provider_specific_fields: dict[str, Any] | None = None
    function_provider_specific_fields: dict[str, Any] | None = None

    def to_openai_tool_call(self) -> dict[str, Any]:
        """Serialize to an OpenAI-style tool_call payload."""
        tool_call = {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }
        if self.provider_specific_fields:
            tool_call["provider_specific_fields"] = self.provider_specific_fields
        if self.function_provider_specific_fields:
            tool_call["function"]["provider_specific_fields"] = self.function_provider_specific_fields
        return tool_call


@dataclass
class LLMResponse:
    """Response from an LLM provider."""
    content: str | None  # 模型返回的正文内容；若本轮主要是发起工具调用，这里可能为空。
    tool_calls: list[ToolCallRequest] = field(default_factory=list)  # 模型请求执行的工具调用列表。
    finish_reason: str = "stop"  # 本轮停止原因，如 stop、tool_calls、error。
    usage: dict[str, int] = field(default_factory=dict)  # token 用量统计，如 prompt/completion/total tokens。
    reasoning_content: str | None = None  # 模型额外返回的推理文本，如 Kimi、DeepSeek-R1。
    thinking_blocks: list[dict] | None = None  # 结构化思考块，如 Anthropic extended thinking。
    
    @property
    def has_tool_calls(self) -> bool:
        """Check if response contains tool calls."""
        return len(self.tool_calls) > 0


@dataclass(frozen=True)
class GenerationSettings:
    """Default generation parameters for LLM calls.

    Stored on the provider so every call site inherits the same defaults
    without having to pass temperature / max_tokens / reasoning_effort
    through every layer.  Individual call sites can still override by
    passing explicit keyword arguments to chat() / chat_with_retry().
    """

    temperature: float = 0.7
    max_tokens: int = 4096
    reasoning_effort: str | None = None


class LLMProvider(ABC):
    """
    Abstract base class for LLM providers.
    
    Implementations should handle the specifics of each provider's API
    while maintaining a consistent interface.
    """

    _CHAT_RETRY_DELAYS = (1, 2, 4) # 重试间隔”，一种简单的退避重试配置，只针对被判断为“可重试错误”的响应进行重试。
    _TRANSIENT_ERROR_MARKERS = (
        "429",
        "rate limit",
        "500",
        "502",
        "503",
        "504",
        "overloaded",
        "timeout",
        "timed out",
        "connection",
        "server error",
        "temporarily unavailable",
    )
    _IMAGE_UNSUPPORTED_MARKERS = (
        "image_url is only supported",
        "does not support image",
        "images are not supported",
        "image input is not supported",
        "image_url is not supported",
        "unsupported image input",
    )

    _SENTINEL = object() # 哨兵对象，接收任意对象，用于区分参数是否被显式传入

    def __init__(self, api_key: str | None = None, api_base: str | None = None):
        self.api_key = api_key
        self.api_base = api_base
        self.generation: GenerationSettings = GenerationSettings()

    # 清洗发给 LLM 的 messages 请求体的预处理，主要是把那些会导致部分 provider 报 400 错误的空内容替换掉。比如 MCP 工具调用返回的空字符串，或者一些 provider 不接受的空文本块等。
    @staticmethod
    def _sanitize_empty_content(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Replace empty text content that causes provider 400 errors.

        Empty content can appear when MCP tools return nothing. Most providers
        reject empty-string content or empty text blocks in list content.
        """
        def _empty_content_fallback(message: dict[str, Any]) -> str | None:
            if message.get("role") == "assistant" and message.get("tool_calls"):
                return None
            return "(empty)"

        def _is_empty_text_block(item: Any) -> bool:
            return (
                isinstance(item, dict)
                and item.get("type") in ("text", "input_text", "output_text")
                and not item.get("text")
            )

        result: list[dict[str, Any]] = []
        for msg in messages:
            content = msg.get("content")

            # 某些 provider 不接受 content=""。
            # 普通消息改成占位文本；assistant 工具调用消息则保留为 None，
            # 表示“本轮只有 tool_calls，没有正文”。
            if isinstance(content, str) and not content:
                clean = dict(msg)
                clean["content"] = _empty_content_fallback(msg)
                result.append(clean)
                continue

            if isinstance(content, list):
                # 删除空文本块，避免多模态/结构化 content 中出现 text 为空
                # 而被下游 provider 判为非法请求。
                filtered = [item for item in content if not _is_empty_text_block(item)]
                if len(filtered) == len(content):
                    result.append(msg)
                    continue

                clean = dict(msg)
                # 删除空文本块后：
                # - 还有剩余内容，就用过滤后的列表；
                # - 如果整条消息被删空，按上面的规则回退成 None 或 "(empty)"。
                if filtered:
                    clean["content"] = filtered
                else:
                    clean["content"] = _empty_content_fallback(msg)
                result.append(clean)
                continue

            if isinstance(content, dict):
                # 统一 content 形状：把单个内容块包装成列表，便于 provider
                # 按多段 content 的格式处理。
                clean = dict(msg)
                clean["content"] = [content]
                result.append(clean)
                continue

            result.append(msg)
        return result

    @staticmethod
    def _sanitize_request_messages(
        messages: list[dict[str, Any]],
        allowed_keys: frozenset[str],
    ) -> list[dict[str, Any]]:
        """Keep only provider-safe message keys and normalize assistant content."""
        sanitized = []
        for msg in messages:
            # 只保留当前 provider 允许的字段，丢弃内部使用或不兼容的键。
            clean = {k: v for k, v in msg.items() if k in allowed_keys}
            # 某些 provider 要求 assistant message 显式带 content，即使它只有 tool_calls。
            if clean.get("role") == "assistant" and "content" not in clean:
                clean["content"] = None
            sanitized.append(clean)
        return sanitized

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        """
        Send a chat completion request.
        
        Args:
            messages: List of message dicts with 'role' and 'content'.
            tools: Optional list of tool definitions.
            model: Model identifier (provider-specific).
            max_tokens: Maximum tokens in response.
            temperature: Sampling temperature.
            tool_choice: Tool selection strategy ("auto", "required", or specific tool dict).
        
        Returns:
            LLMResponse with content and/or tool calls.
        """
        pass

    # 是否包含“可重试错误”的特征关键词，如 429、rate limit、timeout 等。
    @classmethod
    def _is_transient_error(cls, content: str | None) -> bool:
        err = (content or "").lower()
        return any(marker in err for marker in cls._TRANSIENT_ERROR_MARKERS)

    # 是否包含“模型不支持图像输入”的特征关键词，如 "image_url is only supported" 等
    @classmethod
    def _is_image_unsupported_error(cls, content: str | None) -> bool:
        err = (content or "").lower()
        return any(marker in err for marker in cls._IMAGE_UNSUPPORTED_MARKERS)

    @staticmethod
    # 将图片内容降级为文本占位，便于不支持图像输入的模型重试。
    def _strip_image_content(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
        """Replace image_url blocks with text placeholder. Returns None if no images found."""
        found = False
        result = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                new_content = []
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "image_url":
                        new_content.append({"type": "text", "text": "[image omitted]"})
                        found = True
                    else:
                        new_content.append(b)
                result.append({**msg, "content": new_content})
            else:
                result.append(msg)
        return result if found else None

    async def _safe_chat(self, **kwargs: Any) -> LLMResponse:
        """Call chat() and convert unexpected exceptions to error responses."""
        try:
            return await self.chat(**kwargs)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return LLMResponse(content=f"Error calling LLM: {exc}", finish_reason="error")

    async def chat_with_retry(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: object = _SENTINEL,
        temperature: object = _SENTINEL,
        reasoning_effort: object = _SENTINEL,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Call chat() with retry on transient provider failures.

        Parameters default to ``self.generation`` when not explicitly passed,
        so callers no longer need to thread temperature / max_tokens /
        reasoning_effort through every layer.
        """
        # 未显式传参时，回落到 provider 级别的默认生成配置。
        if max_tokens is self._SENTINEL:
            max_tokens = self.generation.max_tokens
        if temperature is self._SENTINEL:
            temperature = self.generation.temperature
        if reasoning_effort is self._SENTINEL:
            reasoning_effort = self.generation.reasoning_effort

        # 统一整理 chat() 所需参数，便于后续复用和局部覆盖。
        kw: dict[str, Any] = dict(
            messages=messages, tools=tools, model=model,
            max_tokens=max_tokens, temperature=temperature,
            reasoning_effort=reasoning_effort, tool_choice=tool_choice,
        )

        for attempt, delay in enumerate(self._CHAT_RETRY_DELAYS, start=1):
            response = await self._safe_chat(**kw)

            if response.finish_reason != "error":
                return response

            # 非瞬时错误不做常规重试，但如果只是模型不支持图片，则去掉图片后再试一次。
            if not self._is_transient_error(response.content):
                if self._is_image_unsupported_error(response.content):
                    stripped = self._strip_image_content(messages)
                    if stripped is not None:
                        logger.warning("Model does not support image input, retrying without images")
                        return await self._safe_chat(**{**kw, "messages": stripped})
                return response

            # 对限流、超时、服务端异常等瞬时错误按退避间隔重试。
            logger.warning(
                "LLM transient error (attempt {}/{}), retrying in {}s: {}",
                attempt, len(self._CHAT_RETRY_DELAYS), delay,
                (response.content or "")[:120].lower(),
            )
            await asyncio.sleep(delay)

        # 达到预设重试次数后，再做最后一次直接尝试并返回结果。
        return await self._safe_chat(**kw)

    @abstractmethod
    def get_default_model(self) -> str:
        """Get the default model for this provider."""
        pass
