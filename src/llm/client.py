"""
src/llm/client.py
Wraps the Groq API as the LLM backend.
"""

from __future__ import annotations

from typing import AsyncIterator

from groq import Groq, AsyncGroq

from config.settings import settings


def _build_messages(system: str, messages: list) -> list:
    result = []
    if system:
        result.append({"role": "system", "content": system})
    result.extend(messages)
    return result


class _Response:
    def __init__(self, text: str, prompt_tokens: int = 0, completion_tokens: int = 0):
        from types import SimpleNamespace
        self.content = [SimpleNamespace(text=text)]
        self.usage = SimpleNamespace(
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
        )


class _Messages:
    def __init__(self, client: Groq):
        self._client = client

    def create(self, *, model: str = "", max_tokens: int = 1024,
               system: str = "", messages: list, **kwargs) -> _Response:
        model = model or settings.GROQ_MODEL
        completion = self._client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=_build_messages(system, messages),
        )
        text = completion.choices[0].message.content or ""
        usage = completion.usage
        return _Response(
            text=text,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )


class GroqClient:
    """Sync client — mirrors the anthropic.Anthropic interface used in this project."""

    def __init__(self, api_key: str | None = None, **_):
        self._groq = Groq(api_key=api_key or settings.GROQ_API_KEY)
        self.messages = _Messages(self._groq)


# Keep old name as alias so existing imports don't break
ClaudeCodeClient = GroqClient


class _AsyncStreamCtx:
    """Async context manager that yields text chunks from the Groq streaming API."""

    def __init__(self, client: AsyncGroq, model: str, max_tokens: int,
                 system: str, messages: list):
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._system = system
        self._messages = messages
        self._stream = None

    async def __aenter__(self):
        self._stream = await self._client.chat.completions.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=_build_messages(self._system, self._messages),
            stream=True,
        )
        return self

    async def __aexit__(self, *_):
        pass

    async def text_stream(self) -> AsyncIterator[str]:
        async for chunk in self._stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


class _AsyncMessages:
    def __init__(self, client: AsyncGroq):
        self._client = client

    async def create(self, *, model: str = "", max_tokens: int = 1024,
                     system: str = "", messages: list, **kwargs) -> _Response:
        model = model or settings.GROQ_MODEL
        completion = await self._client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=_build_messages(system, messages),
        )
        text = completion.choices[0].message.content or ""
        usage = completion.usage
        return _Response(
            text=text,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )

    async def stream(self, *, model: str = "", max_tokens: int = 1024,
                     system: str = "", messages: list, **kwargs) -> _AsyncStreamCtx:
        model = model or settings.GROQ_MODEL
        return _AsyncStreamCtx(self._client, model, max_tokens, system, messages)


class AsyncGroqClient:
    """Async client — mirrors the anthropic.AsyncAnthropic interface."""

    def __init__(self, api_key: str | None = None, **_):
        self._groq = AsyncGroq(api_key=api_key or settings.GROQ_API_KEY)
        self.messages = _AsyncMessages(self._groq)


# Keep old name as alias so existing imports don't break
AsyncClaudeCodeClient = AsyncGroqClient
