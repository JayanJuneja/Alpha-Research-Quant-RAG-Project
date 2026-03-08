"""
Abstracted LLM client supporting OpenAI and Anthropic.

Swappable providers demonstrate good architecture — interviewers notice this.
"""

from abc import ABC, abstractmethod
from typing import Generator

from config.logging_config import get_logger
from config.settings import settings

logger = get_logger(__name__)


class BaseLLMClient(ABC):
    """Abstract LLM client interface."""

    @abstractmethod
    def generate(self, messages: list[dict], **kwargs) -> str:
        """Generate a response from messages."""
        ...

    @abstractmethod
    def generate_stream(self, messages: list[dict], **kwargs) -> Generator[str, None, None]:
        """Stream a response token by token."""
        ...


class OpenAIClient(BaseLLMClient):
    """OpenAI API client."""

    def __init__(self, model: str | None = None, api_key: str | None = None):
        from openai import OpenAI

        self.model = model or settings.llm.model
        self.client = OpenAI(api_key=api_key or settings.llm.openai_api_key)

    def generate(self, messages: list[dict], **kwargs) -> str:
        temperature = kwargs.get("temperature", settings.llm.temperature)
        max_tokens = kwargs.get("max_tokens", settings.llm.max_tokens)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    def generate_stream(self, messages: list[dict], **kwargs) -> Generator[str, None, None]:
        temperature = kwargs.get("temperature", settings.llm.temperature)
        max_tokens = kwargs.get("max_tokens", settings.llm.max_tokens)

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for event in stream:
            if event.choices[0].delta.content:
                yield event.choices[0].delta.content


class AnthropicClient(BaseLLMClient):
    """Anthropic API client."""

    def __init__(self, model: str | None = None, api_key: str | None = None):
        from anthropic import Anthropic

        self.model = model or settings.llm.model
        self.client = Anthropic(api_key=api_key or settings.llm.anthropic_api_key)

    def generate(self, messages: list[dict], **kwargs) -> str:
        temperature = kwargs.get("temperature", settings.llm.temperature)
        max_tokens = kwargs.get("max_tokens", settings.llm.max_tokens)

        # Extract system message
        system = ""
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                chat_messages.append(msg)

        response = self.client.messages.create(
            model=self.model,
            system=system,
            messages=chat_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.content[0].text

    def generate_stream(self, messages: list[dict], **kwargs) -> Generator[str, None, None]:
        temperature = kwargs.get("temperature", settings.llm.temperature)
        max_tokens = kwargs.get("max_tokens", settings.llm.max_tokens)

        system = ""
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                chat_messages.append(msg)

        with self.client.messages.stream(
            model=self.model,
            system=system,
            messages=chat_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        ) as stream:
            for text in stream.text_stream:
                yield text


def get_llm_client(provider: str | None = None) -> BaseLLMClient:
    """Factory function to get the configured LLM client."""
    provider = provider or settings.llm.provider

    clients = {
        "openai": OpenAIClient,
        "anthropic": AnthropicClient,
    }

    client_cls = clients.get(provider)
    if client_cls is None:
        raise ValueError(f"Unknown LLM provider: {provider}. Options: {list(clients.keys())}")

    logger.info(f"Initialized LLM client: {provider} ({settings.llm.model})")
    return client_cls()
