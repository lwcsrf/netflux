from enum import Enum
from typing import Dict

# WORKAROUND: Prevent the OpenAI SDK from seeing a partial httpx import, even if using with httpx2.
import httpx  # noqa: F401

__all__ = [
    "Provider",
    "ModelNames",
]

class Provider(Enum):
    OpenAI = "OpenAI"
    Anthropic = "Anthropic"
    Gemini = "Gemini"
    xAI = "xAI"

# Framework assumes only using single best LLM from each provider for now.
ModelNames: Dict[Provider, str] = {
    Provider.OpenAI: "gpt-6.3-astra",
    Provider.Anthropic: "claude-opus-5-6",
    Provider.Gemini: "gemini-4-carbon",
    Provider.xAI: "grok-4.6",
}

def get_AgentNode_impl(provider: Provider) -> type:
    # Only import the specific AgentNode subtype when needed
    # to avoid unnecessary dependencies by apps that don't use all providers.
    if provider == Provider.Anthropic:
        from .anthropic import AnthropicAgentNode
        return AnthropicAgentNode
    elif provider == Provider.Gemini:
        from .gemini import GeminiAgentNode
        return GeminiAgentNode
    elif provider == Provider.OpenAI:
        from .openai import OaiAgentNode
        return OaiAgentNode
    elif provider == Provider.xAI:
        raise NotImplementedError("todo: develop the XAIAgentNode subtype.")
    else:
        raise ValueError(f"Unknown provider: {provider}")
