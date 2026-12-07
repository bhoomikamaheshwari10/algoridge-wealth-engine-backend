
import pytest

from app.modules.module5_ai_explanations.services.llm_service import (
    GroqLLMService,
    LLMServiceError,
)


def test_generate_returns_groq_response(monkeypatch):
    service = GroqLLMService()

    class FakeMessage:
        content = "This portfolio has moderate historical volatility."

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices = [FakeChoice()]

    class FakeCompletions:
        def create(self, **kwargs):
            assert kwargs["model"] == service.model
            assert kwargs["temperature"] == 0.2
            assert kwargs["max_tokens"] == 1000
            return FakeResponse()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    service.client = FakeClient()

    result = service.generate(
        system_prompt="Explain historical portfolio metrics.",
        user_prompt="Explain the volatility.",
    )

    assert result == "This portfolio has moderate historical volatility."


def test_generate_rejects_missing_api_key(monkeypatch):
    service = GroqLLMService()
    service.client = None

    with pytest.raises(LLMServiceError, match="API key"):
        service.generate("system", "user")


def test_generate_rejects_disabled_llm(monkeypatch):
    service = GroqLLMService()

    monkeypatch.setattr(
        "app.modules.module5_ai_explanations.services.llm_service.settings.ENABLE_LLM_EXPLANATION",
        False,
    )

    with pytest.raises(LLMServiceError, match="disabled"):
        service.generate("system", "user")


def test_generate_rejects_empty_response():
    service = GroqLLMService()

    class FakeMessage:
        content = "   "

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices = [FakeChoice()]

    class FakeCompletions:
        def create(self, **kwargs):
            return FakeResponse()

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    service.client = FakeClient()

    with pytest.raises(LLMServiceError, match="empty response"):
        service.generate("system", "user")


def test_generate_handles_groq_failure():
    service = GroqLLMService()

    class FakeCompletions:
        def create(self, **kwargs):
            raise RuntimeError("Simulated provider failure")

    class FakeChat:
        completions = FakeCompletions()

    class FakeClient:
        chat = FakeChat()

    service.client = FakeClient()

    with pytest.raises(LLMServiceError, match="Unable to generate"):
        service.generate("system", "user")
