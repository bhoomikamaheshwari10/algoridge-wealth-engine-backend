
import logging
from typing import Optional

from groq import Groq

from app.core.config import settings

logger = logging.getLogger(__name__)


class LLMServiceError(Exception):
    """Raised when the LLM service cannot generate a response."""


class GroqLLMService:
    """Handles communication with the Groq language model."""

    def __init__(self):
        self.api_key = settings.GROQ_API_KEY
        self.model = settings.GROQ_MODEL
        self.timeout = settings.GROQ_TIMEOUT_SECONDS

        self.client: Optional[Groq] = None

        if self.api_key:
            self.client = Groq(
                api_key=self.api_key,
                timeout=self.timeout,
            )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ) -> str:
        """Generate a response using the configured Groq model."""

        if not settings.ENABLE_LLM_EXPLANATION:
            raise LLMServiceError("LLM explanations are currently disabled.")

        if self.client is None:
            raise LLMServiceError("Groq API key is not configured.")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )

            content = response.choices[0].message.content

            if not content or not content.strip():
                raise LLMServiceError("Groq returned an empty response.")

            return content.strip()

        except LLMServiceError:
            raise

        except Exception as exc:
            logger.exception("Groq generation failed")
            raise LLMServiceError(
                "Unable to generate an explanation right now."
            ) from exc
