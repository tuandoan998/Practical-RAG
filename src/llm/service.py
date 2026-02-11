"""
LLM service for generating answers using OpenAI.

This module provides the core LLM integration with:
- Configurable model parameters
- Structured request/response handling
- Logging and observability
"""
from typing import TYPE_CHECKING

from openai import OpenAI

from common.logger import get_logger
from llm.prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from llm.types import LLMRequest, LLMResponse

if TYPE_CHECKING:
    from config.settings import Settings

logger = get_logger(__name__)


class LLMService:
    """Service for generating LLM responses.
    
    Args:
        settings: Application settings instance.
        client: Optional OpenAI client for testing.
    """
    
    def __init__(
        self,
        settings: "Settings",
        client: OpenAI | None = None,
    ) -> None:
        self._settings = settings
        self._client = client or OpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout=settings.openai_timeout_seconds,
        )
        logger.info(
            "LLMService initialized",
            extra={"model": settings.openai_model},
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate an answer for the given request.
        
        Args:
            request: LLM request containing query and context.
            
        Returns:
            LLMResponse with the generated answer.
        """
        context_text = "\n\n".join(
            f"[{c.id}] {c.text}" for c in request.context
        )

        prompt = USER_PROMPT_TEMPLATE.format(
            query=request.query,
            context=context_text,
        )

        logger.debug(
            "Generating response",
            extra={
                "query": request.query[:50],
                "context_chunks": len(request.context),
            },
        )

        response = self._client.chat.completions.create(
            model=self._settings.openai_model,
            temperature=self._settings.openai_temperature,
            max_tokens=self._settings.openai_max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )

        answer = response.choices[0].message.content
        tokens_used = response.usage.total_tokens if response.usage else 0

        logger.info(
            "Generated response",
            extra={"tokens_used": tokens_used},
        )

        return LLMResponse(
            answer=answer.strip() if answer else "",
            model=self._settings.openai_model,
            tokens_used=tokens_used,
        )
