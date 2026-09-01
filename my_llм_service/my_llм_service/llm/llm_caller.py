"""
LLM Caller Layer: вызов LLM с retry, timeout и fallback.

Retry применяется ТОЛЬКО для временных ошибок:
  - TimeoutError (таймаут)
  - ConnectionError (сетевая ошибка)
  - OSError (сетевая ошибка)

Постоянные ошибки НЕ повторяются:
  - 4xx ошибки от API (например, 401 Unauthorized, 429 RateLimit)
  - Ошибки валидации

Каждый этап логируется: время, промпт, ответ, ошибки.
"""

import asyncio
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Конфигурация ───
MAX_RETRIES = 3              # количество повторных попыток
BASE_TIMEOUT = 30.0          # таймаут одного запроса (сек.)
BASE_DELAY = 1.0             # начальная задержка для backoff (сек.)
MAX_DELAY = 10.0             # максимальная задержка между попытками


class LLMUnavailableError(Exception):
    """Все попытки вызова LLM исчерпаны."""
    pass


# ─── Fallback-ответ ───

FALLBACK_RESPONSE = (
    "Сервис временно недоступен. Пожалуйста, попробуйте позже."
)


# ─── Определение типа ошибки ───

def _is_transient_error(exc: Exception) -> bool:
    """
    Определяет, является ли ошибка временной (поддающейся retry).

    Временные ошибки (retry):
      - TimeoutError
      - ConnectionError
      - OSError (сетевые)

    Постоянные ошибки (без retry):
      - Любые другие исключения
    """
    return isinstance(exc, (TimeoutError, ConnectionError, OSError))


async def call_llm(prompt: str, request_id: str = "") -> str:
    """
    Вызов LLM с retry (экспоненциальный backoff) и таймаутом.

    Последовательность:
    1. Делает до MAX_RETRIES попыток вызвать _llm_request()
    2. Каждая попытка ограничена таймаутом BASE_TIMEOUT (30 сек)
    3. Retry ТОЛЬКО для временных ошибок (таймауты, сетевые)
    4. Постоянные ошибки — сразу возвращаются
    5. При исчерпании retry — возвращает FALLBACK_RESPONSE

    Args:
        prompt: сформированный промпт
        request_id: ID запроса для трассировки

    Returns:
        Ответ модели или fallback-текст
    """
    last_exception: Optional[Exception] = None

    # Логирование начала вызова
    logger.info(
        "LLM call started",
        extra={
            "request_id": request_id,
            "stage": "llm",
            "prompt": prompt,
            "prompt_length": len(prompt),
        },
    )

    for attempt in range(1, MAX_RETRIES + 1):
        delay = min(BASE_DELAY * (2 ** (attempt - 1)), MAX_DELAY)

        try:
            logger.info(
                "LLM call attempt %d/%d",
                attempt, MAX_RETRIES,
                extra={
                    "request_id": request_id,
                    "stage": "llm",
                    "attempt": attempt,
                    "max_retries": MAX_RETRIES,
                },
            )
            result = await asyncio.wait_for(
                _llm_request(prompt),
                timeout=BASE_TIMEOUT,
            )
            logger.info(
                "LLM call succeeded",
                extra={
                    "request_id": request_id,
                    "stage": "llm",
                    "response": result,
                    "response_length": len(result),
                },
            )
            return result

        except asyncio.TimeoutError as exc:
            # Временная ошибка — retry
            last_exception = exc
            logger.warning(
                "Timeout on attempt %d/%d (transient, will retry)",
                attempt, MAX_RETRIES,
                extra={
                    "request_id": request_id,
                    "stage": "llm",
                    "attempt": attempt,
                    "max_retries": MAX_RETRIES,
                    "timeout": BASE_TIMEOUT,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                },
            )

        except (ConnectionError, OSError) as exc:
            # Временная ошибка — retry
            last_exception = exc
            logger.warning(
                "Network error on attempt %d/%d (transient, will retry)",
                attempt, MAX_RETRIES,
                extra={
                    "request_id": request_id,
                    "stage": "llm",
                    "attempt": attempt,
                    "max_retries": MAX_RETRIES,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                },
            )

        except Exception as exc:
            # Постоянная ошибка — НЕ retry, сразу возвращаем fallback
            logger.error(
                "Permanent error on attempt %d/%d (no retry)",
                attempt, MAX_RETRIES,
                extra={
                    "request_id": request_id,
                    "stage": "llm",
                    "attempt": attempt,
                    "max_retries": MAX_RETRIES,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                },
            )
            return FALLBACK_RESPONSE

        # Экспоненциальная задержка перед следующей попыткой
        if attempt < MAX_RETRIES:
            logger.info(
                "Retrying in %.1fs ...", delay,
                extra={
                    "request_id": request_id,
                    "stage": "llm",
                    "delay": delay,
                },
            )
            await asyncio.sleep(delay)

    # ── Все попытки исчерпаны — fallback ──
    logger.error(
        "All %d attempts failed",
        MAX_RETRIES,
        extra={
            "request_id": request_id,
            "stage": "llm",
            "error": {"type": type(last_exception).__name__, "message": str(last_exception)},
        },
    )
    return FALLBACK_RESPONSE


async def _llm_request(prompt: str) -> str:
    """
    Реальный вызов LLM API.
    Заменить на OpenAI / Anthropic / vLLM и т.д.
    """
    return await _mock_llm_call(prompt)


async def _mock_llm_call(prompt: str) -> str:
    """
    Mock-реализация LLM.
    Заменить на реальный провайдер.

    Пример для OpenAI (раскомментировать при настройке):

    ```python
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = await client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
        temperature=0.7,
    )
    return resp.choices[0].message.content
    ```
    """
    # Имитация задержки сети
    await asyncio.sleep(0.05)

    # Простая «ответ» для демонстрации
    return f"[mock] Ответ на: {prompt[:100]}..."
