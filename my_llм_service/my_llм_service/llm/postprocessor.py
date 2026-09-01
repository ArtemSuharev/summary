"""
Post-Processor Layer: очистка и валидация ответа LLM.

Обрабатывает:
  - пустой / некорректный ответ
  - лишние пробелы и артефакты генерации
  - слишком короткие / длинные ответы

Каждый шаг обернут в try/except.
Каждый этап логируется: время, запрос, ответ, ошибки.
"""

import logging
import re

logger = logging.getLogger(__name__)


class ProcessingError(Exception):
    """Ошибка пост-обработки."""
    pass


def postprocess_response(raw_response: str, request_id: str = "") -> str:
    """
    Очищает и валидирует ответ от LLM.

    1. Проверяет, что ответ не пустой (try/except)
    2. Удаляет лишние пробелы и артефакты (try/except)
    3. Проверяет минимальную длину (try/except)
    4. Обрезает по максимальной длине (try/except)

    Args:
        raw_response: сырой ответ от LLM
        request_id: ID запроса для трассировки

    Returns:
        Очищенный текст или сообщение об ошибке

    Raises:
        ProcessingError: если ответ невалиден и не может быть восстановлен
    """
    # ── 1. Проверка на пустой ответ ──
    try:
        if not raw_response or not isinstance(raw_response, str):
            logger.warning(
                "Empty or invalid response from LLM",
                extra={
                    "request_id": request_id,
                    "stage": "postprocess",
                    "response": raw_response,
                    "response_length": len(raw_response) if raw_response else 0,
                },
            )
            raise ProcessingError("Пустой или некорректный ответ от модели.")
    except ProcessingError:
        raise
    except Exception as exc:
        logger.error(
            "Type check failed",
            exc_info=True,
            extra={
                "request_id": request_id,
                "stage": "postprocess",
                "response": raw_response,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            },
        )
        raise ProcessingError("Ошибка проверки типа ответа.")

    text = raw_response.strip()

    # ── 2. Очистка артефактов ──
    try:
        # Удаляем маркеры типа [tag], [1], [2]
        text = re.sub(r"\[.*?\]\s*", "", text)
        # Удаляем дублирующиеся переносы
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Нормализуем пробелы
        text = re.sub(r"[ \t]+", " ", text)
        text = text.strip()
    except Exception as exc:
        logger.error(
            "Artifact cleaning failed",
            exc_info=True,
            extra={
                "request_id": request_id,
                "stage": "postprocess",
                "response": raw_response,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            },
        )
        # Продолжаем с тем, что есть
        text = raw_response.strip()

    # ── 3. Валидация минимальной длины ──
    try:
        if len(text) < 3:
            logger.warning(
                "Response too short",
                extra={
                    "request_id": request_id,
                    "stage": "postprocess",
                    "response": raw_response,
                    "response_length": len(text),
                },
            )
            raise ProcessingError(
                "Ответ слишком короткий — возможно, генерация прервалась."
            )
    except ProcessingError:
        raise
    except Exception as exc:
        logger.error(
            "Length validation failed",
            exc_info=True,
            extra={
                "request_id": request_id,
                "stage": "postprocess",
                "response": raw_response,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            },
        )
        raise ProcessingError("Ошибка валидации длины ответа.")

    # ── 4. Обрезка по максимальной длине ──
    try:
        max_len = 5000
        if len(text) > max_len:
            logger.warning(
                "Response truncated",
                extra={
                    "request_id": request_id,
                    "stage": "postprocess",
                    "response_length": len(text),
                    "max_length": max_len,
                },
            )
            text = text[:max_len].rsplit(" ", 1)[0] + "..."
    except Exception as exc:
        logger.error(
            "Truncation failed",
            exc_info=True,
            extra={
                "request_id": request_id,
                "stage": "postprocess",
                "response": raw_response,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            },
        )
        # Обрезаем безопасно
        text = text[:5000] + "..."

    # Логирование финального результата
    logger.info(
        "Post-processing completed",
        extra={
            "request_id": request_id,
            "stage": "postprocess",
            "response": raw_response,
            "response_length": len(raw_response),
            "reply": text,
            "reply_length": len(text),
        },
    )

    return text
