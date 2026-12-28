"""Клиент LLM Z.ai с дисковым кэшем для воспроизводимости и экономии лимитов."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import openai


def _get_api_key() -> str:
    key = os.environ.get("ZAI_API_KEY")
    if not key:
        env_path = Path(".env")
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("ZAI_API_KEY="):
                    key = line.split("=", 1)[1].strip()
                    break
    if not key:
        raise RuntimeError(
            "ZAI_API_KEY не найден. Установите переменную окружения или создайте .env"
        )
    return key


def _cache_path(prompt: str, model: str, cache_dir: Path) -> Path:
    h = hashlib.sha256(f"{model}::{prompt}".encode("utf-8")).hexdigest()[:32]
    return cache_dir / f"{h}.json"


def llm_complete(
    prompt: str,
    model: str = "glm-4.7-flash",
    max_tokens: int = 2048,
    temperature: float = 0.0,
    cache_dir: str | Path | None = None,
) -> str:
    """Вызов LLM с кэшированием на диск.

    При повторном вызове с теми же model+prompt возвращает закэшированный ответ
    без обращения к API. Кэш детерминирован (хеш от модели и промпта).
    """
    if cache_dir is None:
        cache_dir = Path(os.environ.get("LLM_CACHE_DIR", "out/.llm_cache"))
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cp = _cache_path(prompt, model, cache_dir)
    if cp.exists():
        return json.loads(cp.read_text(encoding="utf-8"))["response"]

    client = openai.OpenAI(
        base_url="https://api.z.ai/api/paas/v4",
        api_key=_get_api_key(),
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    text = resp.choices[0].message.content or ""

    cp.write_text(
        json.dumps({"model": model, "prompt": prompt, "response": text},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return text
