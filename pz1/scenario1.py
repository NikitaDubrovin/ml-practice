"""ПЗ 1, Сценарий 1: парсинг PDF через текст + LLM + эмбеддинги.

Шаги по ТЗ:
1. Загрузка LLM + эмбеддинг (MiniLM используется в ПЗ 2, здесь только LLM)
2. Извлечение текста по страницам → одна строка
3. Быстрая очистка: пробелы, пустые строки, склейка переносов
4. Исправление OCR через промпт
5. Семантический анализ и нарезка на чанки
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

# Добавляем корень проекта в path для импорта core
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.clean import clean_text
from core.ingest import build_passport, extract_pages
from core.llm_client import llm_complete


OCR_FIX_PROMPT = """\
Ты — редактор технического текста. Ниже приведён фрагмент текста, извлечённый из PDF-документа.
В нём могут содержаться ошибки распознавания (OCR): лишние пробелы внутри слов, разорванные слова,
опечатки в цифрах и датах, дублирующиеся символы.

Исправь только явные ошибки распознавания. НЕ меняй смысл, НЕ добавляй факты, НЕ переформулируй.
Если фрагмент уже корректен — верни его без изменений.

Верни ТОЛЬКО исправленный текст, без комментариев и пояснений.

--- НАЧАЛО ФРАГМЕНТА ---
{text}
--- КОНЕЦ ФРАГМЕНТА ---
"""

# Максимальная длина фрагмента для одного LLM-запроса (в символах).
# glm-4.7-flash имеет контекст 128k токенов, но для качества правки
# лучше работать с фрагментами ~2000–4000 символов.
MAX_CHUNK_FOR_LLM = 3000


def split_into_llm_chunks(text: str, max_len: int = MAX_CHUNK_FOR_LLM) -> list[str]:
    """Разбить текст на фрагменты для LLM-правки по границам предложений."""
    if len(text) <= max_len:
        return [text] if text.strip() else []

    # Разбиваем по предложениям (точка/вопросительный/восклицательный + пробел)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        if len(current) + len(sent) + 1 > max_len and current:
            chunks.append(current.strip())
            current = sent
        else:
            current = current + " " + sent if current else sent

    if current.strip():
        chunks.append(current.strip())

    return chunks


def fix_ocr(text: str, model: str = "glm-4.7-flash") -> str:
    """Исправить OCR-ошибки через LLM. Пустой текст возвращает как есть."""
    if not text.strip():
        return text

    fragments = split_into_llm_chunks(text)
    fixed_parts: list[str] = []

    for frag in fragments:
        prompt = OCR_FIX_PROMPT.format(text=frag)
        try:
            result = llm_complete(prompt, model=model, max_tokens=4096)
            fixed_parts.append(result.strip() if result.strip() else frag)
        except Exception as e:
            print(f"  ⚠ LLM ошибка на фрагменте ({len(frag)} симв.): {e}", file=sys.stderr)
            fixed_parts.append(frag)  # fallback: исходный текст

    return " ".join(fixed_parts)


def semantic_chunk(text: str, min_chunk: int = 200, max_chunk: int = 1500) -> list[str]:
    """Нарезка текста на семантические чанки (шаг 5 ТЗ).

    Базовая стратегия: разбиение по абзацам/предложениям с соблюдением
    ограничений min/max. Полноценная семантическая нарезка через MiniLM
    будет в ПЗ 2; здесь — структурная нарезка, достаточная для сценария 1.
    """
    if not text.strip():
        return []

    # Сначала пробуем разбить по двойным переносам (абзацы)
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks: list[str] = []
    buffer = ""

    for para in paragraphs:
        candidate = buffer + "\n\n" + para if buffer else para
        if len(candidate) <= max_chunk:
            buffer = candidate
        else:
            # Сохраняем накопленный буфер
            if buffer:
                chunks.append(buffer)
            # Если параграф сам по себе больше max_chunk — режем по предложениям
            if len(para) > max_chunk:
                sentences = re.split(r'(?<=[.!?])\s+', para)
                buffer = ""
                for sent in sentences:
                    c = buffer + " " + sent if buffer else sent
                    if len(c) > max_chunk and buffer:
                        chunks.append(buffer)
                        buffer = sent
                    else:
                        buffer = c
            else:
                buffer = para

    if buffer.strip():
        chunks.append(buffer.strip())

    # Объединяем слишком короткие чанки с предыдущим
    merged: list[str] = []
    for ch in chunks:
        if merged and len(ch) < min_chunk:
            merged[-1] = merged[-1] + "\n\n" + ch
        else:
            merged.append(ch)

    return merged


def process_pdf(pdf_path: str | Path, model: str = "glm-4.7-flash",
                skip_llm: bool = False) -> dict:
    """Обработать один PDF по сценарию 1. Возвращает результат как dict."""
    pdf_path = Path(pdf_path)
    t0 = time.perf_counter()

    print(f"\n📄 Обработка: {pdf_path.name}")

    # Шаг 1–2: паспорт + извлечение текста
    passport = build_passport(pdf_path)
    pages = extract_pages(pdf_path)
    print(f"   Страниц: {passport.num_pages}, с текстом: {passport.pages_with_text}, "
          f"DPI: {passport.avg_dpi_x:.0f}×{passport.avg_dpi_y:.0f}")

    # Шаг 3: быстрая очистка каждой страницы
    cleaned_pages: list[str] = []
    for page in pages:
        cleaned = clean_text(page.text)
        cleaned_pages.append(cleaned)

    full_cleaned = "\n\n".join(c for c in cleaned_pages if c.strip())
    print(f"   Очищенный текст: {len(full_cleaned)} симв.")

    # Шаг 4: исправление OCR через LLM
    if skip_llm or not full_cleaned.strip():
        fixed_text = full_cleaned
        print("   LLM-правка пропущена (--skip-llm или пустой текст)")
    else:
        print(f"   LLM-правка через {model}...")
        fixed_text = fix_ocr(full_cleaned, model=model)
        print(f"   Исправленный текст: {len(fixed_text)} симв.")

    # Шаг 5: семантическая нарезка
    chunks = semantic_chunk(fixed_text)
    print(f"   Чанков: {len(chunks)}")

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"   Время: {elapsed} с")

    return {
        "file": pdf_path.name,
        "passport": {
            "num_pages": passport.num_pages,
            "pages_with_text": passport.pages_with_text,
            "avg_dpi_x": passport.avg_dpi_x,
            "avg_dpi_y": passport.avg_dpi_y,
        },
        "stats": {
            "raw_chars": sum(len(p.text) for p in pages),
            "cleaned_chars": len(full_cleaned),
            "fixed_chars": len(fixed_text),
            "num_chunks": len(chunks),
            "elapsed_sec": elapsed,
        },
        "chunks": chunks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="ПЗ 1, Сценарий 1: парсинг PDF")
    parser.add_argument("--input", required=True, nargs="+",
                        help="Один или несколько PDF-файлов")
    parser.add_argument("--out-dir", default="out/pz1",
                        help="Папка для результатов")
    parser.add_argument("--model", default="glm-4.7-flash",
                        help="Модель LLM для исправления OCR")
    parser.add_argument("--skip-llm", action="store_true",
                        help="Пропустить LLM-правку (только очистка + нарезка)")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for pdf in args.input:
        result = process_pdf(pdf, model=args.model, skip_llm=args.skip_llm)
        results.append(result)

    # Сохраняем чанки
    chunks_path = out_dir / "chunks.json"
    chunks_data = {r["file"]: r["chunks"] for r in results}
    chunks_path.write_text(
        json.dumps(chunks_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n💾 Чанки сохранены: {chunks_path}")

    # Сохраняем отчёт
    report = {r["file"]: {"passport": r["passport"], "stats": r["stats"]}
              for r in results}
    report_path = out_dir / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"📊 Отчёт сохранён: {report_path}")


if __name__ == "__main__":
    raise SystemExit(main())
