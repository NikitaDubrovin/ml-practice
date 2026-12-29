"""Извлечение текста и метаданных из PDF через PyMuPDF (fitz).

Реализует шаги 1–2 сценария 1 ПЗ 1:
- открытие PDF
- проход по страницам
- сбор текста в одну строку на страницу
- вычисление DPI
- определение наличия текстового слоя
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz  # PyMuPDF  # PyMuPDF


@dataclass(frozen=True)
class PageData:
    """Данные одной страницы PDF."""
    page_number: int       # нумерация с 1
    text: str              # сырой текст страницы (одна строка)
    has_text_layer: bool   # есть ли нетривиальный текстовый слой
    dpi_x: float           # горизонтальное разрешение
    dpi_y: float           # вертикальное разрешение
    width_pt: float        # ширина в пунктах (1 pt = 1/72 inch)
    height_pt: float       # высота в пунктах


@dataclass(frozen=True)
class DocumentPassport:
    """Паспорт документа (шаг 1 сценария 2, используется и в сценарии 1)."""
    file_name: str
    num_pages: int
    has_text_layer: bool          # хотя бы одна страница имеет текст
    pages_with_text: int          # сколько страниц имеют текст
    avg_dpi_x: float
    avg_dpi_y: float
    page_sizes: list[tuple[float, float]]  # (width_pt, height_pt) для каждой страницы


def extract_pages(pdf_path: str | Path) -> list[PageData]:
    """Извлечь данные всех страниц PDF.

    Возвращает список PageData в порядке страниц.
    Текст на каждой странице собирается в одну строку (переносы заменяются пробелами).
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF не найден: {pdf_path}")

    doc = fitz.open(str(pdf_path))
    pages: list[PageData] = []

    for i, page in enumerate(doc, start=1):
        # Сырой текст страницы; переносы строк заменяем на пробелы → одна строка
        raw_text = page.get_text("text")
        one_line = " ".join(raw_text.split())

        # Определяем наличие текстового слоя: >20 значимых символов после очистки
        has_text = len(one_line.strip()) > 20

        # DPI из метаданных страницы
        mb = page.mediabox_size
        dpi_x = page.rect.width / (mb.x / 72.0) if mb.x > 0 else 72.0
        dpi_y = page.rect.height / (mb.y / 72.0) if mb.y > 0 else 72.0
        
        # Fallback: если DPI выглядит нереалистично, берём 72
        if dpi_x < 36 or dpi_x > 1200:
            dpi_x = 72.0
        if dpi_y < 36 or dpi_y > 1200:
            dpi_y = 72.0

        pages.append(PageData(
            page_number=i,
            text=one_line,
            has_text_layer=has_text,
            dpi_x=round(dpi_x, 2),
            dpi_y=round(dpi_y, 2),
            width_pt=round(page.rect.width, 2),
            height_pt=round(page.rect.height, 2),
        ))

    doc.close()
    return pages


def build_passport(pdf_path: str | Path) -> DocumentPassport:
    """Построить паспорт документа из PDF."""
    pages = extract_pages(pdf_path)
    if not pages:
        raise ValueError(f"PDF пуст: {pdf_path}")

    pages_with_text = sum(1 for p in pages if p.has_text_layer)
    avg_dpi_x = sum(p.dpi_x for p in pages) / len(pages)
    avg_dpi_y = sum(p.dpi_y for p in pages) / len(pages)
    page_sizes = [(p.width_pt, p.height_pt) for p in pages]

    return DocumentPassport(
        file_name=Path(pdf_path).name,
        num_pages=len(pages),
        has_text_layer=pages_with_text > 0,
        pages_with_text=pages_with_text,
        avg_dpi_x=round(avg_dpi_x, 2),
        avg_dpi_y=round(avg_dpi_y, 2),
        page_sizes=page_sizes,
    )
