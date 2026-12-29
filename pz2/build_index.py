"""ПЗ 2: построение индекса эмбеддингов из чанков ПЗ 1."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from core.embeddings import MODEL_NAME, embed_texts


def main(argv=None):
    parser = argparse.ArgumentParser(description="ПЗ 2: индексация чанков")
    parser.add_argument("--chunks", default="out/pz1/chunks.json",
                        help="Путь к chunks.json из ПЗ 1")
    parser.add_argument("--out-dir", default="out/pz2",
                        help="Папка для индекса")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Загрузка чанков
    chunks_path = Path(args.chunks)
    data = json.loads(chunks_path.read_text(encoding="utf-8"))

    # Плоский список чанков + метаданные
    all_chunks: list[str] = []
    meta: list[dict] = []
    for file_name, file_chunks in sorted(data.items()):
        for i, chunk in enumerate(file_chunks):
            if chunk.strip():
                all_chunks.append(chunk)
                meta.append({"file": file_name, "chunk_index": i})

    print(f"Загружено {len(all_chunks)} чанков из {len(data)} файлов")

    # Эмбеддинги
    t0 = time.perf_counter()
    vecs = embed_texts(all_chunks)
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"Эмбеддинги: {vecs.shape}, время: {elapsed} с, "
          f"скорость: {len(all_chunks)/max(elapsed,0.01):.0f} чанков/с")

    # Сохранение
    np.save(out_dir / "vectors.npy", vecs)
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    stats = {
        "model": MODEL_NAME,
        "num_chunks": len(all_chunks),
        "num_files": len(data),
        "dim": vecs.shape[1],
        "dtype": str(vecs.dtype),
        "embedding_time_sec": elapsed,
        "chunks_per_sec": round(len(all_chunks) / max(elapsed, 0.01), 1),
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"💾 Индекс сохранён: {out_dir}")
    print(f"📊 Статистика: {json.dumps(stats, indent=2)}")


if __name__ == "__main__":
    raise SystemExit(main())
