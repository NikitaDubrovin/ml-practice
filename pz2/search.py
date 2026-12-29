"""ПЗ 2: поиск по индексу эмбеддингов."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from core.embeddings import embed_texts, search_top_k


def main(argv=None):
    parser = argparse.ArgumentParser(description="ПЗ 2: поиск по чанкам")
    parser.add_argument("--query", required=True, help="Текст запроса")
    parser.add_argument("--index-dir", default="out/pz2",
                        help="Папка с индексом")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Количество результатов")
    args = parser.parse_args(argv)

    index_dir = Path(args.index_dir)
    vecs = np.load(index_dir / "vectors.npy")
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))

    query_vec = embed_texts([args.query])[0]
    results = search_top_k(query_vec, vecs, k=args.top_k)

    print(f"\n🔍 Запрос: {args.query!r}")
    print(f"   Найдено {len(results)} результатов:\n")
    for rank, (idx, score) in enumerate(results, 1):
        m = meta[idx]
        print(f"  {rank}. [{m['file']}, чанк {m['chunk_index']}] "
              f"score={score:.4f}")

    # Сохраняем результаты
    output = {
        "query": args.query,
        "results": [
            {"rank": r + 1, "file": meta[idx]["file"],
             "chunk_index": meta[idx]["chunk_index"], "score": round(score, 4)}
            for r, (idx, score) in enumerate(results)
        ],
    }
    out_path = index_dir / "search_results.json"
    out_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n💾 Результаты: {out_path}")


if __name__ == "__main__":
    raise SystemExit(main())
