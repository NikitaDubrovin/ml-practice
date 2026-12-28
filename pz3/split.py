#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ПЗ 3: разбиение размеченного датасета на train / val / test.

Единица разбиения — выезд (unit). Если одно изображение встречается в разных
выездах, такие выезды склеиваются в одну группу (иначе была бы утечка по image).
Отчёт детерминирован: без временных меток и длительностей.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd

SPLITS = ("train", "val", "test")
REQUIRED_COLUMNS = ("image_sha256", "file", "job", "unit", "visit_date", "crop", "kind", "class")


class Infeasible(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_groups(df: pd.DataFrame):
    """unit -> ключ группы; выезды с общими изображениями склеиваются."""
    parent = {u: u for u in sorted(df["unit"].unique())}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if rb < ra:
            ra, rb = rb, ra
        parent[rb] = ra

    pairs = df[["image_sha256", "unit"]].drop_duplicates()
    for _, sub in pairs.groupby("image_sha256", sort=True):
        us = sorted(sub["unit"].tolist())
        for u in us[1:]:
            union(us[0], u)

    unit2group = {u: find(u) for u in sorted(parent)}
    merged = {}
    for u, g in unit2group.items():
        merged.setdefault(g, []).append(u)
    return unit2group, {g: us for g, us in sorted(merged.items()) if len(us) > 1}


def prepare(df: pd.DataFrame) -> dict:
    unit2group, merged = build_groups(df)
    g = df["unit"].map(unit2group)
    tmp = pd.DataFrame({"group": g, "image": df["image_sha256"],
                        "crop": df["crop"], "cls": df["class"]})

    sizes = {k: int(v) for k, v in g.value_counts().items()}
    images = {k: int(v) for k, v in
              tmp[["group", "image"]].drop_duplicates().groupby("group").size().items()}

    gc = tmp[["group", "crop"]].drop_duplicates()
    gk = tmp[["group", "cls"]].drop_duplicates()

    crops_by_group, groups_of_crop = {}, {}
    for row in gc.itertuples(index=False):
        crops_by_group.setdefault(row.group, set()).add(row.crop)
        groups_of_crop.setdefault(row.crop, set()).add(row.group)

    classes_by_group, groups_of_class = {}, {}
    for row in gk.itertuples(index=False):
        classes_by_group.setdefault(row.group, set()).add(row.cls)
        groups_of_class.setdefault(row.cls, set()).add(row.group)

    return dict(unit2group=unit2group, merged=merged, sizes=sizes, images=images,
                crops_by_group={k: tuple(sorted(v)) for k, v in sorted(crops_by_group.items())},
                classes_by_group=classes_by_group,
                groups_of_crop={k: sorted(v) for k, v in sorted(groups_of_crop.items())},
                groups_of_class={k: sorted(v) for k, v in sorted(groups_of_class.items())})


def solve(d: dict, ratios: dict, tol_pp: float, seed: int):
    sizes = d["sizes"]
    crops = d["crops_by_group"]
    total = sum(sizes.values())
    target = {s: ratios[s] * total for s in SPLITS}
    cap = {s: (ratios[s] + tol_pp / 100.0) * total for s in SPLITS}
    required = sorted(c for c, gs in d["groups_of_crop"].items() if len(gs) >= 3)
    req = set(required)

    rng = random.Random(seed)
    order = sorted(sizes, key=lambda k: (-sizes[k], k))
    assign, forced = {}, {}
    cur = {s: 0 for s in SPLITS}
    cov = {(c, s): 0 for c in required for s in SPLITS}

    def place(k, s):
        assign[k] = s
        cur[s] += sizes[k]
        for c in crops[k]:
            if c in req:
                cov[(c, s)] += 1

    def move(k, s):
        old = assign[k]
        if old == s:
            return
        cur[old] -= sizes[k]
        cur[s] += sizes[k]
        assign[k] = s
        for c in crops[k]:
            if c in req:
                cov[(c, old)] -= 1
                cov[(c, s)] += 1

    # 1) выезды, которые физически влезают только в одну выборку
    for k in order:
        allowed = [s for s in SPLITS if sizes[k] <= cap[s] + 1e-9]
        if not allowed:
            raise Infeasible(f"выезд {k} ({sizes[k]} объектов) больше любой допустимой доли")
        if len(allowed) == 1:
            place(k, allowed[0])
            forced[k] = "oversize"

    # 2) культуры, у которых осталось ровно два свободных выезда — разводим жёстко
    for c in required:
        avail = [k for k in d["groups_of_crop"][c] if k not in assign]
        if len(avail) != 2:
            continue
        a, b = sorted(avail, key=lambda k: (-sizes[k], k))
        first, second = ("val", "test") if ratios["val"] >= ratios["test"] else ("test", "val")
        if cur[first] + sizes[a] <= cap[first] and cur[second] + sizes[b] <= cap[second]:
            place(a, first)
            place(b, second)
            forced[a] = forced[b] = "coverage"

    # 3) жадность по дефициту, покрытие — как тай-брейк
    for k in order:
        if k in assign:
            continue
        best, best_key = None, None
        for i, s in enumerate(SPLITS):
            if cur[s] + sizes[k] > cap[s] + 1e-9:
                continue
            gain = sum(1 for c in crops[k]
                       if c in req and s in ("val", "test") and cov[(c, s)] == 0)
            key = (target[s] - cur[s], gain, -i)
            if best_key is None or key > best_key:
                best, best_key = s, key
        if best is None:
            best = min(SPLITS, key=lambda s: cur[s] - target[s])
        place(k, best)

    # 4) локальный поиск: переносы и обмены
    def uncovered():
        return sum(1 for c in required if cov[(c, "val")] == 0 or cov[(c, "test")] == 0)

    def cost():
        c = 0.0
        for s in SPLITS:
            dev = 100.0 * cur[s] / total - 100.0 * ratios[s]
            c += dev * dev + 1000.0 * max(0.0, abs(dev) - tol_pp)
        return c + 500.0 * uncovered()

    base = cost()
    for _ in range(30):
        improved = False
        keys = order[:]
        rng.shuffle(keys)
        for k in keys:
            if k in forced:
                continue
            for s in SPLITS:
                if s == assign[k] or cur[s] + sizes[k] > cap[s] + 1e-9:
                    continue
                old = assign[k]
                move(k, s)
                c = cost()
                if c < base - 1e-9:
                    base, improved = c, True
                else:
                    move(k, old)
        pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]
                 if assign[a] != assign[b] and a not in forced and b not in forced]
        rng.shuffle(pairs)
        for a, b in pairs:
            sa, sb = assign[a], assign[b]
            if cur[sa] - sizes[a] + sizes[b] > cap[sa] + 1e-9:
                continue
            if cur[sb] - sizes[b] + sizes[a] > cap[sb] + 1e-9:
                continue
            move(a, sb)
            move(b, sa)
            c = cost()
            if c < base - 1e-9:
                base, improved = c, True
            else:
                move(a, sa)
                move(b, sb)
        if not improved:
            break

    return assign, required


def build_report(df, d, assign, split_series, required, ratios, tol_pp, seed, manifest):
    total = len(df)
    splits = {}
    for s in SPLITS:
        mask = split_series == s
        share = 100.0 * int(mask.sum()) / total
        splits[s] = {
            "objects": int(mask.sum()),
            "images": int(df.loc[mask, "image_sha256"].nunique()),
            "units": int(df.loc[mask, "unit"].nunique()),
            "object_share_pct": round(share, 4),
            "target_pct": round(100.0 * ratios[s], 4),
            "deviation_pp": round(share - 100.0 * ratios[s], 4),
        }

    img_leak = int(pd.DataFrame({"i": df["image_sha256"], "s": split_series})
                   .drop_duplicates().groupby("i").size().max())
    unit_leak = int(pd.DataFrame({"u": df["unit"], "s": split_series})
                    .drop_duplicates().groupby("u").size().max())

    present = {c: {assign[g] for g in gs} for c, gs in d["groups_of_crop"].items()}
    uncovered_crops = [c for c in required if not {"val", "test"} <= present[c]]

    uncovered_classes = []
    for cls, gs in sorted(d["groups_of_class"].items()):
        p = {assign[g] for g in gs}
        if p == set(SPLITS):
            continue
        n = len(gs)
        if n < 3:
            reason = (f"класс встречается в {n} выезде(ах) (<3): размещение во всех трёх "
                      f"выборках невозможно без утечки по unit")
        elif p == {"train"}:
            reason = ("все выезды класса попали в train: крупные выезды закреплены за train "
                      "из-за допуска по долям, перенос остальных нарушает баланс")
        else:
            reason = f"не удалось разместить во всех трёх выборках при допуске ±{tol_pp} п.п."
        uncovered_classes.append({"class": cls, "units": n,
                                  "splits": sorted(p), "reason": reason})

    checks = {
        "objects_total_preserved": sum(v["objects"] for v in splits.values()) == total,
        "no_image_leakage": img_leak == 1,
        "no_unit_leakage": unit_leak == 1,
        "shares_within_tolerance": all(abs(v["deviation_pp"]) <= tol_pp + 1e-9
                                       for v in splits.values()),
        "required_crops_covered": not uncovered_crops,
    }

    return {
        "schema_version": "1.0",
        "input": {"file": manifest.name, "sha256": sha256_file(manifest), "rows": total,
                  "images": int(df["image_sha256"].nunique()),
                  "units": int(df["unit"].nunique()),
                  "groups": len(d["sizes"]),
                  "merged_units": d["merged"]},
        "params": {"seed": seed, "ratios": {s: ratios[s] for s in SPLITS},
                   "tolerance_pp": tol_pp},
        "algorithm": ("group-by-unit (+склейка выездов с общими изображениями) → "
                      "принудительное размещение крупных выездов → жёсткое разведение "
                      "дефицитных культур → жадность по дефициту → локальный поиск "
                      "(переносы и обмены)"),
        "splits": splits,
        "checks": checks,
        "coverage": {
            "required_crops_total": len(required),
            "required_crops_covered": len(required) - len(uncovered_crops),
            "uncovered_crops": uncovered_crops,
            "crops_below_three_units": [
                {"crop": c, "units": len(gs)}
                for c, gs in sorted(d["groups_of_crop"].items()) if len(gs) < 3],
            "uncovered_classes_total": len(uncovered_classes),
            "uncovered_classes": uncovered_classes,
        },
        "environment": {"python": sys.version.split()[0], "pandas": pd.__version__},
    }


def run(manifest, out_dir, seed=42, ratios=(0.7, 0.15, 0.15), tol_pp=3.0):
    manifest, out = Path(manifest), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ratios = dict(zip(SPLITS, map(float, ratios)))
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise SystemExit("доли должны давать в сумме 1.0")

    df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"в манифесте нет колонок: {missing}")
    if df.empty:
        raise SystemExit("манифест пуст")

    d = prepare(df)
    assign, required = solve(d, ratios, tol_pp, seed)
    split_series = df["unit"].map(d["unit2group"]).map(assign)

    for s in SPLITS:
        df[split_series == s].to_csv(out / f"{s}.csv", index=False)

    report = build_report(df, d, assign, split_series, required, ratios, tol_pp, seed, manifest)
    (out / "split_report.json").write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="Разбиение датасета на train/val/test (ПЗ 3)")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15),
                   metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--tolerance", type=float, default=3.0, help="допуск в п.п.")
    a = p.parse_args(argv)

    t0 = time.perf_counter()
    rep = run(a.manifest, a.out_dir, a.seed, a.ratios, a.tolerance)
    for s in SPLITS:
        v = rep["splits"][s]
        print(f"{s:5s}: {v['objects']:7d} объектов ({v['object_share_pct']:.2f}%, "
              f"{v['deviation_pp']:+.2f} п.п.), {v['images']} изображений, {v['units']} выездов")
    print("проверки:", rep["checks"])
    print("культур с >=3 выездами покрыто:",
          rep["coverage"]["required_crops_covered"], "/", rep["coverage"]["required_crops_total"])
    print("классов не во всех трёх выборках:", rep["coverage"]["uncovered_classes_total"])
    print(f"время: {time.perf_counter() - t0:.1f} c")
    return 0 if all(rep["checks"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())