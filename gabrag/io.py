"""Small IO helpers shared by all scripts (UTF-8 everywhere; Windows defaults to cp1252)."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import CONFIG, DATA_DIR


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_np_default)
        f.write("\n")


def _np_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def sha(*parts: Any) -> str:
    """Stable hash of the inputs of an expensive call (cache key)."""
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:24]


def load_rows(dataset: str, n: int) -> list[dict]:
    """First `n` prepared questions, with the original filter (needs passages and gold pids)."""
    rows = []
    with open(DATA_DIR / f"{dataset}.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            rows.append(json.loads(line))
    return [r for r in rows if r["passages"] and r["gold_pids"]]


def build_corpus(rows: list[dict]) -> list[dict]:
    """Pool all unique passages of the given questions into one shared corpus (original logic)."""
    pid2p = {}
    for r in rows:
        for p in r["passages"]:
            pid2p[p["pid"]] = p
    return list(pid2p.values())


def split_questions(qids: list[str], dev_frac: float | None = None,
                    seed: int | None = None) -> tuple[list[str], list[str]]:
    """Deterministic question-level dev/test split (the unit is the question, never the iteration)."""
    dev_frac = CONFIG["dev_frac"] if dev_frac is None else dev_frac
    seed = CONFIG["seed"] if seed is None else seed
    order = sorted(qids)
    random.Random(seed).shuffle(order)
    n_dev = int(round(dev_frac * len(order)))
    return sorted(order[:n_dev]), sorted(order[n_dev:])


def set_seed(seed: int | None = None) -> None:
    seed = CONFIG["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
