import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_baseline(module_file: str):
    """Import a module of the untouched original repo by file path."""
    path = ROOT / "baseline" / "experiments" / module_file
    spec = importlib.util.spec_from_file_location("baseline_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def baseline_confidence():
    return load_baseline("confidence.py")


@pytest.fixture(scope="session")
def baseline_generation():
    return load_baseline("generation.py")


@pytest.fixture(scope="session")
def nli(tmp_path_factory):
    import torch
    from gabrag.signals import NLIScorer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return NLIScorer(device=dev, cache_path=tmp_path_factory.mktemp("nli") / "cache.jsonl")
