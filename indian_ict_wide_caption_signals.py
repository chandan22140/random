"""Replay catalog with causal, source-traced caption revisions."""

import hashlib
import importlib
import json
from pathlib import Path

import numpy as np

import indian_ict_wide_book_models as books
import indian_ict_wide_signals as base


FAMILIES = {slug: dict(info) for slug, info in (base.FAMILIES | books.FAMILIES).items()}
PATCHES = {}
MINUTE_EXECUTION = {}
BRANCHES = ("blocks", "structure", "sessions", "models")
EVIDENCE = {}
_revision = hashlib.sha256()
for _file in (__file__, base.__file__, books.__file__, Path(__file__).with_name("indian_joint_engine.py")):
    _revision.update(Path(_file).read_bytes())
for _branch in BRANCHES:
    _module = importlib.import_module(f"indian_ict_caption_{_branch}")
    _revision.update(Path(_module.__file__).read_bytes())
    _evidence_path = Path(__file__).with_name("experiments") / f"ict_caption_{_branch}.json"
    _evidence_text = _evidence_path.read_text(encoding="utf-8-sig")
    _revision.update(_evidence_text.encode("utf-8"))
    EVIDENCE[_branch] = json.loads(_evidence_text)
    MINUTE_EXECUTION.update(getattr(_module, "MINUTE_EXECUTION", {}))
    _rules = {row["slug"]: row for row in EVIDENCE[_branch]["strategies"]}
    for _slug, _strategy in _module.PATCHES.items():
        if _slug not in FAMILIES or _slug in PATCHES or not callable(_strategy):
            raise ValueError(f"Invalid or duplicate caption patch: {_slug}")
        if FAMILIES[_slug]["status"] == "blocked":
            raise ValueError(f"Blocked canonical setup requires its own executable proxy slug: {_slug}")
        PATCHES[_slug] = _strategy
        if _slug in _rules:
            _rule = _rules[_slug]
            FAMILIES[_slug]["definition"] = _rule.get("change") or FAMILIES[_slug]["definition"]
        for _field in ("styles", "timeframes"):
            _overrides = getattr(_module, _field.upper(), {})
            if _slug in _overrides:
                FAMILIES[_slug][_field] = tuple(_overrides[_slug])

SIGNAL_REVISION = _revision.hexdigest()
catalog_files = books.catalog_files
build_features = books.build_features


def strategy_plan(slug, features, profile=0):
    """Return the existing signal API plus an optional absolute target grid."""
    if slug not in PATCHES:
        original = books if slug in books.FAMILIES else base
        return (*original.strategy_signal(slug, features, profile), None)

    side, entry, stop, policy, target = PATCHES[slug](features, profile)
    side, entry, stop, policy = base._finalize_signal(side, entry, stop, features, policy)
    if target is not None:
        target = np.asarray(target, dtype=np.float32)
        if target.shape != side.shape:
            raise ValueError(f"Caption target shape {target.shape} differs from signal {side.shape} for {slug}")
    return side, entry, stop, policy, target


def strategy_signal(slug, features, profile=0):
    """Keep feature and setup diagnostics compatible with the legacy API."""
    return strategy_plan(slug, features, profile)[:4]
