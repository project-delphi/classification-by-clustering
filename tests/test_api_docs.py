"""The API reference page (api/index.qmd) must list every constructor parameter with its real default.

Each estimator has a ``## ClassName`` section whose Parameters entries look like
``**granularity** : float or list of float, default=`1.0` `` and whose signature block contains
``granularity=1.0``. Defaults are written as Python literals (strings in double quotes).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cbc import ClusterStackFeaturizer, StackedClusterClassifier, StackedClusterRegressor

PAGE = Path(__file__).resolve().parents[1] / "api" / "index.qmd"


def literal(value) -> str:
    return f'"{value}"' if isinstance(value, str) else repr(value)


def section(text: str, name: str) -> str:
    """The text of the level-2 section whose heading is ``name``."""
    parts = re.split(r"^## ", text, flags=re.M)
    matches = [p for p in parts if p.split("\n", 1)[0].strip() == name]
    assert len(matches) == 1, f"expected one '## {name}' section in {PAGE.name}"
    return matches[0]


def documented_defaults(sec: str) -> dict[str, str]:
    """``{name: default}`` from Parameters entries ``**name** : ..., default=`value` ``."""
    return {m[1]: m[2] for m in re.finditer(r"^\*\*(\w+)\*\* :.*default=`([^`]+)`", sec, flags=re.M)}


@pytest.mark.parametrize("cls", [StackedClusterClassifier, StackedClusterRegressor, ClusterStackFeaturizer])
def test_page_documents_every_parameter_with_its_default(cls):
    sec = section(PAGE.read_text(), cls.__name__)
    params = cls().get_params()
    documented = documented_defaults(sec)
    assert set(documented) == set(params), f"{cls.__name__}: parameters on the page differ from get_params()"
    for name, value in params.items():
        assert documented[name] == literal(value), f"{cls.__name__}.{name}: page says {documented[name]}"
        assert f"{name}={literal(value)}" in sec, f"{cls.__name__}: signature block lacks {name}={literal(value)}"
