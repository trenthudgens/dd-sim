"""Parser for Darkest Dungeon's `.darkest` text data format.

A `.darkest` file is a list of lines shaped like::

    key: .attr value value .attr2 "quoted value" ...

Each line becomes ``(key, {attr: [values...]})``. Values are converted:
``"85%"`` -> 0.85, numbers -> int/float, ``true``/``false`` -> bool, otherwise str.
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r'"([^"]*)"|(\S+)')
_GLUED = re.compile(r"([%\d])\.(?=[A-Za-z_])")
_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$", re.I)


def convert(tok: str, quoted: bool = False):
    if quoted:
        return tok
    low = tok.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if tok.endswith("%") and _NUM.match(tok[:-1]):
        return float(tok[:-1]) / 100.0
    if _NUM.match(tok):
        f = float(tok)
        return int(f) if f.is_integer() and "." not in tok and "e" not in low else f
    return tok


def _is_attr(tok: str) -> bool:
    return len(tok) > 1 and tok[0] == "." and (tok[1].isalpha() or tok[1] == "_")


def parse_line(line: str):
    line = line.strip()
    if not line or line.startswith("//") or ":" not in line:
        return None
    key, rest = line.split(":", 1)
    key = key.strip()
    if not key or " " in key:
        return None
    attrs: dict[str, list] = {}
    cur = None
    # Game data sometimes glues an attribute onto a value ("-33%.on_hit"); split those.
    rest = _GLUED.sub(r"\1 .", rest)
    for m in _TOKEN.finditer(rest):
        quoted = m.group(1) is not None
        tok = m.group(1) if quoted else m.group(2)
        if not quoted and _is_attr(tok):
            # Some files glue the next key onto a line ("falsedisplay:"); ignore that tail.
            cur = tok[1:]
            attrs.setdefault(cur, [])
            continue
        if cur is None:
            continue
        attrs[cur].append(convert(tok, quoted))
    return key, attrs


def parse_text(text: str):
    out = []
    for raw in text.splitlines():
        # Handle lines where a new "key:" was concatenated without newline.
        parsed = parse_line(raw)
        if parsed:
            out.append(parsed)
    return out


def parse_file(path) -> list[tuple[str, dict]]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return parse_text(fh.read())


def first(attrs: dict, name: str, default=None):
    v = attrs.get(name)
    if not v:
        return default
    return v[0]
