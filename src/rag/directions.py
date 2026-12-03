"""패치 변경 줄에 방향·영향·시기 표시 붙이기 (실험 12 서비스 연결)

판정은 미리 해 둔 파일(data/processed/patch_directions.json, src/gpt/label_directions.py)을 읽기만 한다.
파일이 없거나 줄이 없으면 표시 없이 원문만 보여 준다 (예전 답변과 같음).
"""
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "patch_directions.json"
NOTE = "_변경 방향·영향은 숫자 비교 규칙과 MiniGPT가 자동으로 판정한 것이라 틀릴 수 있어요._"


@lru_cache(maxsize=1)
def _table(mtime):
    try:
        return json.loads(PATH.read_text(encoding="utf-8"))["lines"]
    except (OSError, ValueError, KeyError):
        return {}


def get(rec, c):
    try:
        t = _table(PATH.stat().st_mtime)
    except OSError:
        return None
    k = hashlib.sha1(f"{rec['patch']}|{rec['champion']}|{c['text']}".encode("utf-8")).hexdigest()[:16]
    return t.get(k)


def line(rec, c):
    """'- 원문 — **상향** (피해·생존, 초반)'"""
    d = get(rec, c)
    if not d or d["방향"] == "기타":
        return f"- {c['text']}"
    detail = ", ".join(x for x in ("·".join(d["영향"]), d["시기"]) if x)
    return f"- {c['text']} — **{d['방향']}**" + (f" ({detail})" if detail else "")


def summary(rec, changes):
    """'변경 방향: 상향 3 · 하향 1' (판정이 하나도 없으면 빈 문자열)"""
    cnt = Counter((get(rec, c) or {}).get("방향") for c in changes)
    parts = [f"{k} {cnt[k]}" for k in ("상향", "하향", "조정") if cnt[k]]
    return f"변경 방향: {' · '.join(parts)}" if parts else ""
