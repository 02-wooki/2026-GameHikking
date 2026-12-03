"""실험 12 비교 기준선: 패치 변경 줄의 방향(상향/하향/조정/기타)을 숫자 비교 규칙으로 판정
※ 서비스에는 쓰지 않는다 (사용자 결정 11/30: 숫자 줄도 문맥 — 피해량은 늘면 상향, 재사용 대기시간·소모량은 줄면 상향,
  계수·조건·대상이 바뀐 줄 — 을 보고 판단해야 하므로 모든 줄을 학습된 MiniGPT가 판정). '규칙으로는 어디까지 되나'를 보여 주는 용도

한 줄 = patch_notes.jsonl의 changes 원소 {slot, skill, field, before, after, text}
규칙:
  - 버그 수정·시각/음향 효과·표시만 바뀜 -> 기타
  - before/after의 숫자를 순서대로 맞대어 비교. 모두 같은 쪽으로 움직이면 그 쪽, 섞이면 조정
  - '낮을수록 좋은' 칸(재사용 대기시간·소모량·시전 시간 등)은 뒤집는다
  - 숫자가 없거나 개수가 안 맞으면 판정 못 함(None) -> 선생님 LLM·MiniGPT가 맡을 줄
반환: (방향 또는 None, 이유)

실행: python3 src/gpt/experiments/direction_rule.py   (전체 줄 판정 분포)
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LABELS = ["상향", "하향", "조정", "기타"]
LOWER_BETTER = re.compile(r"재사용 대기시간|쿨|소모|시전 시간|사용 시간|준비 시간|충전 시간|지연|대기 시간|딜레이|"
                          r"고정 시간|정신 집중 시간|잠금|부활 대기")
AMBIGUOUS_FIELD = re.compile(r"감소|대상 피해량 계수|받는 피해|최소 사거리")     # '피해 50% 감소' 같이 누구 기준인지 애매
NO_POWER = re.compile(r"버그 수정|시각 효과|음향 효과|애니메이션|아이콘|툴팁|표시|HUD|설명|모델|스킨|대사")
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def nums(s):
    return [float(x) for x in NUM.findall(re.sub(r"(?<=\d),(?=\d{3})", "", s or ""))]


def rule_direction(c):
    field, before, after, text = c.get("field") or "", c.get("before"), c.get("after"), c.get("text") or ""
    if NO_POWER.search(field) or (not before and NO_POWER.search(text[:40])):
        return "기타", "성능과 무관한 변경 단어"
    if before is None or after is None:
        return None, "숫자 전후 없음"
    a, b = nums(before), nums(after)
    if not a or not b:
        return None, "숫자 없음"
    if len(a) != len(b):
        return None, f"숫자 개수 다름 ({len(a)} vs {len(b)})"
    ups = sum(y > x for x, y in zip(a, b))
    downs = sum(y < x for x, y in zip(a, b))
    if not ups and not downs:
        return "기타", "숫자 같음"
    if ups and downs:
        return "조정", "일부 오르고 일부 내림"
    if AMBIGUOUS_FIELD.search(field):
        return None, "칸 이름이 애매"
    good_up = not LOWER_BETTER.search(field)
    return ("상향" if (ups > 0) == good_up else "하향"), ("높을수록 좋음" if good_up else "낮을수록 좋음")


def num_hint(c):
    """앞뒤 숫자를 같은 자리끼리 센 요약 (방향은 말하지 않음: 어느 쪽이 좋은지는 선생님이 칸의 뜻을 보고 판단)
    시범 30줄·pilot2에서 레벨별로 오르고 내림이 섞인 줄(니코 W, 클레드 R)을 한쪽으로 판정하던 문제 보강.
    MiniGPT 학생에게도 같은 요약을 입력으로 넣는다 (서비스에서도 코드로 똑같이 만들 수 있음)"""
    if not c or c.get("before") is None or c.get("after") is None:
        return ""
    a, b = nums(c["before"]), nums(c["after"])
    if not a or not b:
        return ""
    if len(a) != len(b):
        return f"숫자: 앞 {len(a)}개·뒤 {len(b)}개라 자리끼리 비교 못 함"
    up = sum(y > x for x, y in zip(a, b))
    down = sum(y < x for x, y in zip(a, b))
    return f"숫자(같은 자리끼리): 늘어남 {up} · 줄어듦 {down} · 같음 {len(a) - up - down}"


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(ROOT / "data" / "processed" / "patch_notes.jsonl", encoding="utf-8")]
    lines = [c for r in rows for c in r["changes"]]
    got = Counter(rule_direction(c)[0] for c in lines)
    print(f"변경 줄 {len(lines)}개 -> 규칙 판정:", {k or "판정 못 함": v for k, v in got.most_common()})
    why = Counter(rule_direction(c)[1] for c in lines if rule_direction(c)[0] is None)
    print("판정 못 한 이유:", dict(why.most_common()))
