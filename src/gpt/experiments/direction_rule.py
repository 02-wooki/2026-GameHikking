"""실험 12 비교 기준선: 패치 변경 줄의 방향(상향/하향/조정/기타)을 숫자 비교 규칙으로 판정
※ 서비스 (사용자 결정 12/3): 규칙 v2가 판정하는 줄은 규칙, 못 하는 줄은 MiniGPT (src/gpt/label_directions.py).
  처음(11/30)에는 모든 줄을 MiniGPT로 하려 했으나, 정답 150줄에서 규칙 v2 + MiniGPT 88.7%(뒤바꿈 2) > MiniGPT 혼자 85.3%(뒤바꿈 6)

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
                          r"고정 시간|정신 집중 시간|잠금|부활 대기|대기시간|프레임|도달 시간|^마나$|^기력$")
AMBIGUOUS_FIELD = re.compile(r"감소|대상 피해량 계수|받는 피해|최소 사거리")     # '피해 50% 감소' 같이 누구 기준인지 애매
NO_POWER = re.compile(r"버그 수정|시각 효과|음향 효과|애니메이션|아이콘|툴팁|표시|HUD|설명|모델|스킨|대사")
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def nums(s):
    return [float(x) for x in NUM.findall(re.sub(r"(?<=\d),(?=\d{3})", "", s or ""))]


def rule_direction(c):
    """v2 (12/3): v1이 판정한 줄은 그대로 두고, v1이 못 한 줄 일부만 더 판정한다.
    학습 구간에서 v1이 못 한 1,005줄을 이유별로 보고 설계 (정답 150줄은 보지 않음):
      - 버그 수정·'(참고: 전과 동일)'로 끝나는 값 안내·추천 아이템/상점 안내 줄(앞뒤 없음) -> 기타
      - 낮을수록 좋은 칸에 '대기시간'·'프레임'·'도달 시간'·칸 이름이 '마나'뿐인 줄 추가 (v1 판정 줄에도 적용)
      - 숫자 개수가 다른 줄: 괄호 밖 본문과 괄호 안 계수를 따로 맞대고, 한쪽이 값 1개면 레벨별 값 모두와 비교
        (120초 ⇒ 120/100/80초 = 모두 같거나 줄어듦). 새로 붙은 계수(+주문력의 X%)는 오름, 빠진 계수는 내림
      - 뜻이 분명한 '감소' 칸(방어력·마법 저항력 감소, 받는 피해량 감소, 재사용 대기시간 감소·반환)과
        몬스터/미니언 대상 피해량 계수는 높을수록 좋음"""
    d, why = rule_direction_v1(c)
    if d is not None:
        return d, why
    field, before, after, text = c.get("field") or "", c.get("before"), c.get("after"), c.get("text") or ""
    if before is None and NO_POWER_TEXT.search(text):
        return "기타", "버그 수정·전과 동일·상점 안내"
    if why == "칸 이름이 애매" and CLEAR_HIGHER.search(field):
        a, b = nums(before), nums(after)
        ups, downs = sum(y > x for x, y in zip(a, b)), sum(y < x for x, y in zip(a, b))
        return ("조정" if ups and downs else "상향" if ups else "하향"), "높을수록 좋은 감소·대상 계수 칸"
    if why.startswith("숫자 개수 다름"):
        cmp = structured_compare(before, after)
        if cmp is None:
            return None, why
        ups, downs = cmp
        if not ups and not downs:
            return None, why                   # 바뀐 건 괄호 속 레벨 구간 등 -> 판정 안 함
        if ups and downs:
            return "조정", "일부 오르고 일부 내림 (v2)"
        if AMBIGUOUS_FIELD.search(field) and not CLEAR_HIGHER.search(field):
            return None, "칸 이름이 애매"
        good_up = higher_is_better(field, text)
        return ("상향" if (ups > 0) == good_up else "하향"), "레벨별 값·계수 맞대기 (v2)"
    return None, why


def higher_is_better(field, text):
    if field in ("마나", "기력") and "기본 능력치" in text.split(":")[0]:
        return True                                   # 기본 능력치의 마나 = 최대 마나 (스킬의 '마나'는 소모량)
    return bool(CLEAR_HIGHER.search(field)) or not LOWER_BETTER.search(field)


CLEAR_HIGHER = re.compile(r"(몬스터|미니언) 대상 피해량 계수|(방어력|마법 저항력) 감소|받는 피해량 감소|재사용 대기시간 (감소|반환)")
NO_POWER_TEXT = re.compile(r"버그를? 수정|^[^:]*: [^:(]*: [^(]*\(참고: 전과 동일\)$|추천 아이템|아이템 상점|기본 상점")
SEQ = re.compile(r"-?\d+(?:\.\d+)?(?:\s*[/~]\s*-?\d+(?:\.\d+)?)*")
PAREN = re.compile(r"\(([^()]*)\)")


def _seq_nums(s):
    return [float(x) for x in NUM.findall(s)]


def _skel(s):
    return re.sub(r"\s+", "", SEQ.sub("#", s))


def _cmp_seqs(sa, sb):
    """같은 모양 문장의 숫자 묶음끼리 비교 -> (오름, 내림) 또는 None. 한쪽이 1개면 다른 쪽 모든 값과 비교"""
    ups = downs = 0
    for x, y in zip(SEQ.findall(sa), SEQ.findall(sb)):
        a, b = _seq_nums(x), _seq_nums(y)
        if len(a) == 1 and len(b) > 1:
            a = a * len(b)
        elif len(b) == 1 and len(a) > 1:
            b = b * len(a)
        if len(a) != len(b):
            return None
        ups += any(q > p for p, q in zip(a, b))
        downs += any(q < p for p, q in zip(a, b))
    return ups, downs


def structured_compare(before, after):
    clean = lambda s: re.sub(r"(?<=\d),(?=\d{3})", "", s or "")
    before, after = clean(before), clean(after)
    main_b, main_a = PAREN.sub(" ", before), PAREN.sub(" ", after)
    if _skel(main_b) != _skel(main_a):
        return None
    r = _cmp_seqs(main_b, main_a)
    if r is None:
        return None
    ups, downs = r

    def parens(s):
        out = {}
        for p in PAREN.findall(s):
            p = p.strip()
            if not re.search(r"\d", p) or re.search(r"참고|레벨|모든 스킬", p):
                continue
            out.setdefault(_skel(p), p)
        return out
    pb, pa = parens(before), parens(after)
    for k in pb.keys() | pa.keys():
        if k in pb and k in pa:
            r = _cmp_seqs(pb[k], pa[k])
            if r is None:
                return None
            ups, downs = ups + r[0], downs + r[1]
        elif (pa.get(k) or pb.get(k)).startswith("+"):
            ups, downs = ups + (k in pa), downs + (k in pb)
        else:
            return None
    return ups, downs


def rule_direction_v1(c):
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
    good_up = higher_is_better(field, text)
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


# ---------------- 영향·시기 규칙 (12/3) ----------------
# 칸 이름과 숫자 모양만 보고 정한다. 근거는 라벨러 화면의 설명(ASPECT_HELP·TIMINGS)과 학습 구간 줄 — 정답 150줄은 보지 않음.
# 못 정하면 None -> 선생님/MiniGPT 값을 쓴다.
ASPECT_KW = [
    ("군중 제어", r"둔화|기절|속박|띄워|공중|공포|도발|침묵|매혹|끌어|밀어|넉백|수면|변이|제압|무력화"),
    ("유지력", r"회복|재생|흡혈|생명력 흡수|^기본 마나$|^마나 증가량$"),
    ("생존", r"체력|방어력|마법 저항력|보호막|받는 피해|피해 감소|강인함"),
    ("기동성", r"이동 속도|돌진|도약|대시|순간이동|점멸"),
    ("사거리", r"사거리"),
    ("운용", r"재사용 대기시간|소모량|^마나$|^기력$|충전|중첩 유지"),
    ("피해", r"피해|공격력|주문력 계수|계수|치명타|공격 속도"),
]


def aspect_rule(c):
    """칸 이름의 낱말로 영향 1~2개. 회복·재생 칸의 '체력'은 생존이 아니라 유지력"""
    f = c.get("field") or ""
    if not f or f in ("신규", "[신규]", "변경", "작동 체계"):
        return None
    hit = [a for a, kw in ASPECT_KW if re.search(kw, f)]
    if "유지력" in hit and "생존" in hit:
        hit.remove("생존")
    if "피해" in hit and any(a in hit for a in ("생존", "유지력")) and re.search(r"받는 피해|피해 감소|피해량의 .*회복", f):
        hit.remove("피해")
    return hit[:2] or None


def timing_rule(c):
    """기본 능력치: 기본값 -> 초반, 레벨당 증가량 -> 후반.
    스킬·레벨별 값: 1레벨 값만 바뀌면(끝 값 같음) 초반, 끝 값만 바뀌면 후반, 둘 다면 바뀐 비율이 3배 이상 큰 쪽, 비슷하면 전 구간.
    값 하나짜리 계수 변경 -> 전 구간. 그 밖은 None"""
    f, text = c.get("field") or "", c.get("text") or ""
    if "기본 능력치" in text.split(":")[0]:
        if re.search(r"증가량|성장", f):
            return "후반"
        if re.match(r"기본 |^(체력|마나|방어력|마법 저항력|공격력|이동 속도|사거리|체력 재생|마나 재생)$", f):
            return "초반"
    if c.get("before") is None or c.get("after") is None:
        return None
    clean = lambda s: PAREN.sub(" ", re.sub(r"(?<=\d),(?=\d{3})", "", s))
    for x, y in zip(SEQ.findall(clean(c["before"])), SEQ.findall(clean(c["after"]))):
        a, b = _seq_nums(x), _seq_nums(y)
        if len(a) == 1 and len(b) > 1:
            a = a * len(b)
        elif len(b) == 1 and len(a) > 1:
            b = b * len(a)
        if len(a) != len(b) or len(a) < 2:
            continue
        rel = [abs(q - p) / max(abs(p), 1e-9) for p, q in zip(a, b)]
        if not any(rel):
            continue
        first, last = rel[0], rel[-1]                  # 1레벨(낮은 스킬 레벨) 쪽과 최고 레벨 쪽의 바뀐 비율
        if first and not last:
            return "초반"
        if last and not first:
            return "후반"
        if max(first, last) / min(first, last) >= 3:
            return "초반" if first > last else "후반"
        return "전 구간"
    if re.search(r"계수|의 \d", (c.get("before") or "") + (c.get("after") or "")):
        return "전 구간"
    return None
