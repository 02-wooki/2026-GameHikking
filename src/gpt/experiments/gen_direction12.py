"""실험 12: 선생님 LLM(EXAONE 3.5 7.8B, Ollama)으로 패치 변경 줄의 방향 라벨 만들기 — 윈도우 PC에서 실행

입력: data/processed/patch_notes.jsonl (맥과 같은 파일이어야 함: 변경 줄 4,199개, 최신 패치 26-22 확인)
출력: data/direction12/raw/exaone_dir_<tag>.jsonl (gitignore). 한 줄 =
  {"id": "<기록 id>#<줄 번호>", "patch", "champion", "text", "방향": 상향/하향/조정/기타,
   "영향": [피해/생존/유지력/기동성/군중 제어/사거리/운용/시야·기타 중 여럿], "시기": 초반/후반/전 구간 (기타 줄은 ""), "이유"}
라벨 뜻 (exp12_direction_spec.md):
  상향 = 그 챔피언이 더 강해짐 / 하향 = 더 약해짐 / 조정 = 강해진 면과 약해진 면이 섞임, 또는 구조가 바뀌어 한쪽으로 말하기 어려움
  기타 = 성능과 무관 (버그 수정, 시각·음향 효과, 툴팁·표시)
선생님 데이터는 EXAONE 비상업 라이선스 -> 데이터와 그것으로 학습한 MiniGPT는 비상업 용도로만.

실행 (프로젝트 루트, 윈도우):
  python src/gpt/experiments/gen_direction12.py --limit 30 --tag pilot      # 시범: 표본 확인
  python src/gpt/experiments/gen_direction12.py --tag run1 --part test      # 평가 구간 359줄 먼저 (맥에서 사람 정답으로 채점)
  python src/gpt/experiments/gen_direction12.py --tag run1                  # 나머지 (이어서 실행: 이미 한 id는 건너뜀)
"""
import argparse
import json
import re
import time
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from direction_rule import nums  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
MODEL = "exaone3.5:7.8b"
URL = "http://127.0.0.1:11434/api/generate"
LABELS = ["상향", "하향", "조정", "기타"]
CHANGES = {(r["champion"], c["text"]): c for r in map(json.loads, open(ROOT / "data" / "processed" / "patch_notes.jsonl",
                                                                       encoding="utf-8")) for c in r["changes"]}
# 영향 부분(여러 개 가능)과 시기 — 답을 "초반 라인전 유지력 상향"처럼 세분화하기 위함. 기타 줄은 영향 [] · 시기 ""
ASPECTS = ["피해", "생존", "유지력", "기동성", "군중 제어", "사거리", "운용", "시야·기타"]
TIMINGS = ["초반", "후반", "전 구간"]

# 실제 패치노트 줄로 만든 예시 (공개 데이터). 숫자 방향 + '낮을수록 좋은 값' + 문장만 있는 줄을 고루
EXAMPLES = [
    ("뽀삐", "E - 용감한 돌진: 피해량: 60/80/100/120/140 (+추가 공격력의 50%) ⇒ 50/70/90/110/130 (+추가 공격력의 50%)",
     "하향", ["피해"], "전 구간", "피해량 감소"),
    ("루시안", "E - 끈질긴 추격: 재사용 대기시간: 19/17.75/16.5/15.25/14초 ⇒ 16/15.5/15/14.5/14초", "상향",
     ["기동성", "운용"], "초반", "낮은 레벨 재사용 대기시간 감소"),
    ("모르가나", "W - 고통의 그림자: 마나 소모량: 70/85/100/115/130 ⇒ 70/80/90/100/110", "상향", ["운용"], "후반",
     "높은 레벨 마나 소모량 감소"),
    ("헤카림", "기본 능력치: 기본 마나 재생: 6.5 ⇒ 7", "상향", ["유지력"], "초반", "기본 마나 재생 증가"),
    ("헤카림", "기본 능력치: 마나 재생 증가량: 0.6 ⇒ 0.8", "상향", ["유지력"], "후반", "레벨당 마나 재생 증가"),
    # 시범 30줄(12/3 윈도우) 오류 보강: 계수만 준 줄을 상향으로, 레벨별로 섞인 줄을 한쪽으로 판정, 기본 능력치 하향에 영향 빈칸
    ("오공", "Q - 파쇄격: 추가 피해량 추가 공격력 계수: 추가 공격력의 55% ⇒ 추가 공격력의 50%", "하향", ["피해"], "전 구간",
     "공격력 계수 감소"),
    ("아무무", "E - 짜증내기: 피해량: 80/110/140/170/200 (+주문력의 50%) ⇒ 65/100/135/170/205 (+주문력의 50%)", "조정",
     ["피해"], "전 구간", "낮은 레벨은 줄고 높은 레벨은 늚"),
    ("베인", "W - 은화살: 최대 체력 비례 피해량: 대상 최대 체력의 4/6/8/10/12% ⇒ 대상 최대 체력의 6/7/8/9/10%", "조정",
     ["피해"], "전 구간", "낮은 레벨은 늘고 높은 레벨은 줆"),
    ("문도 박사", "기본 능력치: 기본 체력: 653 ⇒ 613", "하향", ["생존"], "초반", "기본 체력 감소"),
    ("브라이어", "W - 식욕 폭발: 버그 수정: 잃은 체력 비례 피해량이 치명타로 들어가던 버그를 수정했습니다.", "기타", [], "",
     "버그 수정"),
    ("크산테", "E - 발놀림: 더 이상 총공세 시 벽을 넘을 수 없습니다.", "하향", ["기동성"], "전 구간", "할 수 있던 동작이 사라짐"),
    ("제이스", "E - 천둥 강타: 신규 과학에 기반해서: 이제 사용 즉시 적을 속박합니다. (참고: 리 신 R - 용의 분노 속박과 유사합니다.)", "상향",
     ["군중 제어"], "전 구간", "새 효과 추가"),
    ("크산테", "Q - 엔토포 타격: 재사용 대기시간: 3.5초~1.75초 (추가 저항력 0~250에서) ⇒ 3.5초~2초 (추가 저항력 0~120에서)", "조정",
     ["운용"], "전 구간", "최소 재사용 대기시간은 늘었지만 더 적은 저항력에서 도달"),
    ("일라오이", "기본 지속 효과 - 고대신의 예언자: 이제 툴팁에 표시된 피해량이 Q - 촉수 강타 레벨에 따라 업데이트됩니다.", "기타", [], "",
     "툴팁 표시만 바뀜"),
    ("트위치", "E - 오염: 편의성 개선: 이제 적에게 적용된 맹독이 사라질 때 트위치가 E - 오염을 사용하면 해당 시점에 남아있던 맹독 중첩 수에 따른 피해를 입힙니다. 이로써 E - 오염을 사용하는 것이 약간 더 쉬워질 것입니다.", "상향",
     ["피해", "운용"], "전 구간", "사용이 쉬워짐"),
    ("요릭", "기본 지속 효과 - 영혼의 길잡이: 공격력: 4~90 (레벨에 따라) (+총공격력의 20%) ⇒ 15~75 (레벨에 따라) (+추가 공격력의 20%)", "조정",
     ["피해"], "전 구간", "초반은 강해지고 후반은 약해짐"),
]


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


def change_of(champ, text):
    return CHANGES.get((champ, text))


def prompt_for(champ, text):
    def block(c, t):
        h = num_hint(change_of(c, t))
        return f"챔피언: {c}\n변경: {t}\n" + (f"{h}\n" if h else "")
    ex = "\n".join(block(c, t) + "답: " + json.dumps({"이유": w, "방향": d, "영향": a, "시기": m}, ensure_ascii=False)
                   for c, t, d, a, m, w in EXAMPLES)
    return (
        "너는 리그 오브 레전드 패치노트 분석가다. 챔피언 변경 한 줄이 그 챔피언을 강하게 했는지 판정한다.\n"
        "방향은 넷 중 하나: 상향(더 강해짐), 하향(더 약해짐), 조정(강해진 면과 약해진 면이 섞이거나 구조가 바뀌어 한쪽으로 말하기 어려움), "
        "기타(버그 수정·시각/음향 효과·툴팁 등 성능과 무관).\n"
        "주의: 재사용 대기시간·소모량·시전 시간처럼 낮을수록 좋은 값은 줄면 상향이다. "
        "계수(공격력의 %, 주문력의 %, 최대 체력의 %)도 피해량이다: 계수가 줄면 하향, 늘면 상향. "
        "스킬 레벨별 값(/로 구분)이 일부는 늘고 일부는 줄면 조정이다. 여러 값이 함께 바뀌면 모두 보고, 한쪽으로만 움직였을 때만 상향·하향이다. "
        "버그 수정은 기타다. "
        "'숫자' 줄은 앞뒤 숫자를 같은 자리끼리 센 것이다: 늘어남과 줄어듦이 둘 다 1 이상이면 대개 조정이다(어느 쪽이 좋은지는 칸의 뜻으로 판단). "
        "다른 효과와의 상호작용: 이 챔피언의 스킬이 무언가에 막히게 되거나 통하지 않게 되면 하향, 막던 것을 뚫게 되면 상향이다. "
        "'더 이상 ~하지 않습니다', '삭제'는 대개 하향이지만 불리한 효과가 사라진 것이면 상향이다. "
        "적에게 거는 둔화·기절 지속시간이 늘면 상향이다.\n"
        "영향은 바뀐 성능이 어느 부분인지 다음에서 고른 목록: 피해, 생존(체력·방어·보호막), 유지력(체력·마나 회복), 기동성(이동·돌진), "
        "군중 제어, 사거리, 운용(재사용 대기시간·소모량·편의성), 시야·기타.\n"
        "시기는 변화가 주로 느껴지는 때: 초반(1레벨·기본값·낮은 스킬 레벨), 후반(레벨당 증가량·높은 스킬 레벨), 전 구간. "
        "방향이 기타면 영향은 [], 시기는 \"\".\n"
        "방향이 상향·하향·조정이면 영향은 반드시 하나 이상 고른다.\n"
        "먼저 이유(무엇이 어느 쪽으로 바뀌었는지)를 쓰고 방향을 정한다. "
        "답은 JSON 한 줄만: {\"이유\": \"20자 이내\", \"방향\": \"...\", \"영향\": [...], \"시기\": \"...\"}\n\n"
        f"{ex}\n\n{block(champ, text)}답:")


def call(prompt, seed=0):
    body = json.dumps({"model": MODEL, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0, "seed": seed, "num_predict": 100}}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read().decode())["response"]


def parse(resp):
    m = re.search(r"\{.*?\}", resp, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if d.get("방향") not in LABELS:
        return None
    asp = d.get("영향") or []
    d["영향"] = [x for x in (asp if isinstance(asp, list) else [asp]) if x in ASPECTS]
    d["시기"] = d.get("시기") if d.get("시기") in TIMINGS else ""
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 이만큼만 (시범용, 0 = 전체)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--part", choices=["all", "test", "train"], default="all",
                    help="test = 최신 10개 패치(평가 구간, 359줄)만, train = 나머지만. 평가 구간을 먼저 돌려 일찍 채점하려고")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / "data" / "processed" / "patch_notes.jsonl", encoding="utf-8")]
    lines = [(f"{r['id']}#{i}", r["patch"], r["champion"], c["text"]) for r in rows for i, c in enumerate(r["changes"])]
    print(f"변경 줄 {len(lines)}개, 최신 패치 {max(r['patch'] for r in rows)} (맥: 4,199줄 / 26-22)")
    if a.part != "all":
        order = {r["patch"]: r["patch_order"] for r in rows}
        test = set(sorted(order, key=order.get)[-10:])          # label_direction12.py와 같은 구간
        lines = [x for x in lines if (x[1] in test) == (a.part == "test")]
        print(f"{a.part} 구간만: {len(lines)}줄")
    if a.limit:
        import random
        lines = random.Random(a.seed).sample(lines, min(a.limit, len(lines)))
    out = ROOT / "data" / "direction12" / "raw" / f"exaone_dir_{a.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    bad, t0 = 0, time.time()
    with open(out, "a", encoding="utf-8") as fo:
        for n, (lid, patch, champ, text) in enumerate(lines, 1):
            if lid in done:
                continue
            d = parse(call(prompt_for(champ, text), a.seed))
            if d is None or (d["방향"] != "기타" and not d["영향"]):   # 형식이 깨지거나 영향이 비면 한 번 더
                d2 = parse(call(prompt_for(champ, text), a.seed + 1))
                if d2 is not None and (d is None or d2["영향"]):
                    d = d2
            if d is None:
                bad += 1
                continue
            fo.write(json.dumps({"id": lid, "patch": patch, "champion": champ, "text": text,
                                 "방향": d["방향"], "영향": d["영향"], "시기": d["시기"], "이유": str(d.get("이유", ""))[:40]}, ensure_ascii=False) + "\n")
            fo.flush()
            if n % 100 == 0 or a.limit:
                print(f"[{n}/{len(lines)}] {time.time() - t0:.0f}초 | {champ} {text[:50]} -> {d['방향']} {d['영향']} {d['시기']} ({d.get('이유', '')})")
    print(f"끝: {out} (형식 실패로 건너뜀 {bad})")


if __name__ == "__main__":
    main()
