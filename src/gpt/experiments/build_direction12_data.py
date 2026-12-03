"""실험 12 학습 교재 만들기: 규칙이 판정한 줄은 규칙 방향, 못 한 줄은 선생님 방향 (사용자 결정 12/3)

근거 (사람 정답 150줄): 선생님 혼자 81.3%, 규칙은 판정한 121줄에서 97.5%, 둘을 합치면 89.3% (상향↔하향 뒤바꿈 1)
  선생님(EXAONE 7.8B)은 숫자를 반대로 읽기도 하고 조정을 거의 쓰지 않음(재현율 3/22).
  서비스에서는 이 교재로 학습한 MiniGPT가 모든 줄을 판정한다 (규칙은 교재 만들 때만 씀).
영향·시기는 선생님 것을 쓴다. 단 규칙과 선생님의 방향이 '기타'를 두고 갈리면 영향·시기는 학습하지 않는다(가림).
12/3 보강:
  - 영향·시기 규칙(direction_rule.aspect_rule/timing_rule, 칸 이름·숫자 모양)이 정하면 선생님 대신 규칙
  - 사람이 붙인 학습용 줄(data/direction12/train_<이름>.jsonl, 라벨러 '학습용 300줄')이 있으면
    방향은 규칙이 못 한 줄에서만 사람 것(규칙 v2 95.5% > 사람 한 명 88%), 영향·시기는 모든 줄 사람 것이 우선

입력: data/direction12/raw/exaone_dir_<tag>.jsonl (학습 구간, 윈도우에서 --part train)
출력: data/direction12/train.jsonl (EXAONE에서 나온 데이터 -> 커밋 안 함, 비상업)
  한 줄 = {"id","patch","champion","text","방향","출처": 규칙|선생님,"영향","시기","가림": bool}

실행: python3.10 src/gpt/experiments/build_direction12_data.py data/direction12/raw/exaone_dir_train3.jsonl
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from direction_rule import aspect_rule, rule_direction, timing_rule  # noqa: E402

TEST_PATCHES = 10


def main(raw_path):
    rows = [json.loads(l) for l in open(ROOT / "data" / "processed" / "patch_notes.jsonl", encoding="utf-8")]
    order = {r["patch"]: r["patch_order"] for r in rows}
    test = set(sorted(order, key=order.get)[-TEST_PATCHES:])
    changes = {f"{r['id']}#{i}": c for r in rows for i, c in enumerate(r["changes"])}
    teacher = {d["id"]: d for d in map(json.loads, Path(raw_path).read_text(encoding="utf-8").splitlines())}
    leak = [i for i, d in teacher.items() if d["patch"] in test]
    assert not leak, f"평가 구간 줄 {len(leak)}개가 섞여 있음 — 학습 교재에 쓰면 안 됨"
    human = {}
    for f in sorted((ROOT / "data" / "direction12").glob("train_*.jsonl")):
        for h in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
            if h.get("id") in teacher and h.get("방향"):
                human[h["id"]] = h                              # 같은 줄을 둘이 붙였으면 파일 이름순 마지막
    out, src, dsrc, masked = [], Counter(), Counter(), 0
    for i, t in teacher.items():
        h = human.get(i)
        rd, _ = rule_direction(changes[i])
        d = rd or (h["방향"] if h else t["방향"])
        dsrc["규칙" if rd else "사람" if h else "선생님"] += 1
        if h and (h["방향"] == "기타") == (d == "기타"):
            asp, tim, mask = h.get("영향") or [], h.get("시기") or "", False
            src["사람"] += 1
        else:
            ref = h["방향"] if h else t["방향"]
            mask = (rd is not None) and ((rd == "기타") != (ref == "기타"))
            ar, tr = aspect_rule(changes[i]), timing_rule(changes[i])
            asp = ar or t.get("영향") or []
            tim = tr or t.get("시기") or ""
            src["규칙" if ar and tr else "규칙+선생님" if ar or tr else "선생님"] += 1
        if d == "기타":
            asp, tim = [], ""
        elif not asp or not tim:
            mask = True
        masked += mask
        out.append({"id": i, "patch": t["patch"], "champion": t["champion"], "text": t["text"], "방향": d,
                    "출처": "규칙" if rd else "사람" if h else "선생님", "선생님": t["방향"],
                    "영향": asp, "시기": tim, "가림": mask})
    dst = ROOT / "data" / "direction12" / "train.jsonl"
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    agree = sum(r["방향"] == r["선생님"] for r in out if r["출처"] == "규칙")
    print(f"교재 {len(out)}줄 -> {dst.relative_to(ROOT)} | 방향 출처 {dict(dsrc)} | 규칙 줄에서 선생님과 같음 {agree}/{dsrc['규칙']}")
    print(f"영향·시기 출처 {dict(src)} (사람 라벨 {len(human)}줄)")
    print(f"방향 분포 {dict(Counter(r['방향'] for r in out))} | 영향·시기 가림 {masked}줄")
    missing = len([1 for r in rows if r["patch"] not in test for _ in r["changes"]]) - len(out)
    if missing:
        print(f"※ 학습 구간 줄 중 선생님 라벨이 없는 줄 {missing}개 (형식 실패 등) — 교재에서 빠짐")


if __name__ == "__main__":
    main(sys.argv[1])
