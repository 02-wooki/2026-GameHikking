"""실험 12 학습 교재 만들기: 규칙이 판정한 줄은 규칙 방향, 못 한 줄은 선생님 방향 (사용자 결정 12/3)

근거 (사람 정답 150줄): 선생님 혼자 81.3%, 규칙은 판정한 121줄에서 97.5%, 둘을 합치면 89.3% (상향↔하향 뒤바꿈 1)
  선생님(EXAONE 7.8B)은 숫자를 반대로 읽기도 하고 조정을 거의 쓰지 않음(재현율 3/22).
  서비스에서는 이 교재로 학습한 MiniGPT가 모든 줄을 판정한다 (규칙은 교재 만들 때만 씀).
영향·시기는 선생님 것을 쓴다. 단 규칙과 선생님의 방향이 '기타'를 두고 갈리면 영향·시기는 학습하지 않는다(가림).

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
from direction_rule import rule_direction  # noqa: E402

TEST_PATCHES = 10


def main(raw_path):
    rows = [json.loads(l) for l in open(ROOT / "data" / "processed" / "patch_notes.jsonl", encoding="utf-8")]
    order = {r["patch"]: r["patch_order"] for r in rows}
    test = set(sorted(order, key=order.get)[-TEST_PATCHES:])
    changes = {f"{r['id']}#{i}": c for r in rows for i, c in enumerate(r["changes"])}
    teacher = {d["id"]: d for d in map(json.loads, Path(raw_path).read_text(encoding="utf-8").splitlines())}
    leak = [i for i, d in teacher.items() if d["patch"] in test]
    assert not leak, f"평가 구간 줄 {len(leak)}개가 섞여 있음 — 학습 교재에 쓰면 안 됨"
    out, src, masked = [], Counter(), 0
    for i, t in teacher.items():
        rd, _ = rule_direction(changes[i])
        d = rd or t["방향"]
        mask = (rd is not None) and ((rd == "기타") != (t["방향"] == "기타"))
        asp, tim = ([], "") if d == "기타" else (t.get("영향") or [], t.get("시기") or "")
        if d != "기타" and (not asp or not tim):
            mask = True
        masked += mask
        src["규칙" if rd else "선생님"] += 1
        out.append({"id": i, "patch": t["patch"], "champion": t["champion"], "text": t["text"], "방향": d,
                    "출처": "규칙" if rd else "선생님", "선생님": t["방향"], "영향": asp, "시기": tim, "가림": mask})
    dst = ROOT / "data" / "direction12" / "train.jsonl"
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    agree = sum(r["방향"] == r["선생님"] for r in out if r["출처"] == "규칙")
    print(f"교재 {len(out)}줄 -> {dst.relative_to(ROOT)} | 출처 {dict(src)} | 규칙 줄에서 선생님과 같음 {agree}/{src['규칙']}")
    print(f"방향 분포 {dict(Counter(r['방향'] for r in out))} | 영향·시기 가림 {masked}줄")
    missing = len([1 for r in rows if r["patch"] not in test for _ in r["changes"]]) - len(out)
    if missing:
        print(f"※ 학습 구간 줄 중 선생님 라벨이 없는 줄 {missing}개 (형식 실패 등) — 교재에서 빠짐")


if __name__ == "__main__":
    main(sys.argv[1])
