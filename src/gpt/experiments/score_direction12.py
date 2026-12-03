"""실험 12 채점: 선생님(또는 MiniGPT) 판정을 사람 정답 150줄로 채점한다. 숫자 비교 규칙 기준선도 같이 출력

정답: data/direction12/gold_final.jsonl (두 사람 합의 + 의논 확정, 커밋 안 함)
판정 파일: 한 줄 = {"id", "방향", ("영향", "시기")} — gen_direction12.py 출력 형식

실행 (프로젝트 루트):
  python3.10 src/gpt/experiments/score_direction12.py data/direction12/raw/exaone_dir_run1.jsonl
  python3.10 src/gpt/experiments/score_direction12.py            # 규칙 기준선만
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GOLD = ROOT / "data" / "direction12" / "gold_final.jsonl"
LABELS = ["상향", "하향", "조정", "기타"]


def report(name, gold, pred):
    ids = [i for i in gold if i in pred]
    if not ids:
        print(f"[{name}] 정답과 겹치는 줄 없음")
        return
    ok = sum(pred[i] == gold[i]["방향"] for i in ids)
    flip = sum({pred[i], gold[i]["방향"]} == {"상향", "하향"} for i in ids)
    ud = [i for i in ids if gold[i]["방향"] in ("상향", "하향")]
    ud_ok = sum(pred[i] == gold[i]["방향"] for i in ud)
    print(f"[{name}] {len(ids)}/{len(gold)}줄 | 4라벨 {ok}/{len(ids)} = {ok / len(ids):.1%} | "
          f"정답이 상향·하향인 줄 {ud_ok}/{len(ud)} = {ud_ok / max(len(ud), 1):.1%} | 상향↔하향 뒤바꿈 {flip}")
    conf = Counter((gold[i]["방향"], pred[i]) for i in ids if pred[i] != gold[i]["방향"])
    if conf:
        print("   틀림 (정답 → 판정):", ", ".join(f"{g}→{p} {n}" for (g, p), n in conf.most_common()))


def main():
    gold = {d["id"]: d for d in map(json.loads, GOLD.read_text(encoding="utf-8").splitlines())}
    rule = {i: d["rule"] for i, d in gold.items() if d.get("rule")}
    print(f"사람 정답 {len(gold)}줄 (분포 {dict(Counter(d['방향'] for d in gold.values()))}), 두 사람 일치 79.3%")
    report("규칙 (판정한 줄만)", gold, rule)
    if len(sys.argv) < 2:
        return
    raw = {}
    for d in map(json.loads, Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()):
        raw[d["id"]] = d                                          # 같은 id는 마지막 것
    pred = {i: d["방향"] for i, d in raw.items()}
    name = Path(sys.argv[1]).stem
    report(name, gold, pred)
    report(f"{name} · 규칙이 못 한 줄", {i: d for i, d in gold.items() if i not in rule}, pred)
    report(f"{name} · 규칙이 한 줄", {i: d for i, d in gold.items() if i in rule}, pred)
    both = {i: (rule[i] if i in rule else pred[i]) for i in gold if i in rule or i in pred}
    report("규칙 + 못 한 줄은 선생님", gold, both)

    det = [i for i, d in gold.items() if "시기" in d and i in raw]
    if det:
        t_ok = sum(raw[i].get("시기") == gold[i]["시기"] for i in det)
        tp = fp = fn = 0
        for i in det:
            g, p = set(gold[i].get("영향") or []), set(raw[i].get("영향") or [])
            tp, fp, fn = tp + len(g & p), fp + len(p - g), fn + len(g - p)
        print(f"[{name} 영향·시기] {len(det)}줄 | 시기 {t_ok}/{len(det)} = {t_ok / len(det):.1%} | "
              f"영향 정밀도 {tp / max(tp + fp, 1):.1%} · 재현율 {tp / max(tp + fn, 1):.1%}")


if __name__ == "__main__":
    main()
