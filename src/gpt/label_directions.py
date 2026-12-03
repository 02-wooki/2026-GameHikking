"""패치 변경 줄마다 방향·영향·시기를 미리 판정해 파일로 저장 (실험 12 서비스 연결, 사용자 결정 12/3: 규칙 v2 + MiniGPT)

  방향: 규칙 v2(direction_rule.py)가 판정하면 규칙, 못 하면 MiniGPT(direction_model.py)
  영향·시기: 영향·시기 규칙(direction_rule.aspect_rule/timing_rule)이 정하면 규칙, 못 하면 MiniGPT (방향이 기타면 비움)
  사람 정답: 방향 150줄 88.7%·상향↔하향 뒤바꿈 2 / 영향·시기 50줄 시기 70%, 영향 정밀도 79%·재현율 88%
    (12/3 영향·시기 규칙 전에는 MiniGPT만: 시기 60%, 영향 정밀도 68%·재현율 80%)

패치노트를 새로 받을 때 build_patch_json.py 다음에 실행한다 (파이는 이 파일만 읽음, 모델을 돌리지 않음).
출력: data/processed/patch_directions.json  {키: {"방향","영향","시기","출처": 규칙|MiniGPT,"확신"}}
  키 = sha1(패치|챔피언|줄 문장)[:16] -> 패치노트를 다시 만들어 줄 순서가 바뀌어도 그대로 맞음

실행 (프로젝트 루트): python3.10 src/gpt/label_directions.py
"""
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "gpt"))
sys.path.insert(0, str(ROOT / "src" / "gpt" / "experiments"))
from direction_model import judge  # noqa: E402
from direction_rule import aspect_rule, rule_direction, timing_rule  # noqa: E402

CKPT = ROOT / "checkpoints" / "minigpt_dir12b.pt"
OUT = ROOT / "data" / "processed" / "patch_directions.json"


def key(patch, champion, text):
    return hashlib.sha1(f"{patch}|{champion}|{text}".encode("utf-8")).hexdigest()[:16]


def main():
    rows = [json.loads(l) for l in open(ROOT / "data" / "processed" / "patch_notes.jsonl", encoding="utf-8")]
    items = [(r, c) for r in rows for c in r["changes"]]
    t0 = time.time()
    preds = judge([(r["champion"], c["text"], c) for r, c in items], ckpt=str(CKPT))
    out = {}
    for (r, c), p in zip(items, preds):
        rd, _ = rule_direction(c)
        d = rd or p["방향"]
        asp, tim = ([], "") if d == "기타" else (aspect_rule(c) or p["영향"], timing_rule(c) or p["시기"])
        out[key(r["patch"], r["champion"], c["text"])] = {"방향": d, "영향": asp, "시기": tim,
                                                         "출처": "규칙" if rd else "MiniGPT", "확신": p["확신"]}
    OUT.write_text(json.dumps({"model": CKPT.name, "lines": out}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)}줄 판정 ({time.time() - t0:.0f}초) -> {OUT.relative_to(ROOT)}")
    print("방향", dict(Counter(v["방향"] for v in out.values())), "| 출처", dict(Counter(v["출처"] for v in out.values())))


if __name__ == "__main__":
    main()
