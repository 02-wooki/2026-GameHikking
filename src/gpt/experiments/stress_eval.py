"""실험 11 스트레스 세트 채점: Claude가 직접 쓴 질문(logs/eval/exp11_stress_claude.txt, gitignore)으로 해석기를 채점한다.

목적: 사용자가 실패 사례를 하나씩 찾아 오지 않아도, 다양한 말투·이어지는 대화에서 어디가 약한지 종류별로 본다.
  묶음(첫 질문 + 이어지는 질문들) 번호 % 3 == 2 는 '보류' — 데이터 보강 방향을 정할 때 보지 않고 새 모델 채점에만 쓴다.
  질문 문장은 학습 데이터에 그대로 넣지 않는다.

실행 (프로젝트 루트):
  python3.10 src/gpt/experiments/stress_eval.py [--split dev|held|all] [--show] [--no-rules] [--ckpt checkpoints/minigpt_frame11i.pt]
"""
import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "gpt"))
sys.path.insert(0, str(ROOT / "src" / "gpt" / "experiments"))
from frame_eval import EMPTY, brief, score  # noqa: E402

SRC = ROOT / "logs" / "eval" / "exp11_stress_claude.txt"
OUT = ROOT / "logs" / "eval" / "exp11_stress_claude.jsonl"
ROLE_KEYS = ["나", "상대", "대상"]


def parse_line(text, prev):
    q, _, spec = text.partition("|")
    kv = dict(t.split("=", 1) if "=" in t else (t, "") for t in spec.split())
    if "이어" in kv:
        f = copy.deepcopy(prev)
        f["이어받음"] = True
    else:
        f = copy.deepcopy(EMPTY)
    for k, v in kv.items():
        if k == "이어":
            continue
        if k == "의도":
            f["의도"] = v.split(",")
        elif k in ROLE_KEYS:
            f["챔피언"] = [c for c in f["챔피언"] if c["역할"] != k] + [{"이름": v.replace("_", " "), "역할": k}]
        elif k == "맞대결":
            f["챔피언"] = [{"이름": n, "역할": "맞대결"} for n in v.split(",")]
        elif k == "이어받음":
            f["이어받음"] = v == "참"
        else:
            f[k] = v.replace("_", " ")
    if f["범위"] != "롤":
        f["의도"] = []
    return q.strip(), f


def build():
    rows, group, prev = [], -1, None
    for line in SRC.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        follow = line.startswith(">")
        if not follow:
            group += 1
        q, f = parse_line(line.lstrip("> "), prev["틀"] if follow else None)
        rows.append({"질문": q, "이전": prev if follow else None, "틀": f, "묶음": group,
                     "split": "held" if group % 3 == 2 else "dev"})
        prev = {"질문": q, "틀": f}
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows


def check_names(rows):
    import search as S
    bad = [(r["질문"], c["이름"]) for r in rows for c in r["틀"]["챔피언"] if c["이름"] not in S.NAMES]
    bad += [(r["질문"], r["틀"]["아이템"]) for r in rows if r["틀"]["아이템"] and r["틀"]["아이템"] not in S.ITEM_NAMES]
    for b in bad:
        print("이름 확인 필요:", b)
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--no-rules", action="store_true")
    ap.add_argument("--ckpt")
    a = ap.parse_args()
    rows = build()
    sys.path.insert(0, str(ROOT / "src" / "rag"))
    if not check_names(rows):
        sys.exit(1)
    import frame_parser as FP
    if a.ckpt:
        FP.CKPT = ROOT / a.ckpt
    sel = [r for r in rows if a.split == "all" or r["split"] == a.split]
    pred = lambda q, prev: FP.interpret(q, prev, use_rules=not a.no_rules)  # noqa: E731
    acc, per_scope, wrong = score(sel, pred)
    print(f"스트레스 세트 {a.split} {len(sel)}개 (전체 {len(rows)}, 묶음 {rows[-1]['묶음'] + 1}) — "
          f"{'모델만' if a.no_rules else '모델+보정'}")
    for k, v in acc.items():
        print(f"  {k:10} {v:6.1%}")
    print("  범위별:", {f"{g}{'✓' if o else '✗'}": n for (g, o), n in sorted(per_scope.items())})
    # 조건 칸(난이도·라인·역할군)은 '답 가능 해석'에 안 들어가지만 추천 답을 바꾸므로 따로 센다
    cond = Counter()
    for r in sel:
        p = pred(r["질문"], r["이전"] and r["이전"]["틀"])
        for k in ["난이도", "라인", "역할군", "개수"]:
            if r["틀"][k]:
                cond[k, "n"] += 1
                cond[k, "ok"] += p.get(k) == r["틀"][k]
    print("  조건 칸 재현:", {k: f"{cond[k, 'ok']}/{cond[k, 'n']}" for k in ["난이도", "라인", "역할군", "개수"]})
    if a.show:
        for q, g, p in wrong:
            print(f"\n  {q}\n    정답 {brief(g)}\n    해석 {brief(p)}")


if __name__ == "__main__":
    main()
