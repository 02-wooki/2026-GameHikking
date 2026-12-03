"""실험 12: MiniGPT 패치 변경 방향 판정 학습 (변경 줄 -> 방향·영향·시기)

설계: src/gpt/experiments/exp12_direction_spec.md / 모델: src/gpt/direction_model.py
교재: data/direction12/train.jsonl (build_direction12_data.py: 규칙 판정 줄은 규칙, 나머지는 선생님) — 학습 구간 패치만
평가: data/direction12/gold_final.jsonl (평가 구간에서 뽑은 사람 정답 150줄, 영향·시기는 50줄) — 학습에 쓰지 않음
  ※ 정답 세트로 체크포인트를 고르면 점수가 부풀므로 마지막 회차를 저장한다 (실험 10·11과 같은 원칙)

실행 (프로젝트 루트):
  caffeinate -dims /usr/local/bin/python3.10 -u src/gpt/experiments/train_direction12.py
  코드 점검(정답 세트에 일부러 과적합, 성능 아님): SMOKE=1 MAX_ITERS=150 python3.10 src/gpt/experiments/train_direction12.py
"""
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src" / "gpt"))

import torch
import torch.nn.functional as F

from direction_model import ASPECTS, LABELS, TIMINGS, DirectionModel, batchify, decode, encode
from lol_tokenizer import load as load_tokenizer

INIT = ROOT / "checkpoints" / "minigpt_pretrain_v4.pt"
SMOKE = os.environ.get("SMOKE") == "1"
TAG = os.environ.get("TAG", "dir12")
OUT_CKPT = ROOT / "checkpoints" / ("minigpt_dir12_smoke.pt" if SMOKE else f"minigpt_{TAG}.pt")
EVAL_JSON = ROOT / "checkpoints" / f"{TAG}_eval.json"
DATA = ROOT / "data" / "direction12" / "train.jsonl"
GOLD = ROOT / "data" / "direction12" / "gold_final.jsonl"
BLOCK_SIZE = 192
D_MODEL, N_LAYER, N_HEAD = 256, 6, 8
DROPOUT = 0.1
BATCH = 32
MAX_ITERS = int(os.environ.get("MAX_ITERS", 1500))
EVAL_INTERVAL = int(os.environ.get("EVAL_INTERVAL", 250))
WARMUP = 100
LR, MIN_LR = 3e-4, 3e-5
HEAD_LR_MULT = 10
SEED = 1337

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
random.seed(SEED)
torch.manual_seed(SEED)
tok = load_tokenizer(str(ROOT / "tokenizer_out"))
patch_rows = [json.loads(l) for l in open(ROOT / "data" / "processed" / "patch_notes.jsonl", encoding="utf-8")]
CHANGES = {f"{r['id']}#{i}": c for r in patch_rows for i, c in enumerate(r["changes"])}


def example(r):
    ids = encode(tok, r["champion"], r["text"], CHANGES.get(r["id"]), BLOCK_SIZE)
    asp = [float(a in (r.get("영향") or [])) for a in ASPECTS]
    has_detail = not r.get("가림", False) and (r["방향"] == "기타" or "시기" in r)
    return {"ids": ids, "dir": LABELS.index(r["방향"]), "asp": asp,
            "tim": TIMINGS.index(r.get("시기") or "") if has_detail else -100, "detail": has_detail}


gold_rows = [json.loads(l) for l in open(GOLD, encoding="utf-8")]
if SMOKE:
    train_rows = gold_rows
    print(f"[SMOKE] 코드 점검: 정답 {len(train_rows)}줄로 학습하고 같은 줄로 평가 (과적합 확인용, 성능 아님)")
else:
    train_rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    ids_gold = {r["id"] for r in gold_rows}
    assert not ids_gold & {r["id"] for r in train_rows}, "정답 줄이 교재에 섞여 있음"
    print(f"[{TAG}] 교재 {len(train_rows)}줄 (출처 {dict(Counter(r['출처'] for r in train_rows))}, "
          f"방향 {dict(Counter(r['방향'] for r in train_rows))}) | 평가: 사람 정답 {len(gold_rows)}줄")
train = [example(r) for r in train_rows]

model = DirectionModel(len(tok), D_MODEL, N_LAYER, N_HEAD, BLOCK_SIZE, DROPOUT).to(device)
model.gpt.load_state_dict(torch.load(INIT, map_location=device)["model"])
head_params = [p for n, p in model.named_parameters() if not n.startswith("gpt.")]
opt = torch.optim.AdamW([{"params": model.gpt.parameters(), "lr": LR},
                         {"params": head_params, "lr": LR * HEAD_LR_MULT}], weight_decay=0.1)


def loss_of(exs):
    x, last = batchify(tok, [e["ids"] for e in exs], device)
    out = model(x, last)
    loss = F.cross_entropy(out["방향"], torch.tensor([e["dir"] for e in exs], device=device))
    det = torch.tensor([e["detail"] for e in exs], device=device)
    if det.any():
        asp = torch.tensor([e["asp"] for e in exs], device=device)
        loss = loss + F.binary_cross_entropy_with_logits(out["영향"][det], asp[det])
        loss = loss + F.cross_entropy(out["시기"], torch.tensor([e["tim"] for e in exs], device=device), ignore_index=-100)
    return loss


@torch.no_grad()
def predict_rows(rows):
    model.eval()
    res = []
    for i in range(0, len(rows), 64):
        seqs = [encode(tok, r["champion"], r["text"], CHANGES.get(r["id"]), BLOCK_SIZE) for r in rows[i:i + 64]]
        x, last = batchify(tok, seqs, device)
        out = {k: v.cpu() for k, v in model(x, last).items()}
        res += [decode({k: v[j] for k, v in out.items()}) for j in range(len(seqs))]
    model.train()
    return res


def score(rows, preds):
    n = len(rows)
    ok = sum(p["방향"] == r["방향"] for r, p in zip(rows, preds))
    flip = sum({p["방향"], r["방향"]} == {"상향", "하향"} for r, p in zip(rows, preds))
    adj = [(r, p) for r, p in zip(rows, preds) if r["방향"] == "조정"]
    rule_miss = [(r, p) for r, p in zip(rows, preds) if not r.get("rule")]
    det = [(r, p) for r, p in zip(rows, preds) if "시기" in r]
    tp = sum(len(set(r["영향"]) & set(p["영향"])) for r, p in det)
    fp = sum(len(set(p["영향"]) - set(r["영향"])) for r, p in det)
    fn = sum(len(set(r["영향"]) - set(p["영향"])) for r, p in det)
    return {"4라벨": ok / n, "뒤바꿈": flip, "조정 재현율": f"{sum(p['방향'] == '조정' for _, p in adj)}/{len(adj)}",
            "규칙이 못 한 줄": sum(p["방향"] == r["방향"] for r, p in rule_miss) / max(len(rule_miss), 1),
            "시기": sum(p["시기"] == r["시기"] for r, p in det) / max(len(det), 1),
            "영향 정밀도": tp / max(tp + fp, 1), "영향 재현율": tp / max(tp + fn, 1)}


def fmt(s):
    return " · ".join(f"{k} {v:.1%}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items())


def get_lr(it):
    if it < WARMUP:
        return (it + 1) / WARMUP
    r = (it - WARMUP) / max(1, MAX_ITERS - WARMUP)
    return (MIN_LR + 0.5 * (1 + math.cos(math.pi * r)) * (LR - MIN_LR)) / LR


print(f"디바이스 {device} | 비교: 선생님 혼자 81.3%, 규칙+선생님 89.3%, 두 사람 일치 79.3% (사람 정답 150줄)")
rng = random.Random(SEED)
running, t0 = 0.0, time.time()
model.train()
for it in range(1, MAX_ITERS + 1):
    m = get_lr(it - 1)
    opt.param_groups[0]["lr"] = LR * m
    opt.param_groups[1]["lr"] = LR * HEAD_LR_MULT * m
    loss = loss_of(rng.sample(train, min(BATCH, len(train))))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    running += loss.item()
    if it % EVAL_INTERVAL == 0 or it == MAX_ITERS:
        print(f"[{it}/{MAX_ITERS}] 손실 {running / EVAL_INTERVAL:.4f} | 정답: {fmt(score(gold_rows, predict_rows(gold_rows)))} "
              f"| {time.time() - t0:.0f}초")
        running = 0.0

torch.save({"model": model.state_dict(), "iter": MAX_ITERS, "labels": LABELS, "aspects": ASPECTS, "timings": TIMINGS,
            "config": dict(vocab_size=len(tok), d_model=D_MODEL, n_layer=N_LAYER, n_head=N_HEAD, block_size=BLOCK_SIZE)},
           OUT_CKPT)
preds = predict_rows(gold_rows)
final = score(gold_rows, preds)
print(f"저장 {OUT_CKPT.name} (마지막 회차) | {fmt(final)}")
wrong = [(r, p) for r, p in zip(gold_rows, preds) if p["방향"] != r["방향"]]
print(f"\n  틀린 줄 {len(wrong)}개:")
for r, p in wrong:
    print(f"    정답 {r['방향']} / 모델 {p['방향']} ({p['확신']}) | {r['champion']} {r['text'][:70]}")
if not SMOKE:
    EVAL_JSON.write_text(json.dumps({"tag": TAG, "iters": MAX_ITERS, "gold": final, "n_train": len(train)},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
