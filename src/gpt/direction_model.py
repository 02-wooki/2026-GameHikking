"""실험 12: 패치 변경 줄의 방향·영향·시기를 판정하는 MiniGPT (학습·서비스 공용)

설계: src/gpt/experiments/exp12_direction_spec.md
  pretrain_v4 몸통 + 마지막 토큰에서 세 머리: 방향(4), 영향(8칸 각각 예/아니오), 시기(없음/초반/후반/전 구간)
입력: <|system|>변경 방향<|end|><|user|>챔피언: {이름} | 변경: {줄} | {숫자 요약}<|end|><|assistant|>
  숫자 요약 = direction_rule.num_hint (앞뒤 숫자를 같은 자리끼리 센 개수, 좋고 나쁨은 말하지 않음)
"""
import sys
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "gpt"))
sys.path.insert(0, str(ROOT / "src" / "gpt" / "experiments"))
from mini_gpt import MiniGPT  # noqa: E402
from direction_rule import num_hint  # noqa: E402

LABELS = ["상향", "하향", "조정", "기타"]
ASPECTS = ["피해", "생존", "유지력", "기동성", "군중 제어", "사거리", "운용", "시야·기타"]
TIMINGS = ["", "초반", "후반", "전 구간"]          # "" = 기타 줄(시기 없음)
CKPT = ROOT / "checkpoints" / "minigpt_dir12.pt"


class DirectionModel(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_layer=6, n_head=8, block_size=192, dropout=0.1):
        super().__init__()
        self.gpt = MiniGPT(vocab_size=vocab_size, d_model=d_model, n_layer=n_layer, n_head=n_head,
                           block_size=block_size, dropout=dropout)
        self.dir = nn.Linear(d_model, len(LABELS))
        self.asp = nn.Linear(d_model, len(ASPECTS))
        self.tim = nn.Linear(d_model, len(TIMINGS))

    def forward(self, idx, last):
        g = self.gpt
        T = idx.size(1)
        x = g.drop(g.transformer.wte(idx) + g.transformer.wpe(torch.arange(T, device=idx.device)))
        for b in g.transformer.h:
            x = b(x)
        h = g.transformer.ln_f(x)
        s = h[torch.arange(idx.size(0), device=idx.device), last]
        return {"방향": self.dir(s), "영향": self.asp(s), "시기": self.tim(s)}


def encode(tok, champion, text, change=None, block=192):
    """-> 토큰 ids. 너무 길면 변경 문장의 가운데를 줄인다 (앞: 스킬·칸 이름, 뒤: 바뀐 값이 중요)"""
    hint = num_hint(change) if change else ""
    head = tok.encode(f"<|system|>변경 방향<|end|><|user|>챔피언: {champion} | 변경: ", add_special_tokens=False)
    body = tok.encode(text, add_special_tokens=False)
    tail = tok.encode((f" | {hint}" if hint else "") + "<|end|><|assistant|>", add_special_tokens=False)
    room = block - len(head) - len(tail)
    if len(body) > room:
        k = room // 2
        body = body[:k] + tok.encode(" … ", add_special_tokens=False) + body[-(room - k - 3):]
        body = body[:room]
    return head + body + tail


def batchify(tok, seqs, device):
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
    for j, s in enumerate(seqs):
        x[j, :len(s)] = torch.tensor(s)
    last = torch.tensor([len(s) - 1 for s in seqs])
    return x.to(device), last.to(device)


def decode(out_row):
    """머리 출력 한 줄 -> {"방향", "영향", "시기", "확신"}"""
    p = torch.softmax(out_row["방향"], -1)
    d = LABELS[int(p.argmax())]
    asp = [a for a, v in zip(ASPECTS, torch.sigmoid(out_row["영향"]).tolist()) if v > 0.5]
    tim = TIMINGS[int(out_row["시기"].argmax())]
    if d == "기타":
        asp, tim = [], ""
    return {"방향": d, "영향": asp, "시기": tim, "확신": round(float(p.max()), 3)}


@lru_cache(maxsize=1)
def _load(ckpt=str(CKPT)):
    from lol_tokenizer import load as load_tokenizer
    ck = torch.load(ckpt, map_location="cpu")
    tok = load_tokenizer(str(ROOT / "tokenizer_out"))
    m = DirectionModel(**ck["config"], dropout=0.0)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, tok, ck["config"]["block_size"]


@torch.no_grad()
def judge(items, ckpt=str(CKPT), batch=64):
    """items = [(챔피언, 변경 문장, change dict 또는 None)] -> [{"방향","영향","시기","확신"}] (CPU, 파이에서도 돌아감)"""
    m, tok, block = _load(ckpt)
    res = []
    for i in range(0, len(items), batch):
        seqs = [encode(tok, c, t, ch, block) for c, t, ch in items[i:i + batch]]
        x, last = batchify(tok, seqs, "cpu")
        out = m(x, last)
        res += [decode({k: v[j] for k, v in out.items()}) for j in range(len(seqs))]
    return res
