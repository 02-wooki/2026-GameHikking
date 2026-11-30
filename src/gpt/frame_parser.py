# src/gpt/frame_parser.py
"""MiniGPT 질문 해석기 (실험 11, 서비스 연결용)

interpret(질문, 이전 틀) -> 해석 틀 (exp11_frame_spec.md 3장: 범위·의도·챔피언 역할·스킬·라인·...)
  - 모델: 실험 11h (pretrain_v4 몸통 + 분류 머리, 맞대결 역할 포함). 생성이 아니라 칸마다 고르기만 한다.
  - 이전 틀: 같은 대화의 직전 질문 해석. '상대는 베인이야'처럼 이어지는 질문을 앞 틀과 합쳐 해석한다.
  - CPU에서 질문 하나에 수 ms (맥 기준 6ms). 서버에서는 Streamlit이 한 번만 불러 둔다.
선생님 데이터(EXAONE 3.5, 비상업 라이선스)로 학습한 모델이므로 비상업 용도로만 쓴다.
"""
import sys
from functools import lru_cache
from pathlib import Path

GPT_DIR = Path(__file__).resolve().parent
ROOT = GPT_DIR.parents[1]
sys.path.insert(0, str(GPT_DIR))
sys.path.insert(0, str(ROOT / "src" / "rag"))

CKPT = ROOT / "checkpoints" / "minigpt_frame11h.pt"   # 서비스에 쓰는 해석 모델 (실제 질문 67개 86.6%, 맞대결 과잉 없음)
BLOCK_SIZE = 192


@lru_cache(maxsize=1)
def _load():
    import torch
    from frame_model import FrameModel, Masker
    from lol_tokenizer import load as load_tokenizer

    tok = load_tokenizer(str(ROOT / "tokenizer_out"))
    ck = torch.load(CKPT, map_location="cpu")
    c = ck["config"]
    model = FrameModel(c["vocab_size"], c["d_model"], c["n_layer"], c["n_head"], c["block_size"], 0.0)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, tok, Masker(), bool(ck.get("role_tail"))


def interpret(q, prev_frame=None):
    """질문 -> 해석 틀 (dict). prev_frame: 같은 대화의 직전 해석 틀 또는 None"""
    import torch
    from frame_model import decode, encode

    model, tok, masker, role_tail = _load()
    table = {}
    prev_txt = masker.prev_text(prev_frame, table)
    qm, table = masker.mask(q, table)
    ids, pos = encode(tok, prev_txt, qm, BLOCK_SIZE, role_tail)
    phs = [p for p in pos if p.startswith("[챔피언")]
    with torch.no_grad():
        x = torch.tensor([ids])
        ph = torch.tensor([[0, pos[p]] for p in phs], dtype=torch.long).reshape(-1, 2)
        out = model(x, torch.tensor([len(ids) - 1]), ph)
    return decode({k: v[0] for k, v in out.items() if k != "역할"}, list(zip(phs, out["역할"])), {"table": table})


if __name__ == "__main__":
    import json
    prev = None
    for q in sys.argv[1:] or ["나서스 템트리", "상대는 다리우스야", "아이번 vs 유미", "오늘 날씨 어때"]:
        prev = interpret(q, prev)
        print(q, "->", json.dumps(prev, ensure_ascii=False))
