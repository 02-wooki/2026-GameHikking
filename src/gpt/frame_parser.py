# src/gpt/frame_parser.py
"""MiniGPT 질문 해석기 (실험 11, 서비스 연결용)

interpret(질문, 이전 틀) -> 해석 틀 (exp11_frame_spec.md 3장: 범위·의도·챔피언 역할·스킬·라인·...)
  - 모델: 실험 11j (pretrain_v4 몸통 + 분류 머리, 맞대결 역할 포함, run6 약점 보강). 생성이 아니라 칸마다 고르기만 한다.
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

CKPT = ROOT / "checkpoints" / "minigpt_frame11j.pt"   # 서비스 해석 모델 (12/7: run6 약점 보강, 보정 포함 실제 67개 86.6%·새 15개 80.0%·Claude 보류 79개 84.8%)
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


# ---------------- 모델 뒤 보정 (12/7, 사용자 시연에서 나온 실패) ----------------
# 모델(11h)은 '난이도'를 '쉬운'이 그대로 있을 때만 잡고('난이도 낮은', '안 어려운', '초보' X),
# 조건만 덧붙이는 이어지는 질문('난이도 낮은 걸로')을 사이트밖으로 보냄. 이름 사전처럼 낱말로 정해지는 칸은 규칙으로 채운다.
import re  # noqa: E402

EASY_RE = re.compile(r"(난이도|난도)\s*(가|이|는)?\s*(낮|쉬|쉽|안\s*어려|안\s*높|별로\s*안)|안\s*어려운|어렵지\s*않|쉬운|쉬움|쉬워|"
                     r"초보|입문|뉴비|롤린이|롤\s*처음|처음\s*하는|간단한|조작(이)?\s*(쉬|간단|어렵지)")
COND_RE = re.compile(r"(걸로|것으로|거로|으로|로|중에서|중에|만|위주로?)\s*(추천)?\s*(해\s*줘|해줘|줘|부탁)?[?？!. ]*$")
ROLE_WORDS = {"탱커": "탱커", "탱": "탱커", "전사": "전사", "브루저": "전사", "마법사": "마법사", "메이지": "마법사",
              "암살자": "암살자", "암살": "암살자", "원딜": "원딜", "원거리": "원딜", "서포터": "서포터", "서폿": "서포터"}
LANE_WORDS = {"탑": "탑", "정글": "정글", "미드": "미드", "원딜": "원딜", "바텀": "원딜", "봇": "원딜", "서폿": "서폿", "서포터": "서폿"}


REC_CUE = re.compile(r"추천|할까|뭐\s*하|뭐\s*할|골라|픽|고를|할\s*만|챔|캐릭|메타|티어|셈|쎔|센\s|사기|꿀|좋은|좋음|좋아|"
                     r"정해|이기|점수|올리|랭|롤|게임|뭐\s*있|역할군|라인")
# 봇 정체를 묻는 말('넌 누구냐') -> 사이트 안내. 학습 데이터에서는 이런 사이트밖 줄을 뺐지만(frame11_validate BOT_ID) 모델이 아직 사이트밖으로 봄
BOT_ID_RE = re.compile(r"(^|\s)(너|넌|니|당신)\s*(는|가|은)?\s*(누구|뭐야|뭐냐|뭐임|정체|뭐하는|뭔데|사람|AI|ai|봇)|누가\s*(너를?|널)?\s*만들")
FOLLOW_RE = re.compile(r"이기|상대|라인전|카운터|템|빌드|스킬|콤보|패치|상향|하향|너프|버프|좋아|세|약해|강해|승률|룬|어떻게|팁")
FOLLOW_INTENT = [(r"이기|상대|라인전|카운터|팁|어떻게", ["상대법"]), (r"템|빌드", ["템트리"]), (r"스킬|콤보", ["스킬"]),
                 (r"패치|상향|하향|너프|버프", ["패치"]), (r"좋아|세|약해|강해|승률", ["성능"])]


def fix_roles(q, f):
    """두 챔피언이 나·상대로 나왔을 때, 문장에 '상대 X'·'X 상대로'처럼 상대 표시가 한쪽에만 있으면 그쪽을 상대로 고친다
    (11h·11j 공통 버릇: 'X 템트리 상대 Y' -> 11h 둘 다 상대, 11j 둘 다 나 또는 뒤바뀜. 12/7 Claude 점검 질문 80개에서 확인)"""
    import search as S
    ch = f.get("챔피언") or []
    if len(ch) != 2 or not {c["역할"] for c in ch} <= {"나", "상대"}:
        return f
    t = S.normalize(q)
    def enemy(n):
        e = re.escape(n)
        return bool(re.search(r"(상대|적|적군)\s*(는|은|이|가)?\s*(챔프?|챔피언)?\s*" + e, t)
                    or re.search(e + r"\s*(이|가|를|을)?\s*(상대로|상대(?!법)|나왔|만나|만났|맞라인)", t))
    marks = [enemy(c["이름"]) for c in ch]
    if marks.count(True) != 1:
        return f
    return dict(f, 챔피언=[dict(c, 역할="상대" if m else "나") for c, m in zip(ch, marks)])


def refine(q, prev, f):
    """모델 틀 f를 낱말 규칙으로 보정. 챔피언이 나온 질문(템트리·상대법 …)은 역할 가르기만 하고 나머지는 건드리지 않는다"""
    import search as S
    f = fix_roles(q, f)
    if f.get("범위") == "사이트밖" and BOT_ID_RE.search(q):
        return dict(f, 범위="롤", 의도=["안내"], 이어받음=False)
    if S.find_champion(S.normalize(q)):                 # 질문에 챔피언이 직접 나오면 모델 판단을 그대로
        return f
    f = dict(f)
    easy = bool(EASY_RE.search(q))
    lane = next((v for w, v in LANE_WORDS.items() if w in q), None)
    has_cond = easy or lane or any(w in q for w in ROLE_WORDS)
    short = len(q.replace(" ", "")) <= 15
    if prev and prev.get("범위", "롤") == "롤" and prev.get("의도") and short:
        lost = f.get("범위") != "롤" or not f.get("의도") or (prev.get("챔피언") and not f.get("챔피언"))
        # ① 조건만 덧붙인 이어지는 질문 ('난이도 낮은 걸로', '탑으로', '탱커 중에서'): 앞 틀을 이어받고 새 조건만 덮어씀
        if has_cond and (lost or COND_RE.search(q)):
            g = dict(prev)
            for k in ("라인", "역할군", "난이도"):
                if f.get(k):
                    g[k] = f[k]
            if lane and not f.get("라인"):
                g["라인"] = lane
            g.update(범위="롤", 이어받음=True)
            f = g
        # ② 챔피언 대화에서 이어진 짧은 롤 질문을 사이트밖으로 보낸 경우 ('야스오 템트리' -> '쉽게 이기는 법')
        elif prev.get("챔피언") and lost and FOLLOW_RE.search(q):
            g = dict(prev)
            g.update(범위="롤", 이어받음=True, 의도=next((v for k, v in FOLLOW_INTENT if re.search(k, q)), prev["의도"]))
            f = g
    # ② 난이도: '난이도 낮은', '안 어려운', '초보' … -> 쉬움. 추천 질문이 아니었으면 추천으로
    if easy and f.get("범위") in ("롤", "사이트밖", None):
        f["난이도"] = "쉬움"
        if f.get("범위") != "롤" or not f.get("의도"):
            f["범위"], f["의도"] = "롤", ["추천"]
    # ③ 추천 단서가 하나도 없는 짧은 잡담을 추천으로 본 경우 ('반가워' -> 추천) -> 사이트밖
    #    (11j: 추천 학습 줄을 크게 늘린 부작용. 앞 질문이 추천이면 '하나만'처럼 단서 없는 조건 질문이 있으므로 제외)
    prev_rec = bool(prev and "추천" in (prev.get("의도") or []))
    if (f.get("범위") == "롤" and (f.get("의도") or [None])[0] == "추천" and not f.get("챔피언") and not prev_rec
            and not easy and not has_cond and not REC_CUE.search(q)):
        f = dict(f, 범위="사이트밖", 의도=[], 역할군=None, 라인=None, 난이도=None, 개수=None, 이어받음=False)
    return f


def interpret(q, prev_frame=None, use_rules=True):
    """질문 -> 해석 틀 (dict). prev_frame: 같은 대화의 직전 해석 틀 또는 None. use_rules=False면 모델 출력 그대로"""
    f = _interpret_model(q, prev_frame)
    return refine(q, prev_frame, f) if use_rules else f


def _interpret_model(q, prev_frame=None):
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
