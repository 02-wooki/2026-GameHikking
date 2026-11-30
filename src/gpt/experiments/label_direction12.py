"""실험 12 정답 붙이기: 최신 10개 패치(26-13~26-22, 평가용 — 학습에 안 씀)의 변경 줄 150개에 사람이 방향을 붙인다

표본: 최신 10개 패치 변경 줄 359개 중 무작위 150개 (숫자 줄·문장 줄 구분 없이 — 서비스에서는 모든 줄을 AI가 판정하므로)
  규칙 판정은 비교용으로만 함께 저장하고 화면에는 숨긴다
저장: data/direction12/gold.jsonl (누를 때마다 한 줄 추가, 같은 id는 마지막 값이 유효 -> 다시 고칠 수 있음)

실행 (프로젝트 루트):  python3.10 -m streamlit run src/gpt/experiments/label_direction12.py --server.port 8530
"""
import json
import random
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from direction_rule import rule_direction  # noqa: E402

GOLD = ROOT / "data" / "direction12" / "gold.jsonl"
TEST_PATCHES = 10
N_GOLD = 150
LABELS = {"상향": "더 강해짐", "하향": "더 약해짐", "조정": "섞임·구조 변경", "기타": "성능과 무관(버그·표시·효과음)"}


@st.cache_data
def sample():
    rows = [json.loads(l) for l in open(ROOT / "data" / "processed" / "patch_notes.jsonl", encoding="utf-8")]
    order = {r["patch"]: r["patch_order"] for r in rows}
    test = set(sorted(order, key=order.get)[-TEST_PATCHES:])
    lines = [{"id": f"{r['id']}#{i}", "patch": r["patch"], "champion": r["champion"], "text": c["text"],
              "rule": rule_direction(c)[0]} for r in rows if r["patch"] in test for i, c in enumerate(r["changes"])]
    return random.Random(12).sample(lines, N_GOLD)


def load_gold():
    if not GOLD.exists():
        return {}
    return {d["id"]: d for d in map(json.loads, GOLD.read_text(encoding="utf-8").splitlines()) if d.get("id")}


def save(x, label):
    GOLD.parent.mkdir(parents=True, exist_ok=True)
    with open(GOLD, "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": x["id"], "patch": x["patch"], "champion": x["champion"], "text": x["text"],
                            "방향": label, "rule": x["rule"]}, ensure_ascii=False) + "\n")


st.set_page_config(page_title="방향 정답 붙이기", layout="centered")
items = sample()
gold = load_gold()
todo = [x for x in items if x["id"] not in gold]
st.progress(len(gold.keys() & {x["id"] for x in items}) / len(items),
            text=f"{len(items) - len(todo)} / {len(items)}개 완료")

if "back" in st.session_state and st.session_state.back is not None:
    x = items[st.session_state.back]
elif todo:
    x = todo[0]
else:
    st.success("모두 끝났습니다. 고마워요! 채팅에 '정답 다 붙였어'라고 알려 주세요.")
    st.stop()

st.caption(f"{x['patch'].replace('-', '.')} 패치 · {x['champion']}")
st.markdown(f"### {x['text']}")
if x["id"] in gold:
    st.info(f"지금 정답: {gold[x['id']]['방향']} (다시 누르면 바뀝니다)")
cols = st.columns(4)
for col, (lab, desc) in zip(cols, LABELS.items()):
    if col.button(lab, help=desc, use_container_width=True, key=f"b_{lab}"):
        save(x, lab)
        st.session_state.back = None
        st.rerun()
st.caption("상향 = " + LABELS["상향"] + " · 하향 = " + LABELS["하향"] + " · 조정 = " + LABELS["조정"] + " · 기타 = " + LABELS["기타"])
st.caption("낮을수록 좋은 값(재사용 대기시간·소모량)은 줄면 상향. 애매하면 조정.")
done = [i for i, it in enumerate(items) if it["id"] in gold]
if done and st.button("← 방금 것 다시 보기", type="tertiary"):
    st.session_state.back = done[-1] if x["id"] not in gold else max([i for i in done if items[i]["id"] != x["id"]] or [done[-1]])
    st.rerun()
