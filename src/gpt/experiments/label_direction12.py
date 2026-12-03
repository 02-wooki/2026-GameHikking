"""실험 12 정답 붙이기: 최신 10개 패치(26-13~26-22, 평가용 — 학습에 안 씀)의 변경 줄 150개에 사람이 방향을 붙인다

표본: 최신 10개 패치 변경 줄 359개 중 무작위 150개 (숫자 줄·문장 줄 구분 없이 — 서비스에서는 모든 줄을 AI가 판정하므로)
  규칙 판정은 비교용으로만 함께 저장하고 화면에는 숨긴다
저장: <라벨 폴더>/gold_<이름>.jsonl — 사람마다 따로 (두 사람이 같은 150줄을 각자 붙여 일치율을 잼, 사용자 결정 11/30)
  누를 때마다 한 줄 추가, 같은 id의 줄은 칸별로 합침 -> 마지막 값이 유효, 다시 고칠 수 있음
  라벨 폴더 = 환경변수 GH_LABEL_DIR (파이: /home/sysadmin/gamehikking-labels), 없으면 data/direction12
  팀 암호: GH_LABEL_PASS_FILE 파일이 있으면 그 내용과 같아야 들어감 (파이 공개 주소용)
  이름: 주소의 ?who=<이름> 또는 첫 화면에서 입력
학습용 300줄 (12/3 추가, 사용자 결정 '영향·시기 정확도 + 사람 라벨링'):
  학습 구간(평가 10개 패치 제외)에서 규칙 v2가 못 하는 줄 200 + 규칙이 하는 줄(기타 제외) 100, 무작위(13)
  한 줄에 방향 -> (기타가 아니면) 영향·시기까지 한 번에. 저장: <라벨 폴더>/train_<이름>.jsonl
  두 사람이 나눠 붙임: 누가 붙였든 붙인 줄은 다른 사람 화면에서 건너뜀 (같은 줄을 둘이 동시에 보면 둘 다 저장될 수 있음 -> 합칠 때 처리)
  '모르겠어요': 한 명이 넘긴 줄은 다른 사람에게 나오고, 두 사람 모두 넘기면 빠짐 (그 줄은 규칙·선생님 라벨)
정답 150줄 두 단계 (화면 위 선택):
  1) 방향: 150줄에 상향/하향/조정/기타
  2) 영향·시기 덧붙이기: 방향을 이미 붙인 줄(기타 제외) 중 앞에서부터 50줄에 영향 부분(여러 개)과 시기를 나중에 추가
     -> {"id", "영향", "시기"}만 덧붙이므로 이미 붙인 방향은 그대로 유지

실행 (프로젝트 루트):  python3.10 -m streamlit run src/gpt/experiments/label_direction12.py --server.port 8530
파이 공개: deploy/deploy_label.sh -> https://game.wooki.cloud/label/  /  결과 받기: deploy/pull_labels.sh
"""
import hmac
import json
import os
import random
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from direction_rule import rule_direction  # noqa: E402

LABEL_DIR = Path(os.environ.get("GH_LABEL_DIR") or ROOT / "data" / "direction12")
PASS_FILE = os.environ.get("GH_LABEL_PASS_FILE")
TEST_PATCHES = 10
N_GOLD = 150
N_DETAIL = 50
N_TRAIN_MISS, N_TRAIN_RULE = 200, 100
LABELS = {"상향": "더 강해짐", "하향": "더 약해짐", "조정": "섞임·구조 변경", "기타": "성능과 무관(버그·표시·효과음)"}
ASPECTS = ["피해", "생존", "유지력", "기동성", "군중 제어", "사거리", "운용", "시야·기타"]   # gen_direction12.py와 같게
ASPECT_HELP = "생존 = 체력·방어·보호막 · 유지력 = 체력·마나 회복 · 기동성 = 이동·돌진 · 운용 = 재사용 대기시간·소모량·편의성"
TIMINGS = {"초반": "1레벨·기본값·낮은 스킬 레벨", "후반": "레벨당 증가량·높은 스킬 레벨", "전 구간": "어느 때나"}


@st.cache_data
def sample():
    rows = [json.loads(l) for l in open(ROOT / "data" / "processed" / "patch_notes.jsonl", encoding="utf-8")]
    order = {r["patch"]: r["patch_order"] for r in rows}
    test = set(sorted(order, key=order.get)[-TEST_PATCHES:])
    lines = [{"id": f"{r['id']}#{i}", "patch": r["patch"], "champion": r["champion"], "text": c["text"],
              "rule": rule_direction(c)[0]} for r in rows if r["patch"] in test for i, c in enumerate(r["changes"])]
    return random.Random(12).sample(lines, N_GOLD)


@st.cache_data
def train_sample():
    rows = [json.loads(l) for l in open(ROOT / "data" / "processed" / "patch_notes.jsonl", encoding="utf-8")]
    order = {r["patch"]: r["patch_order"] for r in rows}
    test = set(sorted(order, key=order.get)[-TEST_PATCHES:])
    lines = [{"id": f"{r['id']}#{i}", "patch": r["patch"], "champion": r["champion"], "text": c["text"],
              "rule": rule_direction(c)[0]} for r in rows if r["patch"] not in test for i, c in enumerate(r["changes"])]
    rng = random.Random(13)
    miss = rng.sample([x for x in lines if x["rule"] is None], N_TRAIN_MISS)
    ruled = rng.sample([x for x in lines if x["rule"] not in (None, "기타")], N_TRAIN_RULE)
    out = miss + ruled
    rng.shuffle(out)
    return out


GLOSSARY = """
- **A/B/C/D/E** (예: 60/85/110/135/160): 스킬 레벨 1~5일 때 값. 3개면 궁극기 레벨 1~3. 앞 숫자 = 초반, 뒤 숫자 = 후반
- **(+주문력의 X%) / (+추가 공격력의 X%)** = 계수: 아이템을 살수록 붙는 추가 피해. X가 커지면 상향, 후반에 크게 느껴짐
- **재사용 대기시간**: 스킬을 다시 쓸 때까지 기다리는 시간 → **줄면 상향** · **마나 소모량 / 마나 / 기력**(스킬 줄): 쓸 때 드는 비용 → **줄면 상향**
- **기본 체력·기본 방어력·기본 공격력** (기본 능력치): 1레벨 값 → 초반 · **체력 증가량·방어력 증가량**: 레벨업마다 느는 양 → 후반
- **방어력 감소 / 마법 저항력 감소**: 적의 방어를 깎는 효과 → 높으면 상향 · **받는 피해량 감소**: 내가 받는 피해를 줄임 → 높으면 상향
- **둔화·기절·속박·띄워 올리기·공포·도발·침묵**: 적을 느리게 하거나 못 움직이게 함 (= 군중 제어). 세지거나 길어지면 상향
- **몬스터 대상 / 미니언 대상**: 정글 몬스터·미니언에게만 적용 (정글·라인 정리 속도). 높으면 상향
- **보호막 흡수량**: 막아 주는 피해량 (생존) · **체력 회복량·재생**: 체력을 채우는 양 (유지력)
- **적중 시**: 맞혔을 때 · **기본 공격**: 평타 · **치명타**: 확률로 더 세게 때림 · **사거리**: 닿는 거리
- 값이 오르면서 다른 값이 내리거나, 작동 방식만 바뀌면 → **조정**. 그래도 모르겠으면 **모르겠어요** (찍지 않기)
"""


@st.cache_data
def skill_info():
    """(챔피언, 슬롯) -> (스킬 이름, 설명), 챔피언 -> 역할 (Data Dragon)"""
    info, roles = {}, {}
    for l in open(ROOT / "data" / "processed" / "champions.jsonl", encoding="utf-8"):
        c = json.loads(l)
        roles[c["name"]] = " · ".join(c.get("roles") or [])
        for sk in c["skills"]:
            info[(c["name"], "기본 지속 효과" if sk["slot"] == "패시브" else sk["slot"])] = (sk["name"], sk["description"])
    return info, roles


@st.cache_data
def slot_of():
    rows = [json.loads(l) for l in open(ROOT / "data" / "processed" / "patch_notes.jsonl", encoding="utf-8")]
    return {f"{r['id']}#{i}": c.get("slot") for r in rows for i, c in enumerate(r["changes"])}


def load_train_all():
    """모든 사람의 train_*.jsonl -> ({id: {칸..., "who"}}, {id: 넘긴 사람들})
    '모르겠어요'는 라벨과 따로 센다: 한 명이 넘긴 줄은 다른 사람에게 계속 나오고, 두 사람 모두 넘겨야 빠진다"""
    got, skips = {}, {}
    for f in sorted(LABEL_DIR.glob("train_*.jsonl")):
        who = f.stem[6:]
        for d in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
            if not d.get("id"):
                continue
            if d.get("모름"):
                skips.setdefault(d["id"], set()).add(who)
            else:
                got.setdefault(d["id"], {}).update(d, who=who)
                skips.get(d["id"], set()).discard(who)       # 넘겼다가 다시 와서 붙인 경우
    return got, skips


def md(t):
    """패치 문장을 마크다운에 그대로 보이게: ~(취소선)·*·_·$(수식) 등 특수 문자를 이스케이프"""
    return re.sub(r"([\\`*_~\[\]<>#|$])", r"\\\1", t)


def load_gold():
    if not GOLD.exists():
        return {}
    gold = {}
    for d in map(json.loads, GOLD.read_text(encoding="utf-8").splitlines()):
        if d.get("id"):
            gold.setdefault(d["id"], {}).update(d)      # 나중 줄이 덧붙이거나 고친 칸만 바꿈
    return gold


def append(d):
    GOLD.parent.mkdir(parents=True, exist_ok=True)
    with open(GOLD, "a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")


def save(x, label):
    append({"id": x["id"], "patch": x["patch"], "champion": x["champion"], "text": x["text"], "방향": label, "rule": x["rule"]})


def save_detail(x, aspects, timing):
    append({"id": x["id"], "영향": aspects, "시기": timing})

st.set_page_config(page_title="방향 정답 붙이기", layout="centered")


def gate():
    """팀 암호(파일이 있을 때만) -> 이름. 둘 다 통과하면 이름을 돌려줌"""
    if PASS_FILE and Path(PASS_FILE).exists() and not st.session_state.get("ok"):
        code = Path(PASS_FILE).read_text(encoding="utf-8").strip()
        got = st.text_input("팀 암호", type="password")
        if got and hmac.compare_digest(got.strip(), code):
            st.session_state.ok = True
            st.rerun()
        if got:
            st.error("암호가 다릅니다.")
        st.stop()
    who = re.sub(r"[^가-힣A-Za-z0-9_-]", "", st.query_params.get("who", ""))[:20]
    if not who:
        st.markdown("### 패치 변경 방향 정답 붙이기")
        name = st.text_input("이름 (영문·한글, 사람마다 다르게. 다음에 같은 이름으로 들어오면 이어서 합니다)")
        if st.button("시작", type="primary", disabled=not name.strip()):
            st.query_params["who"] = re.sub(r"[^가-힣A-Za-z0-9_-]", "", name)[:20]
            st.rerun()
        st.stop()
    return who


WHO = gate()
GOLD = LABEL_DIR / f"gold_{WHO}.jsonl"
with st.expander(f"👤 {WHO} · 처음이면 읽어 주세요"):
    st.markdown(
        "- 리그 오브 레전드 패치노트의 변경 한 줄을 보고, **그 챔피언이 강해졌는지 약해졌는지** 고릅니다.\n"
        "- **상향** = 더 강해짐 · **하향** = 더 약해짐 · **조정** = 강해진 면과 약해진 면이 섞이거나 애매함 · "
        "**기타** = 성능과 무관(버그 수정·시각/음향 효과·툴팁)\n"
        "- 재사용 대기시간·마나 소모량처럼 **낮을수록 좋은 값은 줄면 상향**입니다. 피해량·지속시간은 늘면 상향.\n"
        "- **지금 할 것은 '학습용 300줄'** 입니다 (정답 150줄은 끝남). 방향을 고르고, 기타가 아니면 영향 부분(여러 개)과 시기까지 고르면 저장됩니다. "
        "두 사람이 나눠 붙이므로 다른 사람이 붙인 줄은 나오지 않습니다.\n"
        "- 영향 = 이 변경이 챔피언의 어떤 면을 바꾸는지 (피해량 → 피해, 체력·방어력·보호막 → 생존, 체력·마나 회복 → 유지력, 이동·돌진 → 기동성, "
        "기절·둔화 등 → 군중 제어, 재사용 대기시간·소모량·편의성 → 운용). 시기 = 그 효과가 크게 느껴지는 때 "
        "(기본값·1레벨·낮은 스킬 레벨 → 초반, 레벨당 증가량·높은 스킬 레벨 → 후반, 고르게 → 전 구간).\n"
        "- 검색하지 말고 문장만 보고 판단해 주세요.\n"
        "- 누르는 즉시 저장됩니다. 창을 닫아도 같은 이름으로 다시 들어오면 이어서 나옵니다. 잘못 눌렀으면 '← 방금 것 다시 보기'.\n"
        f"- 이 주소를 즐겨찾기하면 이름 입력 없이 바로 들어옵니다 (`?who={WHO}`).")
items = sample()
gold = load_gold()
TRAIN = LABEL_DIR / f"train_{WHO}.jsonl"
mode = st.radio("단계", ["학습용 300줄", "정답: 방향", "정답: 영향·시기"], horizontal=True, label_visibility="collapsed")


def train_page():
    titems = train_sample()
    got, skips = load_train_all()
    labeled = lambda x: "방향" in got.get(x["id"], {}) and (got[x["id"]]["방향"] == "기타" or "시기" in got[x["id"]])
    both_skipped = lambda x: len(skips.get(x["id"], ())) >= 2
    done = lambda x: labeled(x) or both_skipped(x)
    todo = [x for x in titems if not done(x) and WHO not in skips.get(x["id"], ())]
    finished = sum(done(x) for x in titems)
    mine = sum(1 for x in titems if labeled(x) and got[x["id"]].get("who") == WHO)
    my_skip = sum(1 for x in titems if WHO in skips.get(x["id"], ()) and not done(x))
    st.progress(finished / len(titems), text=f"둘이 합쳐 {finished} / {len(titems)}줄 · 내가 붙인 줄 {mine}"
                + (f" · 내가 넘겨 상대 차례인 줄 {my_skip}" if my_skip else ""))
    st.caption("두 사람이 나눠 붙입니다. 다른 사람이 붙인 줄은 건너뜁니다. 한 사람이 넘긴 줄은 다른 사람에게 나오고, 둘 다 넘기면 빠집니다.")
    if st.session_state.get("tback"):
        x = next(it for it in titems if it["id"] == st.session_state.tback)
    elif todo:
        x = todo[0]
    elif finished < len(titems):
        st.info(f"내 차례인 줄은 다 했어요. 남은 {len(titems) - finished}줄은 내가 넘긴 줄이라 다른 사람 차례입니다.")
        return
    else:
        st.success(f"300줄 모두 끝났습니다 (둘 다 넘긴 줄 {sum(both_skipped(x) for x in titems)}줄). "
                   "고마워요! 채팅에 '학습용 다 붙였어'라고 알려 주세요.")
        return
    cur = got.get(x["id"], {})
    info, roles = skill_info()
    st.caption(f"{x['patch'].replace('-', '.')} 패치 · {md(x['champion'])}" + (f" ({roles[x['champion']]})" if roles.get(x["champion"]) else ""))
    st.markdown(f"### {md(x['text'])}")
    sk = info.get((x["champion"], slot_of().get(x["id"])))
    if sk:
        st.caption(f"💡 이 스킬({md(sk[0])}): {md(sk[1][:300])}")
    with st.expander("📖 용어 풀이 (롤을 잘 몰라도 돼요)"):
        st.markdown(GLOSSARY)
    if len(skips.get(x["id"], ())) == 1 and WHO not in skips[x["id"]]:
        st.caption("다른 사람이 '모르겠어요'로 넘긴 줄이에요.")
    if cur.get("방향"):
        st.info(f"지금 저장된 답: {cur['방향']}" + (f" · 영향 {cur.get('영향')} · 시기 {cur['시기']}" if "시기" in cur else "")
                + " (다시 고르면 바뀝니다)")
    pick = st.session_state.get(f"tdir_{x['id']}")
    cols = st.columns(4)
    for col, lab in zip(cols, LABELS):
        if col.button(lab, use_container_width=True, key=f"tb_{lab}", type="primary" if pick == lab else "secondary"):
            if lab == "기타":
                with open(TRAIN, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": x["id"], "patch": x["patch"], "champion": x["champion"], "text": x["text"],
                                        "방향": "기타", "영향": [], "시기": "", "rule": x["rule"]}, ensure_ascii=False) + "\n")
                st.session_state.tback = None
            else:
                st.session_state[f"tdir_{x['id']}"] = lab
            st.rerun()
    st.caption("상향 = " + LABELS["상향"] + " · 하향 = " + LABELS["하향"] + " · 조정 = " + LABELS["조정"] + " · 기타 = " + LABELS["기타"]
               + " · 낮을수록 좋은 값(재사용 대기시간·소모량)은 줄면 상향")
    if pick:
        asp = st.pills("영향 부분 (여러 개 가능)", ASPECTS, selection_mode="multi", default=cur.get("영향") or [],
                       key=f"tasp_{x['id']}")
        st.caption(ASPECT_HELP)
        st.write(f"방향 **{pick}** · 시기를 누르면 저장하고 넘어갑니다")
        tc = st.columns(3)
        for col, lab in zip(tc, TIMINGS):
            if col.button(lab, use_container_width=True, key=f"tt_{lab}", disabled=not asp):
                with open(TRAIN, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": x["id"], "patch": x["patch"], "champion": x["champion"], "text": x["text"],
                                        "방향": pick, "영향": list(asp), "시기": lab, "rule": x["rule"]}, ensure_ascii=False) + "\n")
                st.session_state.tback = None
                st.rerun()
        st.caption(" · ".join(f"{k} = {v}" for k, v in TIMINGS.items()))
    if st.button("🤔 모르겠어요 (건너뛰기)", key="t_skip"):
        with open(TRAIN, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": x["id"], "모름": True}, ensure_ascii=False) + "\n")
        st.session_state.tback = None
        st.rerun()
    st.caption("찍어서 붙이면 오히려 학습이 나빠져요. 헷갈리면 건너뛰어도 괜찮아요 (그 줄은 AI 라벨을 씁니다).")
    mine_ids = [it["id"] for it in titems if got.get(it["id"], {}).get("who") == WHO and labeled(it)]
    if mine_ids and st.button("← 내가 방금 붙인 것 다시 보기", type="tertiary"):
        prev = [i for i in mine_ids if i != x["id"]]
        st.session_state.tback = (prev or mine_ids)[-1]
        st.rerun()


def direction_page():
    todo = [x for x in items if "방향" not in gold.get(x["id"], {})]
    st.progress((len(items) - len(todo)) / len(items), text=f"{len(items) - len(todo)} / {len(items)}개 완료")
    if st.session_state.get("back") is not None:
        x = items[st.session_state.back]
    elif todo:
        x = todo[0]
    else:
        st.success("방향은 모두 끝났습니다. 고마워요! 채팅에 '정답 다 붙였어'라고 알려 주세요.")
        return
    st.caption(f"{x['patch'].replace('-', '.')} 패치 · {md(x['champion'])}")
    st.markdown(f"### {md(x['text'])}")
    if "방향" in gold.get(x["id"], {}):
        st.info(f"지금 정답: {gold[x['id']]['방향']} (다시 누르면 바뀝니다)")
    cols = st.columns(4)
    for col, lab in zip(cols, LABELS):
        if col.button(lab, use_container_width=True, key=f"b_{lab}"):
            save(x, lab)
            st.session_state.back = None
            st.rerun()
    st.caption("상향 = " + LABELS["상향"] + " · 하향 = " + LABELS["하향"] + " · 조정 = " + LABELS["조정"] + " · 기타 = " + LABELS["기타"])
    st.caption("낮을수록 좋은 값(재사용 대기시간·소모량)은 줄면 상향. 애매하면 조정.")
    done = [i for i, it in enumerate(items) if "방향" in gold.get(it["id"], {})]
    if done and st.button("← 방금 것 다시 보기", type="tertiary"):
        st.session_state.back = done[-1] if "방향" not in gold.get(x["id"], {}) else \
            max([i for i in done if items[i]["id"] != x["id"]] or [done[-1]])
        st.rerun()


def detail_page():
    pool = [x for x in items if gold.get(x["id"], {}).get("방향") in ("상향", "하향", "조정")][:N_DETAIL]
    if not pool:
        st.info("방향을 먼저 붙여 주세요. 방향을 붙인 줄(기타 제외)에 영향·시기를 덧붙입니다.")
        return
    todo = [x for x in pool if "시기" not in gold[x["id"]]]
    st.progress((len(pool) - len(todo)) / N_DETAIL, text=f"{len(pool) - len(todo)} / {N_DETAIL}개 완료 (방향 붙인 줄 중 앞에서부터)")
    if st.session_state.get("dback") is not None:
        x = pool[st.session_state.dback]
    elif todo:
        x = todo[0]
    else:
        st.success("지금까지 방향을 붙인 줄은 모두 끝났습니다." if len(pool) < N_DETAIL else "영향·시기 50줄 모두 끝났습니다. 고마워요!")
        return
    g = gold[x["id"]]
    st.caption(f"{x['patch'].replace('-', '.')} 패치 · {md(x['champion'])} · 방향: **{g['방향']}**")
    st.markdown(f"### {md(x['text'])}")
    if "시기" in g:
        st.info(f"지금 정답: 영향 {g.get('영향')}, 시기 {g['시기']} (다시 저장하면 바뀝니다)")
    asp = st.pills("영향 부분 (여러 개 가능)", ASPECTS, selection_mode="multi", default=g.get("영향") or [],
                   key=f"asp_{x['id']}")
    st.caption(ASPECT_HELP)
    st.write("시기를 누르면 저장하고 넘어갑니다")
    cols = st.columns(3)
    for col, lab in zip(cols, TIMINGS):
        if col.button(lab, use_container_width=True, key=f"t_{lab}", disabled=not asp):
            save_detail(x, list(asp), lab)
            st.session_state.dback = None
            st.rerun()
    st.caption(" · ".join(f"{k} = {v}" for k, v in TIMINGS.items()))
    done = [i for i, it in enumerate(pool) if "시기" in gold[it["id"]]]
    if done and st.button("← 방금 것 다시 보기", type="tertiary"):
        st.session_state.dback = done[-1] if "시기" not in g else \
            max([i for i in done if pool[i]["id"] != x["id"]] or [done[-1]])
        st.rerun()


if mode == "학습용 300줄":
    train_page()
elif mode == "정답: 방향":
    direction_page()
else:
    detail_page()
