# src/rag/frame_answer.py
"""해석 틀 -> 답변 (실험 11 서비스 연결)

MiniGPT 해석기(src/gpt/frame_parser.py)가 낸 틀을 받아, 의도마다 답 조각을 만들어 이어 붙인다.
  - 의도 1~3개 = 근거 여러 개를 한 번에 ("나서스 템트리랑 상대법" -> 템트리 조각 + 상대법 조각)
  - 맞대결 (누가 나인지 문장에 없음, "이즈 vs 다리우스") -> 양쪽 방향의 템트리·상대법을 모두
  - 범위 사이트밖 -> 정중히 거절 / 데이터밖 -> 데이터 범위 안내
    안전장치: 데이터밖인데 챔피언이 있으면 거절하지 않고 규칙 답에 안내를 붙인다
    (실제 질문에서 모델이 '티모 Q 정보' 같은 정상 질문을 데이터밖으로 본 적이 있음 -> 엉뚱한 거절보다 관련 정보가 낫다)
  - 의도 조각을 만들 수 없으면(필요한 챔피언 없음 등) 그 조각만 규칙 답(search.answer)으로 대신한다
답 문장은 지금처럼 데이터(패치노트·Data Dragon·상위권 경기 집계)를 그대로 옮긴다. 생성하지 않는다.
"""
import re

import directions as D
import recommend as R
import search as S

POS = {"탑": "TOP", "정글": "JUNGLE", "미드": "MIDDLE", "원딜": "BOTTOM", "서폿": "UTILITY"}
ROLE_EN = {"탱커": "Tank", "전사": "Fighter", "마법사": "Mage", "암살자": "Assassin", "원딜": "Marksman", "서포터": "Support"}
MIN_MATCH = 10                      # 맞대결 승률을 보여 줄 최소 경기 수 (recommend와 같은 기준)
HISTORY_MAX = 8                     # 패치 이력을 보여 줄 최대 패치 수

OFF_SITE = ("저는 리그 오브 레전드의 **패치노트·챔피언·아이템·템트리** 질문에 답하는 챗봇이라, 이 질문에는 답하기 어려워요.\n\n"
            "예: '아리 스킬 알려줘', '상대 다리우스, 나 나서스 탑 템트리', '잭스 최근 패치 왜 바뀌었어?'")
OFF_DATA = ("이 질문에 답할 데이터가 없어요. 이 챗봇이 가진 데이터는 다음과 같습니다.\n"
            "- 공식 패치노트 13.1 ~ 최신 (앞으로의 패치 예측은 할 수 없어요)\n"
            "- Data Dragon 챔피언·스킬·아이템 정보 (스킬 상호작용·세부 판정은 없어요)\n"
            "- 한국 서버 상위권 경기의 아이템 구매율·승률 집계\n"
            "- 룬·프로 대회·소환사 전적은 아직 없어요")
GUIDE = ("이렇게 물어볼 수 있어요.\n"
         "- **챔피언·스킬**: '아리', '아트록스 W 쿨', '마이 궁 뭐야'\n"
         "- **패치 변경**: '잭스 13.1 패치 왜 바뀌었어?', '카이사 최근에 너프됐어?', '나서스 궁 변경 이력'\n"
         "- **템트리·상대법**: '상대 다리우스, 나 나서스 탑 템트리', '이즈 vs 다리우스' (나·상대를 안 적으면 양쪽 다)\n"
         "- **아이템**: '몰왕 조합법', '징수의 총 가격'\n"
         "- **챔피언 추천**: '탱커 추천해줘', '롤 처음인데 미드 쉬운 챔'\n"
         "앞 질문에 이어서 '상대는 베인이야', 'Q는?'처럼 짧게 물어도 돼요.")


def _j(word, a, b):
    """받침 있으면 a, 없으면 b ('이즈리얼을', '아리를')"""
    ch = word[-1] if word else ""
    return a if "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 else b


def _names(f, *roles):
    return [c["이름"] for c in f.get("챔피언") or [] if c["역할"] in roles]


def _base(q, f, intent):
    """규칙 해석(키워드·스탯 단어·패치 번호 등)을 바탕으로, 틀이 정한 칸을 덮어쓴 Parsed"""
    P = S.parse(q)
    P.intent, P.why, P.patch_auto = intent, intent == "이유", False
    names = _names(f, "대상", "나", "맞대결", "상대")
    P.champion = names[0] if names else P.champion
    sk = f.get("스킬")
    P.slot = sk if sk in S.SLOT_LABEL else (None if sk == "전체" else P.slot)
    if f.get("아이템"):
        P.item = f["아이템"]
    t = f.get("시점")
    if t and t not in ("최신", "이력"):
        m = re.fullmatch(r"(\d{2})\.(\d{1,2})", t)
        p = f"{m[1]}-{int(m[2]):02d}" if m else t.replace(".", "-")
        if p in S.ALL_PATCHES:
            P.patch = p
        else:
            P.patch, P.patch_unknown = None, t
    elif P.patch and P.patch not in S.ALL_PATCHES:
        P.patch = None
    if t == "최신" or not t:
        P.patch = P.patch if t != "최신" else None
    return P


def _rule_section(P, mode, selector):
    """search.answer를 Parsed로 불러 조각 하나 (패치·스킬·능력치·아이템·개요)"""
    S.auto_patch(P)
    return S.answer(P, mode=mode, selector=selector)


def _history(champ, slot):
    recs = [r for r in S.BY_CHAMP.get(champ, [])
            if not slot or any(c["slot"] == slot for c in r["changes"])][:HISTORY_MAX]
    if not recs:
        return {"answer": f"{champ}{' ' + S.SLOT_LABEL[slot] if slot else ''}의 패치 변경 기록이 없습니다 (13.1~최신)."}
    lines = [f"**{champ}{' ' + S.SLOT_LABEL[slot] if slot else ''} 패치 변경 이력** (최신순, 최대 {HISTORY_MAX}개 패치)"]
    for r in recs:
        ch = [c for c in r["changes"] if not slot or c["slot"] == slot]
        sm = D.summary(r, ch)
        lines.append(f"\n**{S.patch_label(r['patch'])}**" + (f" · {sm.replace('변경 방향: ', '')}" if sm else ""))
        lines += [D.line(r, c) for c in ch]
    total = len([r for r in S.BY_CHAMP.get(champ, []) if not slot or any(c["slot"] == slot for c in r["changes"])])
    if total > len(recs):
        lines.append(f"\n_전체 {total}개 패치 중 최근 {len(recs)}개만 보여 드렸습니다._")
    lines.append("\n" + D.NOTE)
    return {"answer": "\n".join(lines), "sources": [r["url"] for r in recs[:3]]}


def _pos(f):
    return POS.get(f.get("라인"))


def _build(f, mine, enemy):
    r = R.recommend_for(mine, enemy, _pos(f))
    return {"answer": R.to_markdown(r), "build": r if r["ok"] else None}


def _matchup(mine, enemy, pos=None):
    """mine이 enemy를 상대할 때: 상위권 맞대결 승률 + 상대 피해 성향 + Data Dragon 팁"""
    champs, _, stats, _ = R.data()
    lines = [f"**{mine} vs {enemy} 상대법**"]
    by_pos = stats["champions"].get(mine, {})
    p = pos if pos in by_pos else (max(by_pos, key=lambda k: by_pos[k]["games"]) if by_pos else None)
    m = next((x for x in by_pos[p]["matchups"] if x["opponent"] == enemy), None) if p else None
    if m and m["games"] >= MIN_MATCH:
        lines.append(f"- 상위권 맞대결 ({R.POS_KO.get(p, p)}): {m['games']}경기, {mine} 승률 **{m['win'] * 100:.0f}%**")
    else:
        lines.append(f"- 상위권 경기에서 {mine} vs {enemy} 맞대결은 {MIN_MATCH}판 미만이라 승률은 보여 드리지 않아요.")
    kind, why = R.damage_type(enemy)
    lines.append(f"- {enemy}: **{kind} 피해** 위주 ({why})")
    et = champs.get(enemy, {}).get("enemytips") or []
    at = champs.get(mine, {}).get("allytips") or []
    if et:
        lines.append(f"\n**{enemy}{_j(enemy, '을', '를')} 상대할 때** (Data Dragon 팁)")
        lines += [f"- {t}" for t in et[:3]]
    if at:
        lines.append(f"\n**{mine}{'로' if mine and '가' <= mine[-1] <= '힣' and (ord(mine[-1]) - 0xAC00) % 28 == 8 else _j(mine, '으로', '로')} 플레이할 때** (Data Dragon 팁)")
        lines += [f"- {t}" for t in at[:2]]
    return {"answer": "\n".join(lines), "icon": champs.get(enemy, {}).get("icon")}


FIT_MIN_GAMES = 20                  # 포지션을 보여 줄 최소 경기 수
FIT_MIN_ITEM = 15                   # 아이템을 산 판 승률을 보여 줄 최소 판 수


def _fit(champ, item, pos=None):
    """'마이 몰왕 괜찮음?' — 챔피언 x 아이템 궁합: 상위권 경기에서 그 챔피언이 그 아이템을 얼마나 사고, 산 판 승률은 어땠나 (12/8)"""
    _, items, stats, _ = R.data()
    by_pos = stats["champions"].get(champ, {})
    if not by_pos:
        return {"answer": f"상위권 경기에서 {champ} 데이터가 부족해 {item} 궁합은 보여 드릴 수 없어요."}
    poss = [pos] if pos in by_pos else sorted((p for p in by_pos if by_pos[p]["games"] >= FIT_MIN_GAMES),
                                              key=lambda p: -by_pos[p]["games"])[:2]
    if not poss:
        poss = [max(by_pos, key=lambda p: by_pos[p]["games"])]
    vers = ", ".join(sorted(stats.get("versions", {})))
    lines = [f"**{champ} × {item}** — 한국 서버 마스터 이상 솔로랭크 집계 (게임 버전 {vers})"]
    icon = None
    for p in poss:
        st = by_pos[p]
        pk = R.POS_KO.get(p, p)
        lst = st["items"] + st.get("boots", [])
        ranked = sorted(st["items"], key=lambda x: -x["pick"])
        x = next((x for x in lst if x["name"] == item), None)
        head = f"\n**{pk}** ({st['games']}경기, {champ} 평균 승률 {st['win'] * 100:.1f}%)"
        if not x:
            top = ", ".join(f"{y['name']} {y['pick'] * 100:.0f}%" for y in ranked[:3])
            lines += [head, f"- {item}{_j(item, '은', '는')} 상위권 {champ} {pk}의 자주 사는 아이템 목록에 없어요 (거의 안 삼).",
                      f"- 대신 많이 사는 아이템: {top}"]
            continue
        n = round(st["games"] * x["pick"])
        rank = next((i + 1 for i, y in enumerate(ranked) if y["name"] == item), None)
        rank_txt = f", 완성 아이템 중 구매율 {rank}위" if rank else ""
        lines += [head, f"- 구매율 **{x['pick'] * 100:.0f}%** (약 {n}판{rank_txt})"]
        if n >= FIT_MIN_ITEM:
            d = (x["win"] - st["win"]) * 100
            how = "평균보다 높음" if d >= 2 else "평균보다 낮음" if d <= -2 else "평균과 비슷"
            lines.append(f"- 산 판 승률 **{x['win'] * 100:.1f}%** → {how} ({d:+.1f}%p)")
        else:
            lines.append(f"- 산 판이 {FIT_MIN_ITEM}판 미만이라 승률은 보여 드리지 않아요.")
        better = [y for y in ranked[:5] if y["name"] != item and round(st["games"] * y["pick"]) >= FIT_MIN_ITEM]
        if better:
            lines.append("- 같은 포지션 많이 사는 아이템: " + ", ".join(f"{y['name']} {y['pick'] * 100:.0f}% (승률 {y['win'] * 100:.0f}%)"
                                                             for y in better[:3]))
        if icon is None and x.get("id") in items:
            icon = items[x["id"]].get("icon")
    lines.append("\n_산 판 승률은 상관관계예요. 게임이 길어질수록 아이템을 더 사기 때문에, 늦게 사는 아이템일수록 승률이 달라질 수 있어요._")
    return {"answer": "\n".join(lines), "icon": icon}


# '스킬 다 알려줘'·'스킬이 머야': 슬롯 없는 스킬 질문에서 키워드로 안 쓸 말 (12/8 파이 로그: 아우솔 -> W 하나만, 아리 스킬 전부 -> E)
SKILL_ALL_WORDS = {"전부", "다", "머야", "뭐야", "뭐임", "뭐있음", "뭐있어", "전체", "모두", "싹다", "알려줘", "뭔데", "뭐지", "목록"}
LANE_WORDS = ["탑", "정글", "미드", "원딜", "바텀", "봇", "서폿", "서포터"]
PATCH_WORDS = re.compile(r"패치|상향|하향|너프|버프|바뀌|바꼈|변경|수정|리워크|롤백|\d+\.\d+")
HASTE_RE = re.compile(r"쿨|가속|쿨감|쿨타임|재사용")


def _haste(champ, pos=None):
    """'X Q 쿨 줄이는 템': 상위권 X가 산 아이템 중 스킬 가속이 붙은 것 (구매율 순) (12/8)"""
    champs, items, stats, _ = R.data()
    by_pos = stats["champions"].get(champ, {})
    ps = [pos] if pos in by_pos else sorted(by_pos, key=lambda k: -by_pos[k]["games"])[:1]
    lines = [f"**{champ} 스킬 가속(쿨감) 아이템**"]
    for p in ps:
        st = by_pos[p]
        rows = []
        for x in st["items"]:
            it = items.get(str(x["id"])) or {}
            m = re.search(r"스킬 가속 (\d+)", it.get("stats") or "")
            if m:
                rows.append((x, int(m[1])))
        lines.append(f"\n상위권 {R.POS_KO.get(p, p)} {st['games']}경기 기준 (구매율 순)")
        lines += [f"- **{x['name']}** · 스킬 가속 {h} · 구매율 {x['pick'] * 100:.0f}%" for x, h in rows[:5]] or ["- 스킬 가속 아이템을 산 기록이 적어요."]
    if not ps:
        lines.append("- 상위권 경기 데이터가 부족합니다.")
    lines.append("\n_스킬 가속 100 = 재사용 대기시간 50% 감소. 궁극기 가속은 궁극기에만 붙어요._")
    return {"answer": "\n".join(lines), "icon": champs.get(champ, {}).get("icon")}


def _solo_tips(champ, as_enemy, pos=None):
    """상대 한쪽만 / 나 한쪽만 있는 상대법: 팁 + 상위권 맞대결에서 강한·약한 상대"""
    champs, _, stats, _ = R.data()
    c = champs.get(champ, {})
    tips = c.get("enemytips" if as_enemy else "allytips") or []
    lines = [f"**{champ} {'상대법' if as_enemy else '플레이 팁'}** (Data Dragon 팁)"] + [f"- {t}" for t in tips[:3]]
    by_pos = stats["champions"].get(champ, {})
    if by_pos:
        p = pos if pos in by_pos else max(by_pos, key=lambda k: by_pos[k]["games"])
        ms = [x for x in by_pos[p]["matchups"] if x["games"] >= MIN_MATCH]
        if ms:
            ms.sort(key=lambda x: x["win"])
            if as_enemy:     # champ가 상대 -> champ의 승률이 낮은 상대 = champ를 잘 잡는 챔피언
                good = ", ".join(f"{x['opponent']}({(1 - x['win']) * 100:.0f}%)" for x in ms[:3])
                lines.append(f"\n- 상위권 {R.POS_KO.get(p, p)} 경기에서 {champ} 상대로 승률이 높았던 챔피언: {good}")
            else:
                hard = ", ".join(f"{x['opponent']}({x['win'] * 100:.0f}%)" for x in ms[:3])
                easy = ", ".join(f"{x['opponent']}({x['win'] * 100:.0f}%)" for x in ms[::-1][:3])
                lines.append(f"\n- 상위권 {R.POS_KO.get(p, p)} 경기 {champ} 승률이 낮았던 맞대결: {hard} / 높았던 맞대결: {easy}")
    return {"answer": "\n".join(lines), "icon": c.get("icon")}


def _strength(champ, pos=None):
    """성능: 상위권 경기 승률·경기 수 + 가장 최근 패치 변경"""
    _, _, stats, _ = R.data()
    by_pos = stats["champions"].get(champ, {})
    lane = R.POS_KO.get(pos, pos) if pos else None
    lines = [f"**{champ}{' ' + lane if lane else ''} 성능** (_{stats.get('source')}_)"]
    total = sum(v["games"] for v in by_pos.values())
    if lane and by_pos:                                     # 물어본 라인을 먼저, 굵게 (12/8 '야스오 정글')
        if pos in by_pos:
            st = by_pos[pos]
            lines.append(f"- **{lane}: {st['games']}경기, 승률 {st['win'] * 100:.1f}%** "
                         f"(상위권 {champ} 경기의 {st['games'] / total * 100:.0f}%)")
        else:
            lines.append(f"- **{lane}: 상위권 경기 기록이 거의 없어요 (20경기 미만)** — 상위권에서는 {champ}{_j(champ, '을', '를')} "
                         f"{lane}{'로' if (ord(lane[-1]) - 0xAC00) % 28 in (0, 8) else '으로'} 거의 쓰지 않아요.")
        rest = sorted((kv for kv in by_pos.items() if kv[0] != pos), key=lambda kv: -kv[1]["games"])
        if rest:
            lines.append("\n다른 포지션 (참고)")
            lines += [f"- {R.POS_KO.get(p, p)}: {st['games']}경기, 승률 {st['win'] * 100:.1f}%" for p, st in rest]
    elif by_pos:
        for p, st in sorted(by_pos.items(), key=lambda kv: -kv[1]["games"]):
            lines.append(f"- {R.POS_KO.get(p, p)}: {st['games']}경기, 승률 {st['win'] * 100:.1f}%")
    else:
        lines.append("- 상위권 경기 데이터가 부족합니다 (20경기 미만).")
    recs = S.BY_CHAMP.get(champ, [])
    out = {"sources": []}
    if recs:
        r = recs[0]
        lines.append(f"\n**가장 최근 변경: {S.patch_label(r['patch'])} 패치**")
        sm = D.summary(r, r["changes"])
        if sm:
            lines.append(sm)
        lines += [D.line(r, c) for c in r["changes"][:4]]
        if len(r["changes"]) > 4:
            lines.append(f"- … 외 {len(r['changes']) - 4}줄")
        out["sources"] = [r["url"]]
    lines.append("\n_승률은 상위권 경기의 결과일 뿐 티어·실력에 따라 다를 수 있어요._")
    if recs and D.summary(recs[0], recs[0]["changes"]):
        lines.append(D.NOTE)
    out["answer"] = "\n".join(lines)
    return out


def _recommend(f, q):
    """챔피언 추천: 역할군·라인·난이도(쉬움) 조건, 개수=하나면 한 명"""
    champs, _, stats, info = R.data()
    role = ROLE_EN.get(f.get("역할군"))
    pos = _pos(f)
    easy = f.get("난이도") == "쉬움"
    cands = []
    for name, c in champs.items():
        if role and role not in c["tags"]:
            continue
        diff = (info.get(name) or {}).get("difficulty")
        if easy and (diff is None or diff > 4):
            continue
        st = stats["champions"].get(name, {})
        games = st[pos]["games"] if pos and pos in st else (0 if pos else sum(v["games"] for v in st.values()))
        if pos and not games:
            continue
        win = (st[pos]["win"] if pos and pos in st else None)
        cands.append((games, name, win, diff))
    if not cands:
        return {"answer": "조건에 맞는 챔피언을 찾지 못했습니다."}
    cands.sort(reverse=True)
    n = 1 if f.get("개수") == "하나" else 8
    cond = " · ".join(x for x in (f.get("라인"), f.get("역할군"), "쉬운 챔피언(Data Dragon 난이도 4 이하)" if easy else None) if x)
    lines = [f"**{cond or '전체'} 추천** (상위권 경기에서 많이 고른 순)"]
    for games, name, win, diff in cands[:n]:
        extra = [f"{games}경기"] + ([f"승률 {win * 100:.0f}%"] if win is not None else []) + ([f"난이도 {diff}"] if diff else [])
        lines.append(f"- **{name}** ({', '.join(extra)})")
    lines.append("\n_많이 고른 순서일 뿐 '좋은 챔피언' 순위는 아니에요. 승률은 상위권 경기 기준이에요._")
    return {"answer": "\n".join(lines), "icon": champs[cands[0][1]]["icon"] if n == 1 else None}


def _section(intent, f, q, mode, selector):
    """의도 하나 -> 답 조각 dict (answer 필수, icon/build/item/sources/hits 선택). None이면 규칙 답으로 대신"""
    me, en, vs, tg = _names(f, "나"), _names(f, "상대"), _names(f, "맞대결"), _names(f, "대상")
    if intent == "템트리":
        if len(vs) == 2:
            a, b = _build(f, vs[0], vs[1]), _build(f, vs[1], vs[0])
            return {"answer": a["answer"] + "\n\n---\n\n" + b["answer"], "build": a["build"], "builds": [a["build"], b["build"]]}
        mine = (me or tg or [None])[0]
        return _build(f, mine, (en or [None])[0]) if mine else None
    if intent == "상대법":
        if len(vs) == 2:
            a, b = _matchup(vs[0], vs[1], _pos(f)), _matchup(vs[1], vs[0], _pos(f))
            return {"answer": a["answer"] + "\n\n---\n\n" + b["answer"], "icon": None}
        if me and en:
            return _matchup(me[0], en[0], _pos(f))
        if en:
            return _solo_tips(en[0], True, _pos(f))
        if me or tg:
            return _solo_tips((me or tg)[0], False, _pos(f))
        return None
    if intent == "성능":
        c = (tg or me or vs or en or [None])[0]
        return _strength(c, _pos(f)) if c else None
    if intent == "추천":
        return _recommend(f, q)
    if intent == "안내":
        return {"answer": GUIDE}
    if intent == "스킬가속":
        return _haste((me or tg or [None])[0], _pos(f))
    if intent == "궁합":
        return _fit((_names(f, "나", "대상") or [None])[0], f["아이템"], _pos(f))
    if intent == "아이템효과":                                # 궁합 뒤에 붙이는 아이템 설명 (챔피언 없이 아이템만)
        P = _base(q, f, "아이템")
        P.intent, P.champion, P.patch = "item", None, None
        return _rule_section(P, mode, selector)
    if intent in ("패치", "이유") and f.get("시점") == "이력":
        c = (tg or me or vs or en or [None])[0]
        return _history(c, f.get("스킬") if f.get("스킬") in S.SLOT_LABEL else None) if c else None
    rule_intent = {"개요": "overview", "스킬": "skill", "패치": "patch", "이유": "patch", "능력치": "stats",
                   "아이템": "item"}.get(intent)
    if not rule_intent:
        return None
    P = _base(q, f, intent)
    P.intent = rule_intent
    if rule_intent in ("overview", "skill", "stats", "patch") and not P.champion:
        return None
    if rule_intent == "item" and not P.item:
        return None
    if rule_intent == "skill" and not P.slot:
        P.intent = "skill"                                  # 슬롯 없는 스킬 질문 -> 스킬 전체는 개요가 더 낫다
        if not set(P.keywords) - SKILL_ALL_WORDS:
            P.intent = "overview"
    return _rule_section(P, mode, selector)


def answer(q, f, mode=None, selector=None):
    """해석 틀 f로 답한다. 반환 형식은 search.answer와 같고 'frame', 'fallback'이 더 있다."""
    out = {"parsed": None, "hits": [], "best": None, "relaxed": [], "sources": [], "icon": None, "item": None,
           "build": None, "builds": [], "frame": f, "fallback": None}
    scope = f.get("범위")
    if scope == "사이트밖":
        out["answer"] = OFF_SITE
        return out
    if scope == "데이터밖":
        if f.get("챔피언"):                                # 안전장치: 챔피언이 있으면 거절 대신 관련 정보
            r = S.answer(q, mode=mode, selector=selector)
            r.update(frame=f, fallback="데이터밖이지만 챔피언이 있어 규칙 답", builds=[r["build"]] if r.get("build") else [])
            r["answer"] = ("_이 질문의 정확한 답은 데이터에 없을 수 있어요 (스킬 상호작용·세부 판정·앞으로의 패치는 없음). "
                           "관련 정보를 대신 보여 드려요._\n\n" + r["answer"])
            return r
        out["answer"] = OFF_DATA
        return out

    intents = list(f.get("의도") or [])
    # 챔피언 + 아이템이 같이 나오면 ('마이 몰왕 괜찮음?', '징크스 인피 가도 됨?') 일반 템트리 대신 그 둘의 궁합 통계 (12/8)
    fit_champ = (_names(f, "나", "대상") or [None])[0]
    if fit_champ and f.get("아이템") and set(intents) & {"템트리", "아이템", "성능", "개요"}:
        intents = ["궁합"] + [i for i in intents if i not in ("템트리", "성능", "개요", "아이템")] + ["아이템효과"]
    # 템트리 + 스킬 + '쿨' ('아리 Q 쿨 줄이는 템'): 일반 템트리 대신 스킬 가속 아이템 + 그 스킬 설명 (12/8)
    if "템트리" in intents and f.get("스킬") in S.SLOT_LABEL and HASTE_RE.search(q) and _names(f, "나", "대상"):
        intents = ["스킬가속", "스킬"] + [i for i in intents if i not in ("템트리", "스킬", "개요")]
    # '스오 정글'처럼 챔피언 + 라인만: 모델이 상대법(플레이 팁)으로 봄 -> 그 라인 성능 + 템트리 (12/8)
    words = q.split()
    if (len(words) == 2 and len(f.get("챔피언") or []) == 1 and f.get("라인") and intents in (["상대법"], ["개요"], ["성능"])
            and any(re.fullmatch(re.escape(w) + r"(으로|로)?", t) for w in LANE_WORDS for t in words)):
        c = (f["챔피언"][0])["이름"]
        has = POS.get(f["라인"]) in R.data()[2]["champions"].get(c, {})
        intents = ["성능", "템트리"] if has else ["성능"]        # 기록 없는 라인이면 다른 라인 템트리는 붙이지 않음
    # 패치 단서 없이 '스킬'만 있는 질문을 패치로 본 경우 ('렐의 스킬을 다 알려줘' -> 패치 개수=전체) -> 스킬
    if intents[:1] == ["패치"] and "스킬" in q and not PATCH_WORDS.search(q):
        intents[0] = "스킬"
    if "템트리" in intents and "개요" in intents:          # 개요에 템트리가 이미 들어 있음
        intents.remove("개요" if intents.index("템트리") < intents.index("개요") else "템트리")
    parts, used_rule = [], []
    for it in intents or ["개요"]:
        try:
            sec = _section(it, f, q, mode, selector)
        except Exception as ex:                             # noqa: BLE001  조각 하나가 실패해도 나머지는 보여 준다
            print(f"[frame_answer] {it} 조각 실패: {ex}")
            sec = None
        if sec is None:
            used_rule.append(it)
            continue
        parts.append(sec)
    if not parts:                                           # 아무 조각도 못 만들면 규칙 답 전체
        P = S.parse(q)
        if not (P.champion or P.item or P.role or P.patch):   # 규칙도 대상을 못 찾음 -> 엉뚱한 근거 대신 되묻기
            out["answer"] = "어떤 챔피언(또는 아이템)이 궁금하신지 함께 적어 주세요.\n\n" + GUIDE
            out["fallback"] = "대상 없음 -> 되묻기"
            return out
        r = S.answer(q, mode=mode, selector=selector)
        r.update(frame=f, fallback=f"틀로 답을 못 만듦 ({', '.join(used_rule) or '의도 없음'}) -> 규칙 답",
                 builds=[r["build"]] if r.get("build") else [])
        return r
    out["answer"] = "\n\n---\n\n".join(p["answer"] for p in parts)
    for p in parts:
        for k in ("icon", "item", "build", "parsed", "best"):
            if out.get(k) is None and p.get(k) is not None:
                out[k] = p[k]
        if p.get("hits") and not out["hits"]:
            out["hits"], out["best"], out["relaxed"] = p["hits"], p.get("best"), p.get("relaxed") or []
        out["sources"] += [u for u in p.get("sources") or [] if u not in out["sources"]]
        out["builds"] += [b for b in p.get("builds") or ([p["build"]] if p.get("build") else []) if b]
    if used_rule:
        out["fallback"] = f"조각 없음: {', '.join(used_rule)}"
    return out
