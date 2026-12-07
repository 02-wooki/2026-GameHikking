# src/rag/search.py
"""검색 v2: 질문 해석 -> 메타데이터 필터 + 벡터 검색 -> 근거 줄 선택 -> 템플릿 응답
app.py, eval_search.py에서 import 해서 사용한다.

  parse(q)            : 챔피언·패치·스킬 슬롯·의도(patch/skill/stats/role/free) 추출
  search(q, mode)     : 필터 검색 (결과가 없으면 조건을 하나씩 완화)
  select_line(P, hits): 근거 선택. 기본은 규칙 기반. set_selector()로 MiniGPT 리랭커 등으로 교체 가능
  answer(q, mode)     : 최종 응답(마크다운) + 근거 + 출처

데이터 기준: 패치노트 = 공식 패치노트 크롤링, 챔피언 정보 = Data Dragon (champions.jsonl의 version)
"""
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import directions as D

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
DB_PATH = ROOT / "chroma_db"
COLLECTION = "gamehikking_v2"
MODEL = "distiluse-base-multilingual-cased-v1"

SLOT_LABEL = {"패시브": "기본 지속 효과", "Q": "Q", "W": "W", "E": "E", "R": "R"}
ROLE_WORDS = {"탱커": "Tank", "전사": "Fighter", "브루저": "Fighter", "마법사": "Mage", "메이지": "Mage",
              "암살자": "Assassin", "어쌔신": "Assassin", "원거리 딜러": "Marksman", "원딜": "Marksman",
              "서포터": "Support", "서폿": "Support"}
ROLE_KO = {"Tank": "탱커", "Fighter": "전사", "Mage": "마법사", "Assassin": "암살자",
           "Marksman": "원거리 딜러", "Support": "서포터"}
STAT_WORDS = {"체력": "hp", "마나": "mp", "공격력": "attackdamage", "공격 속도": "attackspeed", "공속": "attackspeed",
              "방어력": "armor", "마법 저항력": "spellblock", "마저": "spellblock", "이동 속도": "movespeed",
              "이동속도": "movespeed", "이속": "movespeed", "사거리": "attackrange", "능력치": None, "스탯": None}
STAT_NAME = {"hp": "체력", "mp": "마나", "attackdamage": "공격력", "attackspeed": "공격 속도", "armor": "방어력",
             "spellblock": "마법 저항력", "movespeed": "이동 속도", "attackrange": "사거리"}
PATCH_WORDS = ("패치", "너프", "버프", "상향", "하향", "변경", "바뀌", "바꼈", "바뀐", "바뀜", "달라",
               "줄었", "줄어", "올랐", "올라", "늘었", "늘어", "낮아", "높아", "증가", "감소", "조정")
WHY_WORDS = ("왜", "이유", "의도")
VS_WORDS = ("상대", "vs", "VS", "Vs", "맞라인", "카운터")          # 챔피언과 함께 쓰면 템트리(상대 대응) 질문
LANE_WORDS = ("탑", "정글", "미드", "원딜", "바텀", "봇", "서폿", "서포터")
ITEM_WORDS = ("아이템", "템", "가격", "골드", "조합", "재료", "얼마", "효과", "능력치", "스탯")
BUILD_WORDS = ("템트리", "빌드", "아이템 추천", "템 추천", "뭐 사", "뭘 사", "뭐사", "코어템", "아이템 뭐", "템 뭐")
ITEM_ALIASES = {"몰왕": "몰락한 왕의 검", "가갑": "가시 갑옷", "존야": "존야의 모래시계", "무대": "무한의 대검",
                "라바돈": "라바돈의 죽음모자", "삼위": "삼위일체", "구인수": "구인수의 격노검", "란두인": "란두인의 예언",
                "워모그": "워모그의 갑옷", "스태틱": "스태틱의 단검", "드락사르": "드락사르의 황혼검",
                # 12/7 추가: 커뮤니티 줄임말·영문 약칭 (낱말 첫머리일 때만 아이템으로 봄 — item_alias_at)
                "인피": "무한의 대검", "인피니티": "무한의 대검", "몰락": "몰락한 왕의 검", "몰왕검": "몰락한 왕의 검", "가시갑": "가시 갑옷",
                "데캡": "라바돈의 죽음모자", "죽모": "라바돈의 죽음모자", "트포": "삼위일체", "구인수검": "구인수의 격노검", "란두": "란두인의 예언",
                "워모": "워모그의 갑옷", "드락": "드락사르의 황혼검", "요우무": "요우무의 유령검", "피바": "피바라기", "선혈": "선혈포식자",
                "칠흑": "칠흑의 양날 도끼", "블클": "칠흑의 양날 도끼", "스테락": "스테락의 도전", "죽무": "죽음의 무도", "데댄": "죽음의 무도",
                "총검": "마법공학 총검", "공지": "공허의 지팡이", "리안드리": "리안드리의 고통", "루덴": "루덴의 메아리", "모렐로": "모렐로노미콘",
                "모렐": "모렐로노미콘", "밴시": "밴시의 장막", "대천사": "대천사의 지팡이", "여눈": "여신의 눈물", "수은": "수은 장식띠",
                "시미터": "헤르메스의 시미터", "명석": "명석함의 아이오니아 장화", "쿨감신": "명석함의 아이오니아 장화", "쿨신": "명석함의 아이오니아 장화",
                "광전사": "광전사의 군화", "공속신": "광전사의 군화", "판금": "판금 장화", "방신": "판금 장화", "마관신": "마법사의 신발",
                "신속": "신속의 장화", "이속신": "신속의 장화", "기동력": "기동력의 장화", "닌자": "닌자의 신발", "닌신": "닌자의 신발", "헤발": "헤르메스의 발걸음",
                "내셔": "내셔의 이빨", "거히": "거대한 히드라", "굶히": "굶주린 히드라", "불히": "불경한 히드라", "티아": "티아맷",
                "얼심": "얼어붙은 심장", "얼건": "얼어붙은 건틀릿", "작쇼": "해신 작쇼", "지크": "지크의 융합", "미카엘": "미카엘의 축복",
                "솔라리": "강철의 솔라리 펜던트", "군가": "슈렐리아의 군가", "몽상": "슈렐리아의 몽상", "루난": "루난의 허리케인", "연사포": "고속 연사포",
                "유무": "유령 무희", "크라켄": "크라켄 학살자", "징수": "징수의 총", "도미닉": "도미닉 경의 인사", "필멸": "필멸자의 운명",
                "밤끝": "밤의 끝자락", "세릴다": "세릴다의 원한", "메자이": "메자이의 영혼약탈자", "라일라이": "라일라이의 수정홀",
                "도란검": "도란의 검", "도란링": "도란의 반지", "도란방": "도란의 방패", "쇼진": "쇼진의 창", "신파": "신성한 파괴자",
                "하트스틸": "강철심장", "강심": "강철심장", "나보리": "나보리 명멸검", "맬모": "맬모셔스의 아귀", "망자": "망자의 갑옷",
                "대자연": "대자연의 힘", "가고일": "가고일 돌갑옷", "로벨": "마법공학 로켓 벨트", "영겁": "영겁의 지팡이", "그불": "그림자불꽃",
                "비에프": "B.F. 대검", "철갑궁": "불멸의 철갑궁", "헬리아": "헬리아의 메아리", "핑와": "제어 와드", "핑크와드": "제어 와드",
                "렌즈": "예언자의 렌즈", "포션": "체력 물약", "빨물": "체력 물약", "qss": "수은 장식띠", "botrk": "몰락한 왕의 검", "ie": "무한의 대검"}
ALIASES = {"누누": "누누와 윌럼프", "레넥": "레넥톤", "이즈": "이즈리얼", "레나타": "레나타 글라스크", "오솔": "아우렐리온 솔", "트페": "트위스티드 페이트",
           "문도": "문도 박사", "미포": "미스 포츈", "블츠": "블리츠크랭크", "블리츠": "블리츠크랭크",
           "자르반": "자르반 4세", "리신": "리 신", "마이": "마스터 이", "이렐": "이렐리아", "케틀": "케이틀린",
           "트타": "트리스타나", "카타": "카타리나", "말파": "말파이트", "모데": "모데카이저", "르블": "르블랑",
           "아우솔": "아우렐리온 솔", "애니비": "애니비아",
           # 12/7 추가: 커뮤니티 줄임말 (흔한 낱말과 겹치는 '갱'(갱킹)·'트리'(템트리)·'쓰레'(쓰레기)·'밀리'(라인 밀리면)·'질리'·'말자'·'갈리'·'다이아'·'마스터'(티어)·'브라'·'탐'은 넣지 않음)
           "갱플": "갱플랭크", "그라": "그라가스", "글가": "그라가스", "그브": "그레이브즈", "그레브": "그레이브즈",
           "노틸": "노틸러스", "니달": "니달리", "다리": "다리우스", "다리우": "다리우스", "드븐": "드레이븐", "드레": "드레이븐",
           "람머": "람머스", "렉사": "렉사이", "루시": "루시안", "리산": "리산드라", "릴리": "릴리아", "마오": "마오카이",
           "모카": "모데카이저", "모르가": "모르가나", "몰가": "모르가나", "바루": "바루스", "벨코": "벨코즈",
           "벨베": "벨베스", "볼베": "볼리베어", "볼리": "볼리베어", "브라이": "브라이어", "블라디": "블라디미르", "블라": "블라디미르",
           "블크": "블리츠크랭크", "빅토": "빅토르", "사미": "사미라", "사일": "사일러스", "세라": "세라핀", "세주": "세주아니",
           "쉬바": "쉬바나", "스몰": "스몰더", "짜오": "신 짜오", "쓰래쉬": "쓰레쉬", "아솔": "아우렐리온 솔", "아칼": "아칼리",
           "아크": "아크샨", "아트": "아트록스", "아트록": "아트록스", "아펠": "아펠리오스", "알리": "알리스타", "야스": "야스오",
           "이블": "이블린", "일라": "일라오이", "잘반": "자르반 4세", "초가": "초가스", "카사": "카사딘",
           "카서": "카서스", "카시오": "카시오페아", "카시": "카시오페아", "카이": "카이사", "카직": "카직스", "칼리": "칼리스타",
           "케틀린": "케이틀린", "코그": "코그모", "크산": "크산테", "킨드": "킨드레드", "탈리": "탈리야", "탐켄": "탐 켄치",
           "켄치": "탐 켄치", "트런": "트런들", "트린": "트린다미어", "트린다": "트린다미어", "트위": "트위치", "판테": "판테온",
           "피들": "피들스틱", "하이머": "하이머딩거", "딩거": "하이머딩거", "헤카": "헤카림", "암베": "암베사", "나피": "나피리",
           "유나": "유나라", "다이애": "다이애나",
           # 12/7 추가: 뒤 두 글자 줄임말 (여러 챔피언에 걸리는 것·흔한 낱말 이번·아니·나라·달리·위치·사이·틀린·지르·리얼·이사·라스(트)·베스(트)·우스·오라 등은 뺌)
           "스오": "야스오", "그모": "코그모", "넥톤": "레넥톤", "디르": "우디르", "라움": "브라움", "라핀": "세라핀", "런들": "트런들", "럼프": "누누와 윌럼프",
           "레쉬": "쓰레쉬", "록스": "아트록스", "르곳": "우르곳", "르키": "코르키", "몰더": "스몰더", "무무": "아무무", "미르": "블라디미르", "바나": "쉬바나",
           "베사": "암베사", "브즈": "그레이브즈", "블랑": "르블랑", "블린": "이블린", "비르": "시비르", "사딘": "카사딘", "산테": "크산테", "시안": "루시안",
           "애나": "다이애나", "웨인": "스웨인", "자하": "말자하", "지드": "신지드", "카너": "스카너", "카림": "헤카림", "코즈": "벨코즈", "크샨": "아크샨",
           "타나": "트리스타나", "테온": "판테온", "토르": "빅토르", "페아": "카시오페아", "포츈": "미스 포츈", "피리": "나피리", "크스": "징크스", "미라": "사미라",
           "리야": "탈리야", "리언": "질리언", "머스": "람머스", "이븐": "드레이븐", "이크": "파이크", "이저": "모데카이저", "에고": "비에고", "오스": "아펠리오스",
           "오이": "일라오이", "가나": "모르가나", "스틱": "피들스틱", "라프": "올라프", "라카": "소라카", "로라": "오로라", "루스": "바루스", "르마": "카르마",
           "리나": "카타리나", "베어": "볼리베어", "비아": "애니비아", "웨이": "흐웨이", "박사": "문도 박사", "미어": "트린다미어", "온솔": "아우렐리온 솔",
           # 12/7 추가: 별명·변칙 줄임말·흔한 오타 표기
           "솔": "아우렐리온 솔", "깡통": "블리츠크랭크", "메기": "탐 켄치", "하딩": "하이머딩거", "오리": "오리아나", "소라": "소라카",
           "쓰래시": "쓰레쉬", "쓰레시": "쓰레쉬", "포춘": "미스 포츈", "미스포춘": "미스 포츈", "이즈리엘": "이즈리얼", "카이샤": "카이사",
           "애시": "애쉬", "우르갓": "우르곳", "몰가나": "모르가나", "신드": "신드라", "우디": "우디르", "킨드레": "킨드레드",
           "케이틀": "케이틀린", "트페이트": "트위스티드 페이트", "자르반4세": "자르반 4세", "잘반4세": "자르반 4세", "리씬": "리 신",
           "마스터이": "마스터 이", "블츠크랭크": "블리츠크랭크", "아우렐솔": "아우렐리온 솔", "레넥턴": "레넥톤", "그레브즈": "그레이브즈"}
# 줄임말 -> 패치노트·데이터에 실제로 쓰이는 표현 (키워드 매칭용)
ABBR = {"쿨": "재사용 대기시간", "쿨타임": "재사용 대기시간", "쿨다운": "재사용 대기시간", "쿨감": "재사용 대기시간",
        "이속": "이동 속도", "공속": "공격 속도", "마저": "마법 저항력", "딜": "피해량", "데미지": "피해량",
        "뎀지": "피해량", "체젠": "체력 재생", "마젠": "마나 재생", "사정거리": "사거리", "보막": "보호막"}
STOP_PREFIX = ("패치", "변경", "바뀌", "바꼈", "바뀐", "바뀜", "알려", "설명", "뭐", "무엇", "어떻게", "어때", "얼마", "몇",
               "줄었", "줄어", "올랐", "올라", "늘었", "늘어", "낮아", "높아", "조정", "목록", "챔프",
               "상향", "하향", "너프", "버프", "최근", "이번", "내용", "정보", "스킬", "궁극기", "패시브", "기본 지속",
               "추천", "챔피언", "있어", "왜", "이유", "의도")
JOSA = re.compile(r"(은|는|이|가|을|를|의|도|만|에서|으로|로|에)$")
PATCH_RE = re.compile(r"(?<![\d.])(\d{2})\s*[.\-]\s*(?:([sS]\d)\s*[.\-]\s*(\d)|(\d{1,2}))(?![\d])")


# ---------------- 데이터 ----------------
def _load_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


CHAMPS = {c["name"]: c for c in _load_jsonl(PROC / "champions.jsonl")}
NAMES = sorted(CHAMPS, key=len, reverse=True)
NAMES_NOSPACE = sorted(((n.replace(" ", ""), n) for n in NAMES), key=lambda x: -len(x[0]))
ALIASES = dict(sorted(((k, v) for k, v in ALIASES.items() if v in CHAMPS), key=lambda x: -len(x[0])))
# 줄임말은 낱말 첫머리일 때만 이름으로 본다 ('사이즈'의 '이즈', '어트랙트'의 '트'… -> 챔피언 X).
# 다만 라인·상대 낱말에 붙여 쓴 경우는 허용 ('미드이즈', '탑다리', '상대블츠') — 12/7 실제 질문 '미드이즈 템트리'
ALIAS_GLUE = ("탑", "정글", "미드", "원딜", "바텀", "봇", "서폿", "상대", "적")


# 흔한 낱말의 첫머리와 같은 짧은 챔피언 이름 ('진짜'·'진행'의 진, '오른쪽'의 오른, '애니메이션'의 애니, '바이바이'의 바이 …):
# 바로 뒤가 한글이면 조사일 때만 이름으로 본다 ('진 템트리', '진이', '오른은' O / '진짜', '오른쪽' X) — 12/7
COMMON_WORD_NAMES = {"진", "오른", "세트", "애니", "바이", "렐", "멜", "나르", "아리", "자야"}
JOSA_START = set("은는이가을를의도만에와과랑로으한께야")
COPULA = ("인데", "인가", "인지", "임", "인게", "인거", "였", "이었", "인 ")      # '아리인데 제드 상대로' (12/7)


def name_ok(text, n, i):
    """text[i:]에서 시작하는 챔피언 이름 n을 이름으로 볼지"""
    if n not in COMMON_WORD_NAMES:
        return True
    nxt = text[i + len(n):i + len(n) + 1]
    after_ok = (not nxt or not re.match(r"[가-힣]", nxt) or nxt in JOSA_START
                or text[i + len(n):].startswith(COPULA))
    before_ok = i == 0 or not re.match(r"[가-힣]", text[i - 1]) or text[:i].endswith(ALIAS_GLUE)   # '바이바이'의 뒤 바이 X
    return after_ok and before_ok


STRICT_ALIASES = {"솔", "오리", "소라", "메기", "깡통"}
STRICT_JOSA = set("은는이가을를의도만")                          # '솔로'의 로는 조사로 보지 않음


def alias_at(text, a, i):
    start_ok = i == 0 or not re.match(r"[가-힣]", text[i - 1]) or text[:i].endswith(ALIAS_GLUE)
    if a in STRICT_ALIASES:
        nxt = text[i + len(a):i + len(a) + 1]
        return start_ok and (not nxt or not re.match(r"[가-힣]", nxt) or nxt in STRICT_JOSA)
    return start_ok
EN_NAMES = {c["id"].lower(): c["name"] for c in CHAMPS.values()}            # Aatrox -> 아트록스
EN_NAMES.update({"tf": "트위스티드 페이트", "mf": "미스 포츈", "j4": "자르반 4세", "lb": "르블랑",
                 "gp": "갱플랭크", "tk": "탐 켄치", "ww": "워윅", "asol": "아우렐리온 솔", "kha": "카직스", "cait": "케이틀린",
                 "mundo": "문도 박사", "nunu": "누누와 윌럼프", "heimer": "하이머딩거", "blitz": "블리츠크랭크", "yi": "마스터 이",
                 "kass": "카사딘", "cass": "카시오페아", "voli": "볼리베어", "mord": "모데카이저", "naut": "노틸러스", "fiddle": "피들스틱",
                 "kai'sa": "카이사", "kaisa": "카이사", "ksante": "크산테", "reksai": "렉사이", "velkoz": "벨코즈", "chogath": "초가스"})
EN_RE = re.compile(r"(?<![A-Za-z0-9'])(" + "|".join(sorted(map(re.escape, EN_NAMES), key=len, reverse=True)) + r")(?![A-Za-z0-9'])", re.I)
RECORDS = {r["id"]: r for r in _load_jsonl(PROC / "patch_notes.jsonl")}
ALL_PATCHES = {r["patch"] for r in RECORDS.values()}
BY_CHAMP = {}
for _r in RECORDS.values():
    BY_CHAMP.setdefault(_r["champion"], []).append(_r)
for _v in BY_CHAMP.values():
    _v.sort(key=lambda r: -r["patch_order"])                   # 최신 패치가 앞
DD_VERSION = next(iter(CHAMPS.values()))["version"]

_items_path = PROC / "items.jsonl"
ITEMS = _load_jsonl(_items_path) if _items_path.exists() else []
ITEM_BY_ID = {it["id"]: it for it in ITEMS}
# 같은 이름 아이템이 모드별로 여러 개 (몰락한 왕의 검: 협곡·칼바람 3153 / 아레나 223153 / 칼바람 773153) -> 협곡판을 대표로,
# 모드는 같은 이름 전부를 합쳐 보여 준다 (12/8: '사용 가능 모드: 칼바람'만 나오던 것)
ITEM_MODES = {}
for _it in ITEMS:
    ITEM_MODES.setdefault(_it["name"], [])
    ITEM_MODES[_it["name"]] += [m for m in _it["modes"] if m not in ITEM_MODES[_it["name"]]]
ITEM_MAIN = {}
for _it in sorted(ITEMS, key=lambda x: ("소환사의 협곡" not in x["modes"], -len(x["modes"]))):
    ITEM_MAIN.setdefault(_it["name"], _it)
ITEM_NAMES = sorted({it["name"] for it in ITEMS if len(it["name"]) >= 2}, key=len, reverse=True)
ITEM_ALIASES = {k: v for k, v in ITEM_ALIASES.items() if v in set(ITEM_NAMES)}
# 자동 생성 (12/7): ① '의'를 빼고 쓴 이름 ('마법사 신발', '존야 모래시계', '닌자신발') ② 줄임말 + 이름 끝 낱말
#   ('신속 장화', '광전사 군화', '데캡 모자'는 X — 끝 낱말이 '죽음모자'라 '데캡 죽음모자'만). 정식 이름보다 길게 맞으면 그쪽을 씀
for _n in ITEM_NAMES:
    if "의 " in _n:
        for _v in (_n.replace("의 ", " "), _n.replace("의 ", " ").replace(" ", "")):
            ITEM_ALIASES.setdefault(_v, _n)
for _a, _n in list(ITEM_ALIASES.items()):
    _last = _n.split()[-1]
    if " " in _n and not _a.endswith(_last) and " " not in _a:
        ITEM_ALIASES.setdefault(f"{_a} {_last}", _n)
        ITEM_ALIASES.setdefault(f"{_a}{_last}", _n)
ITEM_ALIASES = dict(sorted(ITEM_ALIASES.items(), key=lambda x: -len(x[0])))
ITEM_TERMS = sorted([(n, n, False) for n in ITEM_NAMES] + [(a, n, True) for a, n in ITEM_ALIASES.items()],
                    key=lambda x: -len(x[0]))                 # (찾을 말, 정식 이름, 줄임말 여부) — 긴 말부터

# 스킬 이름 -> 슬롯 (Data Dragon 현재 이름 + 패치노트에 나온 이름)
SKILL_SLOTS = {}
def _add_skill(champ, name, slot):
    name = (name or "").split(" (")[0].strip()
    if len(name) >= 2 and slot in SLOT_LABEL:
        SKILL_SLOTS.setdefault(champ, {})[name] = slot
for _c in CHAMPS.values():
    for _s in _c["skills"]:
        _add_skill(_c["name"], _s["name"], _s["slot"])
for _r in RECORDS.values():
    for _ch in _r["changes"]:
        _add_skill(_r["champion"], _ch["skill"], _ch["slot"])
_owners = {}
for _c, _m in SKILL_SLOTS.items():
    for _n, _sl in _m.items():
        _owners.setdefault(_n, set()).add((_c, _sl))
UNIQUE_SKILL = {n: next(iter(o)) for n, o in _owners.items() if len(o) == 1 and len(n) >= 3}   # 스킬명만으로 챔피언 추정


@lru_cache(maxsize=1)
def collection():
    import chromadb
    from chromadb.utils import embedding_functions
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL)
    return chromadb.PersistentClient(path=str(DB_PATH)).get_collection(COLLECTION, embedding_function=ef)


def patch_label(p):
    """'13-01' -> '13.1', '25-S1-1' -> '25.S1.1' (공식 표기)"""
    return ".".join(str(int(x)) if x.isdigit() else x for x in p.split("-"))


# ---------------- 질문 해석 ----------------
@dataclass
class Parsed:
    query: str
    champion: str = None
    patch: str = None
    patch_auto: bool = False          # 패치를 안 적어서 '최신 변경 패치'로 채운 경우
    patch_unknown: str = None         # 적었지만 데이터에 없는 패치
    slot: str = None
    intent: str = "free"              # patch / skill / stats / role / overview / free
    why: bool = False
    role: str = None
    stat: str = None
    item: str = None
    keywords: list = field(default_factory=list)


def normalize(q):
    """챔피언 줄임말·붙여 쓴 이름·영문 이름을 정식 이름으로 바꾼다 ('마이 탑' -> '마스터 이 탑').
    검색(parse)과 템트리(recommend.parse)가 같은 결과를 쓰도록 맨 앞에서 한 번만 적용한다."""
    def covered(text, i):                                     # i 위치가 이미 정식 이름 안이면 건드리지 않는다
        for n in NAMES:
            for m in re.finditer(re.escape(n), text):
                if m.start() <= i < m.end():
                    return True
        return False

    out = q
    for ns, n in NAMES_NOSPACE:                               # '마스터이' -> '마스터 이'
        if ns != n and ns in out and not covered(out, out.index(ns)):
            out = out.replace(ns, n)
    for a, n in ALIASES.items():                              # 긴 줄임말부터
        i = out.find(a)
        while i != -1:
            if not covered(out, i) and alias_at(out, a, i):
                out = out[:i] + n + out[i + len(a):]
                i = out.find(a, i + len(n))
            else:
                i = out.find(a, i + len(a))
    out = EN_RE.sub(lambda m: EN_NAMES[m[0].lower()], out)
    return out


def find_champion(q):
    for n in NAMES:
        if any(name_ok(q, n, m.start()) for m in re.finditer(re.escape(n), q)):
            return n
    qs = q.replace(" ", "")
    for ns, n in NAMES_NOSPACE:
        if ns in qs and name_ok(qs, n, qs.index(ns)):             # '마스터이', '블리츠 크랭크'
            return n
    for a, n in ALIASES.items():
        if any(alias_at(q, a, m.start()) for m in re.finditer(re.escape(a), q)):
            return n
    m = EN_RE.search(q)
    return EN_NAMES[m[0].lower()] if m else None


def find_item(t):
    """정식 이름·줄임말 중 가장 길게 맞는 것 ('신속 장화' -> 신속의 장화, '장화'가 아니라)"""
    for k, n, is_alias in ITEM_TERMS:
        if (any(item_alias_at(t, k, m.start()) for m in re.finditer(re.escape(k), t, re.I)) if is_alias else k in t):
            return n
    ts = t.replace(" ", "")
    for n in ITEM_NAMES:
        if len(n) >= 4 and n.replace(" ", "") in ts:
            return n
    return None


def item_alias_at(text, a, i):
    """아이템 줄임말도 낱말 첫머리일 때만 ('도란검'의 '란두' X, '티아' ⊂ '스티아…' X). 영문 약칭은 앞뒤가 영문자가 아닐 때만"""
    if re.match(r"[A-Za-z]", a):
        e = i + len(a)
        return (i == 0 or not re.match(r"[A-Za-z]", text[i - 1])) and (e >= len(text) or not re.match(r"[A-Za-z]", text[e]))
    return i == 0 or not re.match(r"[가-힣]", text[i - 1])


def find_slot(t):
    if "궁극기" in t or re.search(r"궁(?!금)", t):
        return "R"
    if "패시브" in t or "기본 지속 효과" in t:
        return "패시브"
    m = re.search(r"(?<![A-Za-z])([QWERqwer])(?![A-Za-z])", t)
    return m.group(1).upper() if m else None


def keywords(t):
    out = []
    for w in re.split(r"[\s,?!.~]+", t):
        b = JOSA.sub("", w) or w
        if w in ABBR or b in ABBR:
            out.append(ABBR.get(w) or ABBR[b])
            continue
        w = JOSA.sub("", w) if len(w) > 2 else w
        if len(w) >= 2 and not w.startswith(STOP_PREFIX):
            out.append(w)
    return out


def first_champion(q):
    """질문에 나온 챔피언 중 '상대'로 지목되지 않은 첫 챔피언 (없으면 find_champion)"""
    found = []
    for n in NAMES:
        for m in re.finditer(re.escape(n), q):
            if name_ok(q, n, m.start()) and not any(st <= m.start() < en for st, en, _ in found):
                found.append((m.start(), m.end(), n))
    found.sort()
    if len(found) >= 2:
        mine = [n for st, en, n in found if not any(w in q[max(0, st - 4):st] for w in VS_WORDS)]
        if mine:
            return mine[0]
    return found[0][2] if found else find_champion(q)


def parse(q):
    q = normalize(q)
    P = Parsed(query=q)
    P.champion = first_champion(q)
    skill_slot = None
    if not P.champion:                                         # 챔피언 없이 고유 스킬명만 적은 경우
        hit = next((n for n in sorted(UNIQUE_SKILL, key=len, reverse=True) if n in q), None)
        if hit:
            P.champion, skill_slot = UNIQUE_SKILL[hit]
    rest = q
    if P.champion:
        en = next(c["id"] for c in CHAMPS.values() if c["name"] == P.champion)
        for name in [P.champion, P.champion.replace(" ", "")] + [a for a, n in ALIASES.items() if n == P.champion]:
            rest = rest.replace(name, " ")
        rest = re.sub(re.escape(en), " ", rest, flags=re.I)
    m = PATCH_RE.search(rest)
    if m:
        p = f"{m[1]}-{m[2].upper()}-{m[3]}" if m[2] else f"{m[1]}-{int(m[4]):02d}"
        if p in ALL_PATCHES:
            P.patch = p
        else:
            P.patch_unknown = patch_label(p)
        rest = rest.replace(m[0], " ")
    P.slot = find_slot(rest)
    if not P.slot and P.champion:                              # 스킬 이름으로 슬롯 찾기 (예: 지옥사슬 -> W)
        names = SKILL_SLOTS.get(P.champion, {})
        hit = next((n for n in sorted(names, key=len, reverse=True) if n in rest), None)
        P.slot = names[hit] if hit else skill_slot
    P.why = any(w in q for w in WHY_WORDS)
    if not P.champion:
        P.role = next((ROLE_WORDS[w] for w in sorted(ROLE_WORDS, key=len, reverse=True) if w in q), None)
    stat_word = next((w for w in sorted(STAT_WORDS, key=len, reverse=True) if w in q), None)
    P.item = find_item(rest)
    if any(w in q for w in BUILD_WORDS) or (P.champion and any(w in q for w in VS_WORDS)):
        P.intent = "build"
    elif P.item and (not P.champion or any(w in q for w in ITEM_WORDS)):
        P.intent = "item"
    elif P.patch or P.patch_unknown or P.why or any(w in q for w in PATCH_WORDS):
        P.intent = "patch"
    elif P.role:
        P.intent = "role"
    elif stat_word and not P.slot and P.champion:
        P.intent, P.stat = "stats", STAT_WORDS[stat_word]
    elif P.champion:
        P.intent = "skill"
    P.keywords = keywords(re.sub(r"(?<![A-Za-z])[QWERqwer](?![A-Za-z])", " ", rest))
    if P.intent == "skill" and not P.slot and P.keywords and all(
            any(k.startswith(w) for w in LANE_WORDS) for k in P.keywords):
        P.keywords = []                                        # '탑인데'처럼 라인 말만 남은 경우
    if P.intent == "skill" and not P.slot and not P.keywords:
        P.intent = "overview"                                  # 챔피언 이름만 물은 경우 ('아리', '아리 알려줘', '아리 스킬')
    auto_patch(P)
    return P


def auto_patch(P):
    """패치를 안 적은 패치 질문: '질문한 항목(슬롯·키워드)이 마지막으로 바뀐 패치'로 채운다 (해석 틀 경로에서도 씀)"""
    if P.intent == "patch" and P.champion and not P.patch and P.champion in BY_CHAMP:
        def hits(r):
            lines = [c for c in r["changes"] if not P.slot or c["slot"] == P.slot]
            kw = sum(any(k in c["text"] for c in lines) for k in P.keywords)
            return bool(lines), kw
        recs = BY_CHAMP[P.champion]
        slot_recs = [r for r in recs if hits(r)[0]] or recs
        best_kw = max((hits(r)[1] for r in slot_recs), default=0)
        kw_recs = [r for r in slot_recs if best_kw and hits(r)[1] == best_kw]
        P.patch, P.patch_auto = (kw_recs or slot_recs)[0]["patch"], True
    return P


# ---------------- 검색 ----------------
def _where(conds):
    conds = [c for c in conds.values() if c]
    return None if not conds else conds[0] if len(conds) == 1 else {"$and": conds}


def search(q, mode=None, n=8):
    P = parse(q) if isinstance(q, str) else q
    conds = {"mode": {"mode": {"$in": [mode, "공통"]}} if mode else None}
    if P.intent == "patch":
        conds["type"] = {"type": {"$in": ["patch_context", "patch_change"]}} if P.why else {"type": "patch_change"}
        if P.patch:
            n = 60                                             # 한 (패치, 챔피언)의 변경 줄을 모두 가져오기
    elif P.intent == "skill":
        conds["type"] = {"type": "skill"} if P.slot else {"type": {"$in": ["skill", "profile", "tips"]}}
    elif P.intent == "stats":
        conds["type"] = {"type": "stats"}
    elif P.intent == "item":
        conds["type"] = {"type": "item"}
        conds["item"] = {"name": P.item}
        n = 5
    elif P.intent in ("build", "overview"):
        conds["type"] = {"type": "profile"}
    elif P.intent == "role":
        conds["type"] = {"type": "profile"}
        conds["role"] = {f"role_{P.role}": True}
        n = 200
    conds["champion"] = {"champion": P.champion} if P.champion else None
    conds["patch"] = {"patch": P.patch} if P.intent == "patch" and P.patch else None
    conds["slot"] = {"slot": P.slot} if P.slot and P.intent in ("patch", "skill") else None

    relaxed = []
    for drop in [None, "slot", "patch", "item", "type", "champion"]:
        if drop:
            if not conds.get(drop):
                continue
            conds[drop] = None
            relaxed.append(drop)
        res = collection().query(query_texts=[P.query], n_results=n, where=_where(conds))
        hits = [{"text": d, "meta": m, "dist": round(x, 4)}
                for d, m, x in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]
        if hits:
            return P, hits, relaxed
    return P, [], relaxed


# ---------------- 근거 선택 (규칙 기반, 교체 가능) ----------------
def rule_select(P, hits):
    def score(i, h):
        m, s = h["meta"], 0.0
        s += 3 * (P.champion is not None and m.get("champion") == P.champion)
        s += 2 * (P.slot is not None and m.get("slot") == P.slot)
        s += 2 * (P.patch is not None and m.get("patch") == P.patch)
        s += sum(1 for k in P.keywords if k in h["text"])
        s += 1 * (P.why and m.get("type") == "patch_context")
        return s - i * 1e-3                                    # 동점이면 벡터 유사도 순
    return max(range(len(hits)), key=lambda i: score(i, hits[i])) if hits else None


_SELECTOR = rule_select


def set_selector(fn):
    """fn(P, hits) -> 선택한 hits 인덱스. MiniGPT 리랭커를 붙일 때 사용"""
    global _SELECTOR
    _SELECTOR = fn


def select_line(P, hits):
    return _SELECTOR(P, hits)


# ---------------- 응답 ----------------
def _fmt_list(xs):
    return "/".join(f"{x:g}" if isinstance(x, (int, float)) else str(x) for x in xs)


SLOT_ORDER = ["패시브", "Q", "W", "E", "R"]


def _first_sentences(text, limit=220):
    """설명(lore)을 앞 문장 위주로 limit자 안에서 자른다"""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = cut.rfind(". ")
    return cut[:end + 1] if end > 60 else cut + "…"


def overview(c, mode=None, query=""):
    """챔피언 이름만 물었을 때: 프로필, 설명, 스킬(패시브~R), 일반 템트리"""
    import recommend as R
    lines = [f"**{c['name']} · {c['title']}**",
             f"- 역할군: {', '.join(c['roles']) or '정보 없음'} · 자원: {c['partype'] or '없음'}"]
    if c.get("lore"):
        lines += ["", f"_{_first_sentences(c['lore'])}_"]
    lines += ["", "**스킬**"]
    skills = sorted(c["skills"], key=lambda s: SLOT_ORDER.index(s["slot"]) if s["slot"] in SLOT_ORDER else 9)
    for s in skills:
        cd = f" (재사용 대기시간 {_fmt_list(s['cooldown'])}초)" if s.get("cooldown") and any(s["cooldown"]) else ""
        lines.append(f"- **{SLOT_LABEL.get(s['slot'], s['slot'])} - {s['name']}**: {s['description']}{cd}")
    lane = next((w for w in sorted(LANE_WORDS, key=len, reverse=True) if w in query), "")
    r = R.recommend(f"{c['name']} {lane} 템트리 추천")       # 질문에 라인이 있으면 그 라인 (없으면 가장 많이 간 라인)
    lines.append("")
    if r["ok"]:
        lines.append(R.to_markdown(r))
        if mode and mode != "소환사의 협곡":
            lines.append(f"_템트리는 소환사의 협곡 솔로랭크 기준입니다 ({mode} 데이터는 아직 없습니다)._")
    else:
        lines.append(f"**템트리**: {r['message']}")
    lines += ["", f"_챔피언 정보: Data Dragon {DD_VERSION} 기준_"]
    return {"answer": "\n".join(lines), "icon": c["icon"], "build": r if r["ok"] else None}


def answer(q, mode=None, selector=None):
    """selector: fn(P, hits) -> 인덱스. 주면 이번 호출에만 쓴다 (Streamlit 세션끼리 전역 선택기를 공유하지 않도록)"""
    P, hits, relaxed = search(q, mode)
    best = (selector or select_line)(P, hits)
    out = {"parsed": P, "hits": hits, "best": best, "relaxed": relaxed, "sources": [], "icon": None, "item": None, "build": None}
    if best is None:
        out["answer"] = "관련 정보를 찾지 못했습니다."
        return out
    h = hits[best]
    m = h["meta"]
    notes = []
    if P.patch_unknown:
        notes.append(f"{P.patch_unknown} 패치 데이터는 없습니다 (수집 범위: 13.1~최신).")
    if relaxed:
        notes.append(f"조건을 완화해 검색했습니다 (제외한 조건: {', '.join(relaxed)}).")

    t = m.get("type")
    if P.intent == "overview" and P.champion in CHAMPS:      # 챔피언 개요: 프로필 -> 설명 -> 스킬 -> 템트리
        out.update(overview(CHAMPS[P.champion], mode, P.query))
        return out
    if P.intent == "build":                                   # 템트리 추천 (recommend.py)
        import recommend as R
        r = R.recommend(P.query)
        out["answer"] = R.to_markdown(r)
        out["build"] = r if r["ok"] else None
        return out
    if t == "item" and m.get("item_id") in ITEM_BY_ID:
        it = ITEM_MAIN.get(ITEM_BY_ID[m["item_id"]]["name"], ITEM_BY_ID[m["item_id"]])
        g = it["gold"]
        comp = [ITEM_BY_ID.get(x["id"], {"name": x["name"], "icon": None, "gold": {"total": None}}) for x in it["from"]]
        lines = [f"**{it['name']}** · {g['total']}골드 (조합 비용 {g['base']}, 판매 {g['sell']})"]
        if it["plaintext"]:
            lines.append(f"_{it['plaintext']}_")
        if it["stats"]:
            lines.append(f"- 능력치: {it['stats']}")
        if it["effect"]:
            lines.append(f"- 효과: {it['effect'][:400]}")
        if comp:
            lines.append("- 조합 재료: " + " + ".join(f"{c['name']}({c['gold']['total']}골드)" for c in comp))
        if it["into"]:
            lines.append("- 상위 아이템: " + ", ".join(x["name"] for x in it["into"][:6]))
        modes = sorted(ITEM_MODES.get(it["name"]) or it["modes"], key=["소환사의 협곡", "칼바람", "아레나"].index)
        lines.append(f"- 사용 가능 모드: {', '.join(modes) or '정보 없음'}")
        out["answer"] = "\n".join(lines)
        out["icon"] = it["icon"]
        out["item"] = {"name": it["name"], "icon": it["icon"], "gold": g["total"],
                       "components": [{"name": c["name"], "icon": c.get("icon"), "gold": c["gold"]["total"]} for c in comp]}
        notes.append(f"Data Dragon {it['version']} 기준")
        if any(w in P.query for w in PATCH_WORDS):
            notes.append("아이템 패치 변경 이력은 아직 수집하지 않았습니다.")
    elif t in ("patch_change", "patch_context"):
        rec = RECORDS[m["record"]]
        lines = rec["changes"]
        if P.slot and "slot" not in relaxed:
            lines = [c for c in lines if c["slot"] == P.slot] or lines
        kw = [c for c in lines if any(k in c["text"] for k in P.keywords)]
        lines = kw or lines
        head = f"**{rec['champion']} {patch_label(rec['patch'])} 패치**"
        if P.patch_auto and rec["patch"] == P.patch:
            head += f" (패치를 지정하지 않아 {rec['champion']}의 가장 최근 변경 패치 기준)"
        body = "\n".join(D.line(rec, c) for c in lines)
        if D.summary(rec, lines):
            head += f"\n{D.summary(rec, lines)}"
            notes.append(D.NOTE.strip("_"))
        why = ""
        if (P.why or t == "patch_context") and (rec["summary"] or rec["context"]):
            why = "\n\n**변경 의도 (패치노트 개발자 코멘트)**\n> " + " ".join(x for x in (rec["summary"], rec["context"]) if x)
        out["answer"] = f"{head}\n{body}{why}"
        out["sources"] = [rec["url"]]
    elif t == "skill":
        c = CHAMPS[m["champion"]]
        s = next(s for s in c["skills"] if s["slot"] == m["slot"])
        extra = ""
        if s.get("cooldown") and any(s["cooldown"]):
            extra += f"\n- 재사용 대기시간: {_fmt_list(s['cooldown'])}초"
        if s.get("cost") and any(s["cost"]):
            extra += f"\n- 소모값: {_fmt_list(s['cost'])}"
        out["answer"] = f"**{c['name']} {SLOT_LABEL[s['slot']]} - {s['name']}**\n{s['description']}{extra}"
        out["icon"] = s["icon"]
        notes.append(f"Data Dragon {DD_VERSION} 기준")
    elif t == "stats":
        c = CHAMPS[m["champion"]]
        st = c["stats"]
        keys = [P.stat] if P.stat else list(STAT_NAME)
        rows = []
        for k in keys:
            per = st.get(f"{k}perlevel")
            rows.append(f"- {STAT_NAME[k]}: {st[k]:g}" + (f" (레벨당 +{per:g})" if per else ""))
        out["answer"] = f"**{c['name']} 기본 능력치**\n" + "\n".join(rows)
        out["icon"] = c["icon"]
        notes.append(f"Data Dragon {DD_VERSION} 기준")
    elif t == "profile" and P.intent == "role":
        names = sorted({x["meta"]["champion"] for x in hits})
        out["answer"] = (f"**{ROLE_KO[P.role]} 역할군 챔피언 {len(names)}명** (Data Dragon 분류 기준)\n"
                         + ", ".join(names)
                         + "\n\n※ 현재 메타·승률 기반 추천은 아직 지원하지 않습니다.")
    else:
        out["answer"] = h["text"]
        out["icon"] = m.get("icon")
    if notes:
        out["answer"] += "\n\n" + " ".join(f"_{x}_" for x in notes)
    return out


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "아트록스 26.19 패치 W 재사용 대기시간 어떻게 바뀌었어?"
    r = answer(q)
    print(r["parsed"])
    print(r["answer"])
    print("출처:", r["sources"])