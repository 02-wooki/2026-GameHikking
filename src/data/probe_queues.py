# src/data/probe_queues.py
"""큐(게임 모드) 번호와 증강 필드 확인용 (수집 아님)
시드 플레이어 몇 명의 최근 경기를 모드 구분 없이 받아서
- 큐 번호별 경기 수와 맵 번호, gameMode
- 칼바람(맵 12) 경기의 참가자 기록 중 '증강(augment)' 관련 필드와 예시 값
을 출력한다. 요청 약 60회 (2분 이내).

실행 (프로젝트 루트에서, 수집기가 돌고 있으면 잠시 멈추고):
  py -3.10 src/data/probe_queues.py            (윈도우)
  /usr/local/bin/python3.10 src/data/probe_queues.py   (맥)
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_matches as C   # 키 읽기, 요청 제한 처리, 시드 목록 재사용

C.S.headers["X-Riot-Token"] = C.load_key()
seeds = C.seed_puuids()
queues, info, aug = Counter(), {}, {}
for pu in seeds[:8]:
    ids = C.get(f"{C.REGION}/lol/match/v5/matches/by-puuid/{pu}/ids", count=6) or []
    for mid in ids:
        m = C.get(f"{C.REGION}/lol/match/v5/matches/{mid}")
        if not m:
            continue
        i = m["info"]
        q = i.get("queueId")
        queues[q] += 1
        info.setdefault(q, (i.get("mapId"), i.get("gameMode"), mid))
        if i.get("mapId") == 12 and q not in aug:
            p = i["participants"][0]
            aug[q] = {k: p[k] for k in p if "ugment" in k.lower()}
            aug[q]["championName"] = p.get("championName")

print("[큐 번호별 경기 수]  큐: 경기 수 | 맵 | gameMode | 예시 매치")
for q, n in queues.most_common():
    mp, gm, mid = info[q]
    print(f"  {q}: {n} | 맵 {mp} | {gm} | {mid}")
print("\n[칼바람 맵(12) 경기의 증강 관련 필드]")
for q, d in aug.items():
    print(f"  큐 {q}: {json.dumps(d, ensure_ascii=False)}")
if not aug:
    print("  이번 표본에는 칼바람 경기가 없었습니다. 시드 범위를 늘려 다시 실행해 보세요.")
