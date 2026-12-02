#!/usr/bin/env bash
# 파이에서 사람마다 실험 12 정답을 몇 줄 붙였는지 본다 (받아오지 않음). 프로젝트 루트에서: bash deploy/label_status.sh
set -euo pipefail
PI="${PI:-pi-out}"
PI_LABEL_DIR="${PI_LABEL_DIR:-/home/sysadmin/gamehikking-labels}"
ssh "$PI" "cd '$PI_LABEL_DIR' && python3 - gold_*.jsonl" <<'PY'
import json, os, sys, time
files = [f for f in sys.argv[1:] if os.path.exists(f)]
if not files:
    print("아직 아무도 시작하지 않았습니다.")
for f in files:
    g = {}
    for line in open(f, encoding="utf-8"):
        d = json.loads(line)
        g.setdefault(d["id"], {}).update(d)
    who = f[len("gold_"):-len(".jsonl")]
    print(f"{who:10s} 방향 {sum('방향' in v for v in g.values()):3d}/150 · 영향·시기 {sum('시기' in v for v in g.values()):2d}/50"
          f" · 마지막 저장 {time.strftime('%m/%d %H:%M', time.localtime(os.path.getmtime(f)))}")
PY
