#!/usr/bin/env bash
# 파이에서 팀원들이 붙인 실험 12 정답을 맥으로 가져온다. 프로젝트 루트에서: bash deploy/pull_labels.sh
#   파이: /home/sysadmin/gamehikking-labels/gold_*.jsonl, train_*.jsonl  ->  맥: data/direction12/
#   파이 쪽이 원본이다 (공유 후에는 맥 화면에서 붙이지 말 것). 맥 사본은 받기 전에 날짜를 붙여 백업.
set -euo pipefail

PI="${PI:-pi-out}"
PI_LABEL_DIR="${PI_LABEL_DIR:-/home/sysadmin/gamehikking-labels}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p data/direction12/backup
for f in data/direction12/gold_*.jsonl data/direction12/train_*.jsonl; do
  [ -f "$f" ] && cp "$f" "data/direction12/backup/$(basename "$f" .jsonl).$(date +%Y%m%d%H%M).jsonl"
done
rsync -az --include='gold_*.jsonl' --include='train_*.jsonl' --exclude='*' "$PI:$PI_LABEL_DIR/" data/direction12/
wc -l data/direction12/gold_*.jsonl data/direction12/train_*.jsonl 2>/dev/null || true
