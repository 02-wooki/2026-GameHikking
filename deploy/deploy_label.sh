#!/usr/bin/env bash
# 실험 12 정답 붙이기 화면을 파이에 띄운다 -> https://game.wooki.cloud/label/
# 프로젝트 루트에서: bash deploy/deploy_label.sh   (먼저 커밋·푸시되어 있어야 함, sudo 비밀번호는 직접 입력)
#   1) git pull  2) patch_notes.jsonl이 맥과 같은지 확인 (다르면 150줄 표본이 달라짐)  3) 라벨 폴더·팀 암호
#   4) 맥에서 붙인 정답을 파이로 (파이에 없는 것만)  5) systemd 등록·재시작
#   12/3: 같은 화면에 "학습용 300줄" 묶음 추가 (train_<이름>.jsonl, pull_labels.sh로 함께 받음)
# nginx(CloudPanel Vhost)에 /label/ 규칙은 한 번만 직접 추가 — 아래 마지막 안내 참고
set -euo pipefail

PI="${PI:-pi-out}"
PI_DIR="${PI_DIR:-/home/sysadmin/2026-GameHikking}"
PI_LABEL_DIR="${PI_LABEL_DIR:-/home/sysadmin/gamehikking-labels}"   # gamehikking-label.service의 GH_LABEL_DIR과 같게
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "== 1. 파이 코드 최신화"
ssh "$PI" "cd '$PI_DIR' && git pull --ff-only"

echo "== 2. 패치노트 파일 비교"
MAC_SUM=$(shasum -a 256 data/processed/patch_notes.jsonl | cut -d' ' -f1)
PI_SUM=$(ssh "$PI" "sha256sum '$PI_DIR/data/processed/patch_notes.jsonl' 2>/dev/null | cut -d' ' -f1" || true)
if [ "$MAC_SUM" != "$PI_SUM" ]; then
  echo "   다름 -> 맥 것을 보냄"
  rsync -az data/processed/patch_notes.jsonl "$PI:$PI_DIR/data/processed/patch_notes.jsonl"
else
  echo "   같음"
fi

echo "== 3. 라벨 폴더·팀 암호"
ssh "$PI" "mkdir -p '$PI_LABEL_DIR' && chmod 700 '$PI_LABEL_DIR'"
if ssh "$PI" "test -s '$PI_LABEL_DIR/.pass'"; then
  echo "   팀 암호 있음 (바꾸려면: ssh $PI rm $PI_LABEL_DIR/.pass 후 다시 실행)"
else
  read -r -s -p "   팀원과 나눌 암호를 정해 입력하세요 (화면에 안 보임): " CODE; echo
  printf '%s' "$CODE" | ssh "$PI" "umask 077 && cat > '$PI_LABEL_DIR/.pass'"
  unset CODE
  echo "   저장함"
fi

echo "== 4. 맥에서 붙인 정답 -> 파이 (파이에 이미 있는 파일은 건드리지 않음)"
for f in data/direction12/gold_*.jsonl; do
  [ -f "$f" ] || continue
  rsync -a --ignore-existing "$f" "$PI:$PI_LABEL_DIR/" && echo "   $(basename "$f")"
done

echo "== 5. systemd 등록/재시작"
scp deploy/gamehikking-label.service "$PI:/tmp/gamehikking-label.service"
ssh -t "$PI" "sudo mv /tmp/gamehikking-label.service /etc/systemd/system/gamehikking-label.service && \
  sudo systemctl daemon-reload && sudo systemctl enable --now gamehikking-label && sudo systemctl restart gamehikking-label"
ssh "$PI" "sleep 6; systemctl --no-pager is-active gamehikking-label; \
  curl -s -o /dev/null -w 'localhost:8531/label/ -> HTTP %{http_code}\n' http://127.0.0.1:8531/label/ || true"

cat <<'MSG'

공개 주소: https://game.wooki.cloud/label/   (팀원마다 https://game.wooki.cloud/label/?who=이름 으로 즐겨찾기)
처음 한 번: CloudPanel > 사이트 > Vhost 편집에서 server { } 안, 기존 location / { } 위에 아래 블록을 넣고 저장
(location = /riot.txt 규칙은 지우지 말 것)

  location /label/ {
    proxy_pass http://127.0.0.1:8531;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_read_timeout 86400;
  }
MSG
