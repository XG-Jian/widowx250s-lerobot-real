#!/usr/bin/env bash
# 上传本地 LeRobot 数据集到 Hugging Face Hub（默认私有）。
#
# 前置：
#   1. 如需代理，设置 HF_UPLOAD_PROXY=http://127.0.0.1:<port>
#   2. 登录一次（需要 write 权限的 token）：
#        HF_ENDPOINT=https://huggingface.co \
#        env -u PYTHONPATH ~/lerobot/.venv/bin/hf auth login
#
# 用法：
#   REPO_ID=<your-hf-user>/<dataset-name> DATASET_ROOT=$HOME/datasets/<dataset-name> \
#     bash finetune/upload_dataset.sh
#
# 可覆盖：
#   REPO_ID=<your-hf-user>/<dataset-name>
#   DATASET_ROOT=$HOME/datasets/<dataset-name>
#   PRIVATE=false
#   HF_UPLOAD_PROXY=http://127.0.0.1:<port>
set -eo pipefail

HF_BIN="${HF_BIN:-$HOME/lerobot/.venv/bin/hf}"
REPO_ID="${REPO_ID:-}"
DATASET_ROOT="${DATASET_ROOT:-$HOME/datasets/evo1_wx250s_grapes_v1}"
PRIVATE="${PRIVATE:-true}"
TARGET_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
PROXY="${HF_UPLOAD_PROXY:-}"

log() { echo; echo "==> $*"; }

[ -n "$REPO_ID" ] || {
  echo "错误：请设置 REPO_ID=<your-hf-user>/<dataset-name>" >&2
  exit 1
}

[ -x "$HF_BIN" ] || {
  echo "错误：找不到 hf CLI：$HF_BIN" >&2
  exit 1
}
[ -f "$DATASET_ROOT/meta/info.json" ] || {
  echo "错误：不是有效的 LeRobot 数据集目录：$DATASET_ROOT" >&2
  exit 1
}

# 避免 ROS 的 Python 3.10 包干扰 venv 里的 hf
unset PYTHONPATH
# httpx 不支持 socks:// 这个 scheme；清掉大小写两种 ALL_PROXY
unset ALL_PROXY all_proxy
# LFS 实际走 AWS S3；S3 直连可用、走代理反而会大文件卡死。
# 因此在有代理时把 amazonaws.com 排除在代理之外。
NO_PROXY_EXTRA="${HF_UPLOAD_NO_PROXY:-.amazonaws.com,amazonaws.com,127.0.0.1,localhost}"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}$NO_PROXY_EXTRA"
export no_proxy="$NO_PROXY"

# ---------------------------------------------------------------- 网络探测
if [ -z "$PROXY" ]; then
  if curl -sI --max-time 8 "$TARGET_ENDPOINT" >/dev/null 2>&1; then
    echo "直连 $TARGET_ENDPOINT 可用"
  else
    for p in 7897 7898 7890 1080; do
      if curl -sI --max-time 5 -x "http://127.0.0.1:$p" "$TARGET_ENDPOINT" >/dev/null 2>&1; then
        PROXY="http://127.0.0.1:$p"
        echo "检测到代理：$PROXY"
        break
      fi
    done
  fi
fi
if [ -z "$PROXY" ] && ! curl -sI --max-time 8 "$TARGET_ENDPOINT" >/dev/null 2>&1; then
  echo "错误：无法访问 $TARGET_ENDPOINT。请检查网络或设置 HF_UPLOAD_PROXY。" >&2
  exit 1
fi

export HF_ENDPOINT="$TARGET_ENDPOINT"
# Xet 上传需要额外的 xet-write-token 接口，走代理/镜像时经常失败；
# 禁用后回退到普通 LFS 分块上传，更稳。
export HF_HUB_DISABLE_XET=1
if [ -n "$PROXY" ]; then
  export HTTPS_PROXY="$PROXY"
  export HTTP_PROXY="$PROXY"
  unset ALL_PROXY all_proxy
fi

# ---------------------------------------------------------------- 登录检查
log "检查 HF 登录状态"
if ! "$HF_BIN" auth whoami >/tmp/hf_whoami.txt 2>&1; then
  echo "尚未登录 HF，或代理不通。请先执行：" >&2
  if [ -n "$PROXY" ]; then
    echo "  HF_ENDPOINT=$TARGET_ENDPOINT HTTPS_PROXY=$PROXY HTTP_PROXY=$PROXY ALL_PROXY= \\" >&2
    echo "    env -u PYTHONPATH $HF_BIN auth login" >&2
  else
    echo "  HF_ENDPOINT=$TARGET_ENDPOINT env -u PYTHONPATH $HF_BIN auth login" >&2
  fi
  echo "token 需要 write 权限：https://huggingface.co/settings/tokens" >&2
  cat /tmp/hf_whoami.txt >&2 || true
  exit 1
fi
cat /tmp/hf_whoami.txt

# ---------------------------------------------------------------- 上传
SIZE=$(du -sh "$DATASET_ROOT" | awk '{print $1}')
EPISODES=$(python3 -c "import json; print(json.load(open('$DATASET_ROOT/meta/info.json')).get('total_episodes', '?'))" 2>/dev/null || echo '?')
log "上传数据集"
echo "  repo:     $REPO_ID"
echo "  root:     $DATASET_ROOT"
echo "  episodes: $EPISODES"
echo "  size:     $SIZE"
echo "  private:  $PRIVATE"
echo "  endpoint: $TARGET_ENDPOINT"
[ -n "$PROXY" ] && echo "  proxy:    $PROXY"

# 大文件（视频）走 LFS 分片上传，普通 upload 并发高、容易在代理下卡死；
# 有超过 50MB 的文件时改用 upload-large-folder（单 worker，可断点续传）。
BIG=$(find "$DATASET_ROOT" -type f -size +50M | head -1)
if [ -n "$BIG" ]; then
  echo "  detect  : 存在 >50MB 文件，使用 upload-large-folder（--num-workers 1）"
  "$HF_BIN" upload-large-folder "$REPO_ID" "$DATASET_ROOT" \
    --repo-type dataset --num-workers 1
else
  ARGS=(upload "$REPO_ID" "$DATASET_ROOT" --type dataset
        --commit-message "Add $(basename "$DATASET_ROOT") (${EPISODES} episodes)")
  if [ "$PRIVATE" = "true" ]; then
    ARGS+=(--private)
  fi
  "$HF_BIN" "${ARGS[@]}"
fi

log "完成"
echo "https://huggingface.co/datasets/$REPO_ID"
echo
echo "如果 repo 之前已存在且是公开的，--private 不会改变已有 repo 的可见性。"
