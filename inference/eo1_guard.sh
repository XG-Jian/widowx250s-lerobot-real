#!/usr/bin/env bash
# 大模型部署前的资源闸门 + 内存上限保护。
#
# 用法：
#   bash eo1_guard.sh [--gpu-mib 7000] [--mem-gib 20] -- <命令...>
#
# 作用：
#   1) 拒绝同时存在第二个模型进程（infer_check / lerobot-rollout / lerobot-train）
#   2) 可用内存不足时直接退出，避免触发系统级 OOM 把桌面带崩
#   3) 用 systemd cgroup 给进程设内存上限（MemorySwapMax=0），超限只杀本进程
#   4) 结束后打印峰值内存
set -euo pipefail

GPU_MIB=0
MEM_GIB=20
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu-mib) GPU_MIB="${2:?}"; shift 2 ;;
    --mem-gib) MEM_GIB="${2:?}"; shift 2 ;;
    --) shift; break ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { echo "用法: eo1_guard.sh [--gpu-mib N] [--mem-gib N] -- <命令...>" >&2; exit 2; }

fail() { echo "[guard] 拒绝执行：$*" >&2; exit 1; }

# 1) 单实例：只看真正的 python/lerobot 进程，避免匹配到本脚本自己的命令行
found=0
: >/tmp/eo1_guard_pids.txt
for pid in $(pgrep -f 'infer_check\.py|lerobot-rollout|lerobot-train|lerobot-record' 2>/dev/null || true); do
  [ "$pid" = "$$" ] && continue
  [ "$pid" = "$PPID" ] && continue
  comm=$(cat "/proc/$pid/comm" 2>/dev/null || true)
  case "$comm" in
    python*|lerobot*) echo "[guard] $pid $comm: $(tr '\0' ' ' </proc/$pid/cmdline 2>/dev/null | cut -c1-120)" >>/tmp/eo1_guard_pids.txt; found=1 ;;
  esac
done
if [ "$found" = "1" ]; then
  echo "[guard] 已存在模型进程：" >&2
  cat /tmp/eo1_guard_pids.txt >&2
  fail "请先结束上面的进程再运行"
fi

# 2) 内存
AVAIL_KB=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
AVAIL_GIB=$(( AVAIL_KB / 1024 / 1024 ))
echo "[guard] MemAvailable=${AVAIL_GIB} GiB（要求 ≥ ${MEM_GIB} GiB）"
[ "$AVAIL_GIB" -ge "$MEM_GIB" ] || fail "可用内存不足，先关闭浏览器/IDE 或重启桌面会话"

# 3) 显存（可选）
if [ "$GPU_MIB" -gt 0 ]; then
  read -r USED TOTAL <<<"$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr ',' ' ')"
  FREE=$(( TOTAL - USED ))
  echo "[guard] GPU free=${FREE} MiB（要求 ≥ ${GPU_MIB} MiB，已用 ${USED}/${TOTAL}）"
  [ "$FREE" -ge "$GPU_MIB" ] || fail "显存不足；请关闭桌面（Ctrl+Alt+F3）或其它占用显存的进程"
fi

# 4) 带 cgroup 上限执行
CAP="${MEM_GIB}G"
echo "[guard] 启动（MemoryMax=${CAP}, MemorySwapMax=0）：$*"
set +e
systemd-run --user --scope --quiet \
  -p MemoryMax="$CAP" -p MemorySwapMax=0 -p MemoryHigh="$CAP" \
  /usr/bin/time -v "$@"
RC=$?
set -e
if [ "$RC" -eq 137 ] || [ "$RC" -eq 9 ]; then
  echo "[guard] 进程被 cgroup 因内存超限终止（未影响系统）" >&2
fi
exit "$RC"