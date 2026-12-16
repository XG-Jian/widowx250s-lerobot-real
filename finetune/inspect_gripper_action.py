#!/usr/bin/env python3
"""查看 LeRobot 数据集里某一集的夹爪动作（action[6]）和实测开度（state[6]）。

支持三种 action[6] 语义，并自动识别：

  * velocity : 连续扳机速度 v ∈ [-1, 1]（旧采集方式）
  * position : 目标 left_finger 开度（米，约 0.013–0.037；当前采集方式）
  * binary   : 0/1 开合

用法（在有 pyarrow/pandas 的 LeRobot venv 中）：

    ~/lerobot/.venv/bin/python finetune/inspect_gripper_action.py \
        --root ~/datasets/<name> --episode 0

需要强制指定语义时：

    ... --action-mode position

导出 CSV：

    ... --csv ~/Wn250s-EVO1/outputs/analysis/<name>_ep0_gripper.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
from common.units import norm_to_mm  # noqa: E402


def sparkline(values: np.ndarray, lo: float, hi: float) -> str:
    blocks = "▁▂▃▄▅▆▇█"
    out = []
    for v in values:
        t = 0.0 if hi <= lo else (float(v) - lo) / (hi - lo)
        t = min(1.0, max(0.0, t))
        out.append(blocks[int(round(t * (len(blocks) - 1)))])
    return "".join(out)


def detect_action_mode(v: np.ndarray, arm: np.ndarray | None = None) -> str:
    """Guess whether action[6] is velocity, position (m), binary, or normalized."""
    finite = v[np.isfinite(v)]
    if len(finite) == 0:
        return "unknown"
    lo = float(finite.min())
    hi = float(finite.max())
    unique = np.unique(np.round(finite, 6))
    arm_degrees = bool(
        arm is not None
        and np.isfinite(arm).any()
        and float(np.nanmax(np.abs(arm))) > 5.0
    )

    # New contract: arm in degrees, gripper normalized over the full travel.
    if arm_degrees and 0.0 <= lo and hi <= 1.0:
        return "normalized"

    # 0/1 labels (also catches a nearly-all-0 or nearly-all-1 episode).
    if np.all(np.isin(unique, (0.0, 1.0))):
        return "binary"

    # Native radians + millimetres contract.
    if not arm_degrees and 10.0 <= lo and hi <= 50.0:
        return "millimeters"

    # Target left-finger opening in metres.  The teleop range is roughly
    # 0.015–0.037 m; accept a small margin for calibration/contact stops.
    if 0.005 <= lo and hi <= 0.050:
        return "position"

    # Legacy joystick velocity.
    if lo < -0.05:
        return "velocity"

    # Normalized position/binary-like data is ambiguous; prefer binary.
    if 0.0 <= lo and hi <= 1.0:
        return "binary"
    return "velocity"


def direction_label(delta: np.ndarray, deadband: float) -> np.ndarray:
    labels = np.full(len(delta), "hold", dtype=object)
    labels[delta > deadband] = "open"
    labels[delta < -deadband] = "close"
    return labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/datasets/evo1_wx250s_banana_v1")
    ap.add_argument("--episode", type=int, default=-1, help="集号，-1 表示最后一集")
    ap.add_argument("--csv", default="", help="导出 CSV 路径（可选）")
    ap.add_argument(
        "--action-mode",
        choices=("auto", "velocity", "position", "millimeters", "normalized", "binary"),
        default="auto",
        help="action[6] 语义；默认自动识别",
    )
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"没有找到 parquet：{root}/data")

    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if "episode_index" not in df.columns:
        raise SystemExit("parquet 里没有 episode_index 列")

    episodes = sorted(df["episode_index"].unique())
    if not episodes:
        raise SystemExit("数据集里没有 episode")
    if args.episode >= 0 and args.episode >= len(episodes):
        raise SystemExit(
            f"--episode {args.episode} 越界；共 {len(episodes)} 集（0–{len(episodes)-1}）"
        )
    ep = episodes[args.episode] if args.episode >= 0 else episodes[-1]
    d = df[df["episode_index"] == ep].sort_values("frame_index").reset_index(drop=True)
    if d.empty:
        raise SystemExit(f"第 {ep} 集没有数据")

    act = np.stack(d["action"].to_numpy())
    st = np.stack(d["observation.state"].to_numpy())
    if act.ndim != 2 or act.shape[1] < 7 or st.ndim != 2 or st.shape[1] < 7:
        raise SystemExit(
            f"action/state 维度不符合预期：action={act.shape}, state={st.shape}，需要至少 7 维"
        )

    action6 = np.nan_to_num(act[:, 6].astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    mode = args.action_mode
    if mode == "auto":
        mode = detect_action_mode(action6, act[:, 0:6])
    if mode == "normalized":
        pos_mm = np.nan_to_num(norm_to_mm(st[:, 6].astype(float)), nan=np.nan)
    elif mode == "millimeters":
        pos_mm = np.nan_to_num(st[:, 6].astype(float), nan=np.nan)
    else:
        pos_mm = np.nan_to_num(st[:, 6].astype(float) * 1000.0, nan=np.nan)
    ts = d["timestamp"].to_numpy().reshape(-1).astype(float)
    dt = np.diff(ts)
    median_dt = float(np.median(dt)) if len(dt) else 0.0
    fps = 1.0 / median_dt if median_dt > 0 else 30.0

    print("=" * 74)
    print(f"数据集 : {root}")
    print(f"集号   : {ep}（共 {len(episodes)} 集，本集 {len(d)} 帧，约 {len(d)/fps:.1f} s，{fps:.0f} fps）")
    print(f"action : {mode}")
    print("=" * 74)

    # ------------------------------------------------------------ action stats
    if mode in ("position", "millimeters"):
        target_mm = action6 if mode == "millimeters" else action6 * 1000.0
        delta = np.diff(target_mm)
        dirs = direction_label(delta, deadband=0.02)
        n_open = int((dirs == "open").sum())
        n_close = int((dirs == "close").sum())
        n_hold = int((dirs == "hold").sum())
        print("\n[action[6]]  夹爪目标开度 left_finger（mm）")
        print(f"  最小 / 最大 / 均值 : {target_mm.min():.2f} / {target_mm.max():.2f} / {target_mm.mean():.2f} mm")
        print(f"  不同取值个数       : {len(np.unique(np.round(target_mm, 3)))}")
        print(f"  目标增大(>0.02mm/帧) {n_open:5d} 帧 ({n_open/max(1,len(delta))*100:4.1f}%)")
        print(f"  目标不变            {n_hold:5d} 帧 ({n_hold/max(1,len(delta))*100:4.1f}%)")
        print(f"  目标减小(<-0.02mm/帧) {n_close:5d} 帧 ({n_close/max(1,len(delta))*100:4.1f}%)")
        spark_values = target_mm
        spark_lo = float(target_mm.min())
        spark_hi = float(target_mm.max())
        spark_label = "[目标mm]"
    elif mode == "normalized":
        target_norm = action6
        target_mm = norm_to_mm(target_norm)
        delta = np.diff(target_norm)
        dirs = direction_label(delta, deadband=0.001)
        n_open = int((dirs == "open").sum())
        n_close = int((dirs == "close").sum())
        n_hold = int((dirs == "hold").sum())
        print("\n[action[6]]  夹爪归一化目标开度（0=全闭，1=全开）")
        print(f"  最小 / 最大 / 均值 : {target_norm.min():.3f} / {target_norm.max():.3f} / {target_norm.mean():.3f}")
        print(f"  对应 left_finger   : {target_mm.min():.1f}–{target_mm.max():.1f} mm")
        print(f"  不同取值个数       : {len(np.unique(np.round(target_norm, 5)))}")
        print(f"  目标增大 {n_open:5d} 帧 ({n_open/max(1,len(delta))*100:4.1f}%)")
        print(f"  目标不变 {n_hold:5d} 帧 ({n_hold/max(1,len(delta))*100:4.1f}%)")
        print(f"  目标减小 {n_close:5d} 帧 ({n_close/max(1,len(delta))*100:4.1f}%)")
        spark_values = target_norm
        spark_lo, spark_hi = 0.0, 1.0
        spark_label = "[0..1]"
    elif mode == "binary":
        n_close = int((action6 >= 0.5).sum())
        n_open = int((action6 < 0.5).sum())
        print("\n[action[6]]  夹爪二值动作（0=张开，1=闭合）")
        print(f"  最小 / 最大 / 均值 : {action6.min():+.3f} / {action6.max():+.3f} / {action6.mean():+.3f}")
        print(f"  不同取值个数       : {len(np.unique(np.round(action6, 6)))}")
        print(f"  张开(<0.5) {n_open:5d} 帧 ({n_open/len(action6)*100:4.1f}%)")
        print(f"  闭合(>=0.5) {n_close:5d} 帧 ({n_close/len(action6)*100:4.1f}%)")
        spark_values = action6
        spark_lo, spark_hi = 0.0, 1.0
        spark_label = "[0/1]"
    else:
        n_open = int((action6 > 0.08).sum())
        n_hold = int((np.abs(action6) <= 0.08).sum())
        n_close = int((action6 < -0.08).sum())
        print("\n[action[6]]  夹爪归一化速度 v（-1=闭到底，0=保持，+1=开到底）")
        print(f"  最小 / 最大 / 均值 : {action6.min():+.3f} / {action6.max():+.3f} / {action6.mean():+.3f}")
        print(f"  不同取值个数       : {len(np.unique(np.round(action6, 4)))}")
        print(f"  张开(>+0.08) {n_open:5d} 帧 ({n_open/len(action6)*100:4.1f}%)")
        print(f"  保持(|v|<=0.08) {n_hold:5d} 帧 ({n_hold/len(action6)*100:4.1f}%)")
        print(f"  闭合(<-0.08) {n_close:5d} 帧 ({n_close/len(action6)*100:4.1f}%)")
        spark_values = action6
        spark_lo, spark_hi = -1.0, 1.0
        spark_label = "[v]"

    # ------------------------------------------------------------ state stats
    print("\n[state[6]]  夹爪实测开度 left_finger（mm）")
    print(f"  最小 / 最大 / 均值 : {np.nanmin(pos_mm):.2f} / {np.nanmax(pos_mm):.2f} / {np.nanmean(pos_mm):.2f} mm")
    print(f"  起点 → 终点        : {pos_mm[0]:.2f} → {pos_mm[-1]:.2f} mm")
    dpos = np.abs(np.diff(pos_mm))
    max_jump = float(np.nanmax(dpos)) if len(dpos) else 0.0
    print(f"  相邻帧最大跳动      : {max_jump:.2f} mm")

    # ------------------------------------------------------------ sparkline
    cols = 64
    idx = np.linspace(0, len(action6) - 1, cols).astype(int)
    print(f"\n{spark_label:<9}min {sparkline(spark_values[idx], spark_lo, spark_hi)} max")
    print("[开度mm] %.1f " % np.nanmax(pos_mm)
          + sparkline(pos_mm[idx], float(np.nanmin(pos_mm)), float(np.nanmax(pos_mm)))
          + " %.1f" % np.nanmin(pos_mm))

    # ------------------------------------------------------------ sample table
    print("\n采样表（每 0.5 s 取一帧）")
    if mode in ("position", "millimeters"):
        print(f"{'t(s)':>6} {'frame':>6} {'target(mm)':>11} {'state(mm)':>10}")
    elif mode == "normalized":
        print(f"{'t(s)':>6} {'frame':>6} {'target(0-1)':>12} {'state(mm)':>10}")
    else:
        print(f"{'t(s)':>6} {'frame':>6} {'action[6]':>10} {'state(mm)':>10}")
    step = max(1, int(round(fps * 0.5)))
    for i in range(0, len(d), step):
        a = action6[i] * 1000.0 if mode == "position" else action6[i]
        print(f"{ts[i]:6.2f} {int(d['frame_index'].iloc[i]):6d} {a:11.3f} {pos_mm[i]:10.2f}")

    # ------------------------------------------------------------ events
    print("\n动作切换事件（前 20 条）")
    events = []
    if mode in ("position", "millimeters"):
        scale = 1.0 if mode == "millimeters" else 1000.0
        delta = np.diff(action6 * scale)
        dirs = direction_label(delta, deadband=0.02)
        prev = None
        for i, label in enumerate(dirs, start=1):
            if label != prev:
                events.append((ts[i], label, action6[i] * scale, pos_mm[i]))
                prev = label
        for t, label, target, pos in events[:20]:
            name = {"open": "开", "close": "闭", "hold": "保持"}[label]
            print(f"  t={t:6.2f}s  {name:2s}  目标={target:6.2f} mm  实测={pos:6.2f} mm")
    elif mode == "normalized":
        delta = np.diff(action6)
        dirs = direction_label(delta, deadband=0.001)
        prev = None
        for i, label in enumerate(dirs, start=1):
            if label != prev:
                events.append((ts[i], label, action6[i], pos_mm[i]))
                prev = label
        for t, label, target, pos in events[:20]:
            name = {"open": "开", "close": "闭", "hold": "保持"}[label]
            print(
                f"  t={t:6.2f}s  {name:2s}  "
                f"目标={target:.3f} ({norm_to_mm(target):.1f} mm)  "
                f"实测={pos:6.2f} mm"
            )
    elif mode == "binary":
        prev = None
        for i, x in enumerate(action6):
            state = "close" if x >= 0.5 else "open"
            if state != prev:
                events.append((ts[i], state, x, pos_mm[i]))
                prev = state
        for t, state, x, pos in events[:20]:
            print(f"  t={t:6.2f}s  {state:5s}  action={x:+.3f}  实测={pos:6.2f} mm")
    else:
        prev = None
        for i, x in enumerate(action6):
            state = "close" if x < -0.08 else ("open" if x > 0.08 else "hold")
            if state != prev:
                events.append((ts[i], state, x, pos_mm[i]))
                prev = state
        for t, state, x, pos in events[:20]:
            print(f"  t={t:6.2f}s  {state:5s}  v={x:+.3f}  实测={pos:6.2f} mm")

    if args.csv:
        out = Path(args.csv).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "t": ts,
            "frame_index": d["frame_index"].to_numpy(),
            "action_mode": mode,
            "action6": action6,
            "action6_mm": (
                norm_to_mm(action6)
                if mode == "normalized"
                else (action6 if mode == "millimeters" else action6 * 1000.0)
            ),
            "state_mm": pos_mm,
        }).to_csv(out, index=False)
        print(f"\nCSV 已导出：{out}")


if __name__ == "__main__":
    main()