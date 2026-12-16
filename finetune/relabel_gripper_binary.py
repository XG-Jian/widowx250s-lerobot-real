#!/usr/bin/env python3
"""把香蕉数据集 action[6] 从连续速度 v 重标成二值 0/1（0=张开，1=闭合）。

标注方法（最便宜的离线重标）：
  直接用采集时操作者的扳机意图做状态机：
      v ≤ -0.08  → 1（闭合）
      v ≥ +0.08  → 0（张开）
      其余       → 保持上一状态
  这与采集侧“扳机按下即开始闭合/张开”的语义一致，不依赖夹爪最终停在哪。
  因此夹在 28–31 mm 的宽香蕉也会被正确标成“闭合”，不会因为固定位置阈值被误标。

用法：
  python ~/widowx_tools/finetune/relabel_gripper_binary.py \
    --src ~/datasets/evo1_wx250s_banana_v1 \
    --dst ~/datasets/evo1_wx250s_banana_binary_v1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

EDGE = 0.08


def intent_labels(v: np.ndarray, edge: float = EDGE) -> np.ndarray:
    state = 0
    labels = np.zeros(len(v), dtype=np.int8)
    for i, vi in enumerate(v):
        vi = float(vi)
        if vi <= -edge:
            state = 1
        elif vi >= edge:
            state = 0
        labels[i] = state
    return labels


def binary_stats(labels: np.ndarray) -> dict[str, float]:
    p = float(labels.mean())
    q = np.quantile(labels, [0.01, 0.1, 0.5, 0.9, 0.99])
    return {
        "min": float(labels.min()) if len(labels) else 0.0,
        "max": float(labels.max()) if len(labels) else 1.0,
        "mean": p,
        "std": float(np.sqrt(p * (1.0 - p))),
        "q01": float(q[0]),
        "q10": float(q[1]),
        "q50": float(q[2]),
        "q90": float(q[3]),
        "q99": float(q[4]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--edge", type=float, default=EDGE)
    args = ap.parse_args()

    src = Path(args.src).expanduser().resolve()
    dst = Path(args.dst).expanduser().resolve()
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"目标目录已存在且非空，拒绝覆盖：{dst}")
    dst.mkdir(parents=True, exist_ok=True)

    info = json.loads((src / "meta/info.json").read_text())
    total = int(info["total_frames"])
    print(f"源数据集：{src}")
    print(f"帧数={total} 集数={info['total_episodes']}")

    # ---------- 读取全部数据，按全局 index 排序 ----------
    files = sorted((src / "data").rglob("*.parquet"))
    frames = []
    for f in files:
        t = pq.read_table(f, columns=["index", "episode_index", "action"])
        frames.append(t.to_pandas())
    df = pd.concat(frames, ignore_index=True).sort_values("index").reset_index(drop=True)
    if len(df) != total:
        raise SystemExit(f"行数 {len(df)} != meta.total_frames {total}")
    if not np.array_equal(df["index"].to_numpy(), np.arange(total)):
        raise SystemExit("index 不是连续的 0..N-1，拒绝继续")

    actions = np.stack(df["action"].to_numpy())
    eps = df["episode_index"].to_numpy()

    # Refuse to silently turn an already-binary (or trigger-less) dataset into
    # all-open labels.  The state machine only flips on negative/positive
    # velocity; a 0/1 source would leave every frame at the initial 0.
    raw_grip = actions[:, 6]
    lo, hi = float(raw_grip.min()), float(raw_grip.max())
    arm_max = float(np.abs(actions[:, :6]).max())
    print(f"源 action[6] 范围: [{lo:.4f}, {hi:.4f}]，arm |max|={arm_max:.2f}")
    if arm_max > 5.0 and -0.001 <= lo and hi <= 1.001:
        raise SystemExit(
            "源数据是 degrees + 归一化夹爪 [0,1] 契约；"
            "该契约不是 0/1，不能用本脚本重标。请直接用于连续位置训练。"
        )
    if arm_max <= 5.0 and 10.0 <= lo and hi <= 50.0:
        raise SystemExit(
            "源数据是 radians + 毫米夹爪契约；"
            "该契约不是 0/1，不能用本脚本重标。请直接用于连续位置训练。"
        )
    if lo > -args.edge:
        if 0.005 <= lo and hi <= 0.050:
            kind = (
                "目标开度 position（米）。这类数据是连续位置目标，"
                "可以直接用于 Evo-1 位置动作训练，不需要也不应该重标成 0/1。"
            )
        elif np.all(np.isin(np.unique(np.round(raw_grip, 6)), (0.0, 1.0))):
            kind = "已经是 0/1 二值数据。"
        else:
            kind = "没有连续速度的闭合信号。"
        raise SystemExit(
            f"action[6] 最小值 {lo:.4f} > -edge {-args.edge:.3f}："
            f"源数据不是连续速度，而是{kind}拒绝重标。"
        )
    if hi < args.edge:
        raise SystemExit(
            f"action[6] 最大值 {hi:.4f} < edge {args.edge:.3f}："
            "源数据没有张开信号。拒绝重标。"
        )

    new_grip = np.zeros(total, dtype=np.int8)
    ep_stats: dict[int, dict[str, float]] = {}
    for ep in np.unique(eps):
        idx = np.where(eps == ep)[0]
        labels = intent_labels(actions[idx, 6], args.edge)
        new_grip[idx] = labels
        ep_stats[int(ep)] = binary_stats(labels)
        if ep in (0, 1):
            changes = np.where(np.diff(labels) != 0)[0] + 1
            print(
                f"  ep{ep}: 1 占比 {labels.mean():.1%}，切换点 "
                f"{[(int(i), int(labels[i])) for i in changes][:8]}"
            )

    print(f"全部：1（闭合）占比 {new_grip.mean():.1%}，0（张开）占比 {1 - new_grip.mean():.1%}")
    fracs = [ep_stats[int(ep)]["mean"] for ep in np.unique(eps)]
    print(f"每集闭合占比：min={min(fracs):.1%} max={max(fracs):.1%}")

    # ---------- 复制 meta，并更新统计 ----------
    shutil.copytree(src / "meta", dst / "meta")
    stats_path = dst / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    g = binary_stats(new_grip)
    for k, value in g.items():
        stats["action"][k][6] = value
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2))

    for f in sorted((dst / "meta/episodes").rglob("*.parquet")):
        table = pq.read_table(f)
        ep_col = table.column("episode_index").to_pylist()
        for key in ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99"):
            col = f"stats/action/{key}"
            if col not in table.schema.names:
                continue
            values = table.column(col).to_pylist()
            for row, ep in enumerate(ep_col):
                ep = int(ep)
                if ep not in ep_stats:
                    continue
                arr = list(values[row])
                arr[6] = ep_stats[ep][key]
                values[row] = arr
            table = table.set_column(
                table.schema.get_field_index(col), col, pa.array(values)
            )
        pq.write_table(table, f)

    # ---------- 重写 data，只改 action[6] ----------
    for f in files:
        rel = f.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        table = pq.read_table(f)
        idx = table.column("index").to_numpy()
        act = table.column("action").to_pylist()
        for row, gi in enumerate(idx):
            act[row][6] = float(new_grip[int(gi)])
        flat = pa.array(np.asarray(act, dtype=np.float32).ravel(), type=pa.float32())
        arr = pa.FixedSizeListArray.from_arrays(flat, 7)
        table = table.set_column(table.schema.get_field_index("action"), "action", arr)
        pq.write_table(table, out)

    # ---------- 视频：硬链接 ----------
    for f in (src / "videos").rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(f, out)
        except OSError:
            shutil.copy2(f, out)

    (dst / "README_relabel.md").write_text(
        "# 香蕉数据集：夹爪二值重标\n\n"
        f"源：{src}\n\n"
        "改动：仅 action[6]。0 = 张开，1 = 闭合。\n"
        "方法：按扳机意图做状态机，"
        f"v ≤ -{args.edge:g} 记为 1，v ≥ +{args.edge:g} 记为 0，中间保持。\n"
        "其余字段、视频、任务文本均未改动。\n",
        encoding="utf-8",
    )

    # ---------- 校验 ----------
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id=f"local/{dst.name}", root=str(dst), return_uint8=False)
    sample = ds[0]
    v0 = float(sample["action"][6])
    print(f"校验：LeRobotDataset 可读，frames={len(ds)}，dataset[0].action[6]={v0}")
    if v0 not in (0.0, 1.0):
        raise SystemExit("校验失败：action[6] 不是 0/1")
    print("OK：重标完成")


if __name__ == "__main__":
    main()