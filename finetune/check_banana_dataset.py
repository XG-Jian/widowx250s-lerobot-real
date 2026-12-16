#!/usr/bin/env python3
"""校验香蕉 LeRobot 数据集是否完整可用（CPU 可运行，不写任何文件）。

用法：
    python check_banana_dataset.py /mnt/workspace/data/evo1_wx250s_banana_v1
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    root = Path(sys.argv[1]).expanduser().resolve()
    info = json.loads((root / "meta/info.json").read_text())
    print("== meta/info.json ==")
    for k in ("codebase_version", "robot_type", "total_episodes", "total_frames", "fps"):
        print(f"{k}: {info.get(k)}")

    assert info["total_episodes"] == 160, f"episodes={info['total_episodes']} != 160"
    assert info["total_frames"] == 120602, f"frames={info['total_frames']} != 120602"
    assert info["fps"] == 30, f"fps={info['fps']} != 30"

    state_names = info["features"]["observation.state"]["names"]
    action_names = info["features"]["action"]["names"]
    print("state names:", state_names)
    print("action names:", action_names)
    assert len(state_names) == 7 and len(action_names) == 7

    parquets = sorted((root / "data").rglob("*.parquet"))
    videos = sorted((root / "videos").rglob("*.mp4"))
    print(f"data parquet: {len(parquets)}, video mp4: {len(videos)}")
    assert parquets, "no data parquet"
    assert videos, "no video files"

    df = pd.concat([pd.read_parquet(p) for p in parquets], ignore_index=True)
    print("rows:", len(df), "episodes:", df["episode_index"].nunique())
    assert len(df) == info["total_frames"], f"rows={len(df)}"
    assert df["episode_index"].nunique() == 160

    act = np.stack(df["action"].to_numpy())
    state = np.stack(df["observation.state"].to_numpy())
    v = act[:, 6]
    print(
        "action[6] v: min=%.3f max=%.3f mean=%.3f | v>0.08: %.1f%% v<-0.08: %.1f%%"
        % (v.min(), v.max(), v.mean(), (v > 0.08).mean() * 100, (v < -0.08).mean() * 100)
    )
    print(
        "state[6] pos mm: min=%.1f max=%.1f"
        % (state[:, 6].min() * 1000, state[:, 6].max() * 1000)
    )
    assert -1.01 <= v.min() and v.max() <= 1.01, "action[6] not in [-1,1]"
    assert 0.010 < state[:, 6].min() and state[:, 6].max() < 0.040, "state[6] not in meters"

    # 真正走一遍 LeRobot 读取链路（含视频解码）
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id="local/evo1_wx250s_banana_v1", root=str(root), return_uint8=False)
    sample = ds[0]
    print("== dataset[0] ==")
    for key, value in sorted(sample.items()):
        if hasattr(value, "shape"):
            print(f"  {key}: shape={tuple(value.shape)} dtype={getattr(value, 'dtype', None)}")
        else:
            print(f"  {key}: {type(value).__name__} = {str(value)[:80]}")
    assert "observation.images.image" in sample or "observation.images.image" in ds.meta.camera_keys
    print("OK: dataset is complete and readable")


if __name__ == "__main__":
    main()