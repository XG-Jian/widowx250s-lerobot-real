#!/usr/bin/env python3
"""Dump Evo-1 model-space and postprocessed actions for one dataset frame.

This is the "raw model output" probe: it prints the first seven action dims
before and after the unnormalizer, plus the normalization stats that are
actually loaded.  It makes the Evo-1 padded 24-dim layout explicit.

Run with the LeRobot venv and PYTHONPATH cleared:

    env -u PYTHONPATH lerobot/.venv/bin/python \
      widowx_tools/diagnostics/inspect_evo1_actions.py \
      --model Wn250s-EVO1/models/egg_16000/pretrained_model \
      --dataset-root ~/datasets/wooden_egg_v1 --frame 200
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

HOME = Path.home()
DEFAULT_VLM = Path(os.environ.get("VLM_PATH", str(HOME / "evo1_deploy" / "models" / "InternVL3-1B-hf")))
DEFAULT_MODEL = Path(
    os.environ.get(
        "POLICY_PATH",
        str(Path(__file__).resolve().parents[1] / "models" / "egg_16000" / "pretrained_model"),
    )
)
DEFAULT_DATASET = Path(os.environ.get("DATASET_ROOT", str(HOME / "datasets" / "wooden_egg_v1")))

JOINTS = [
    "waist",
    "shoulder",
    "elbow",
    "forearm_roll",
    "wrist_angle",
    "wrist_rotate",
    "gripper",
]


def _fmt(values) -> str:
    return "[" + ", ".join(f"{float(v):+.4f}" for v in values) + "]"


def _show_stats(step, key: str) -> None:
    stats = getattr(step, "stats", None) or {}
    data = stats.get(key, {})
    if not data:
        print(f"  {key}: <no stats>")
        return
    print(f"  {key}:")
    for name in ("min", "max", "mean", "std"):
        value = data.get(name)
        if value is None:
            continue
        values = torch.as_tensor(value).reshape(-1).float().cpu()
        print(f"    {name:>4} first7={_fmt(values[:7])} shape={tuple(values.shape)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--dataset-repo", default="local/wooden_egg_v1")
    parser.add_argument("--frame", type=int, default=200)
    parser.add_argument("--vlm", type=Path, default=DEFAULT_VLM)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    if not (args.model / "config.json").is_file():
        raise SystemExit(f"checkpoint config missing: {args.model / 'config.json'}")
    if not (args.vlm / "config.json").is_file():
        raise SystemExit(f"VLM config missing: {args.vlm / 'config.json'}")

    # Importing the policy module registers the "evo1" config subclass.
    import lerobot.policies.evo1  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.evo1.modeling_evo1 import Evo1Policy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.processor.normalize_processor import (
        NormalizerProcessorStep,
        UnnormalizerProcessorStep,
    )

    cfg = PreTrainedConfig.from_pretrained(
        str(args.model),
        cli_overrides=[
            f"--vlm_model_name={args.vlm}",
            f"--device={args.device}",
            "--use_flash_attn=false",
        ],
    )
    cfg.pretrained_path = str(args.model)
    policy = Evo1Policy.from_pretrained(str(args.model), config=cfg)
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(args.model))

    print("=" * 78)
    print("MODEL")
    print(f"  path                 : {args.model}")
    print(f"  type                 : {cfg.type}")
    print(f"  chunk_size           : {cfg.chunk_size}")
    print(f"  n_action_steps       : {cfg.n_action_steps}")
    print(f"  max_state_dim        : {cfg.max_state_dim}")
    print(f"  max_action_dim       : {cfg.max_action_dim}")
    print(f"  postprocess_action_dim: {cfg.postprocess_action_dim}")
    print(f"  gripper_index        : {cfg.gripper_index}")
    print(f"  binarize_gripper     : {cfg.binarize_gripper}")
    print(f"  device               : {cfg.device} / {cfg.dtype}")
    print("  action dims [0:7]    : " + ", ".join(JOINTS))
    print("  NOTE: action dims are absolute joint angles, not XYZ/Z.")

    print("=" * 78)
    print("NORMALIZER STATS (loaded pipeline)")
    for step in pre.steps:
        if isinstance(step, NormalizerProcessorStep):
            _show_stats(step, "observation.state")
            _show_stats(step, "action")
    for step in post.steps:
        if isinstance(step, UnnormalizerProcessorStep):
            _show_stats(step, "action")

    dataset = LeRobotDataset(args.dataset_repo, root=str(args.dataset_root))
    frame = dataset[args.frame]
    obs = {
        "observation.images.image": frame["observation.images.image"],
        "observation.images.wrist_image": frame["observation.images.wrist_image"],
        "observation.images.side_image": frame["observation.images.side_image"],
        "observation.state": frame["observation.state"],
        "task": frame["task"],
    }

    with torch.inference_mode():
        batch = pre(obs)
        raw = policy.predict_action_chunk(batch)
        raw = raw.detach().float().cpu()
        action = post(raw).detach().float().cpu()
        state_raw = frame["observation.state"].detach().float().cpu()
        state_norm = batch["observation.state"].detach().float().cpu()

    print("=" * 78)
    print(f"DATASET FRAME {args.frame}")
    print(f"  task                 : {frame['task']!r}")
    print(f"  raw state[0:7]       : {_fmt(state_raw.reshape(-1)[:7])}")
    print(f"  normalized state[0:7]: {_fmt(state_norm.reshape(-1)[:7])}")
    print(f"  dataset action[0:7]  : {_fmt(frame['action'].reshape(-1)[:7])}")
    print(f"  raw chunk shape      : {tuple(raw.shape)}")
    print(f"  post action shape    : {tuple(action.shape)}")
    for i in (0, 10, 20):
        if i >= raw.shape[1]:
            continue
        print(
            f"  step {i:02d} raw[0:7]   : {_fmt(raw[0, i, :7])}\n"
            f"          post[0:7]  : {_fmt(action[0, i, :7])}"
        )
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())