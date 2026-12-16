#!/usr/bin/env python3
"""在 CPU/GPU 上验证 Evo-1 权重能否完整加载（不训练、不读数据集）。

用法：
    python smoke_load_evo1.py \
      --policy /mnt/workspace/outputs/evo1_banana_a10_v2/stage2/checkpoints/060000/pretrained_model \
      --vlm /mnt/workspace/models/InternVL3-1B-hf \
      --device cpu
"""

import argparse
import time

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.evo1.modeling_evo1 import Evo1Policy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--vlm", required=True)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = ap.parse_args()

    t0 = time.time()
    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.device = args.device
    cfg.dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    cfg.attn_implementation = "sdpa"
    cfg.use_flash_attn = False
    cfg.vlm_model_name = args.vlm
    cfg.rtc_config = None

    policy = Evo1Policy.from_pretrained(args.policy, config=cfg, local_files_only=True)
    policy.to(args.device)
    policy.eval()

    total = sum(p.numel() for p in policy.parameters())
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"loaded in {time.time() - t0:.1f}s")
    print(f"params total={total/1e6:.1f}M trainable={trainable/1e6:.1f}M")
    print(
        "config: chunk_size=%s n_action_steps=%s stage=%s finetune_vlm=%s binarize_gripper=%s"
        % (
            cfg.chunk_size,
            cfg.n_action_steps,
            cfg.training_stage,
            cfg.finetune_vlm,
            cfg.binarize_gripper,
        )
    )
    if args.device == "cuda":
        print(f"cuda mem allocated={torch.cuda.memory_allocated()/2**20:.0f} MiB")
    print("OK: checkpoint loads end-to-end")


if __name__ == "__main__":
    main()