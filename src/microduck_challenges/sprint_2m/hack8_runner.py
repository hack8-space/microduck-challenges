"""HACK8 optional warm-start support for local training."""

import os
from pathlib import Path

import torch

from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab_microduck.train_hook import _invoked_as_train


class Hack8OnPolicyRunner(MicroduckOnPolicyRunner):

    def __init__(
        self, env, train_cfg, log_dir=None,
        device="cpu", **kwargs
    ):
        super().__init__(
            env, train_cfg, log_dir, device, **kwargs
        )

        if log_dir is None or not _invoked_as_train():
            return

        if train_cfg.get("run_name") != "hack8-extreme-speed-v06":
            return

        source = os.environ.get("HACK8_WARM_START")

        if not source:
            raise RuntimeError(
                "V06 requires HACK8_WARM_START"
            )

        path = Path(source).expanduser().resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=True,
        )

        self.alg.load(
            checkpoint,
            load_cfg={
                "actor": True,
                "critic": True,
                "optimizer": False,
                "iteration": False,
                "rnd": False,
            },
            strict=True,
        )

        self.current_learning_iteration = 0
        self.env.unwrapped.common_step_counter = 0

        print("[HACK8] WARM START ACTIVE", flush=True)
        print(f"[HACK8] Source: {path}", flush=True)
        print(
            f"[HACK8] Source iteration: {checkpoint['iter']}",
            flush=True,
        )
        print("[HACK8] Actor and critic restored", flush=True)
        print("[HACK8] Optimizer and curriculum reset", flush=True)
