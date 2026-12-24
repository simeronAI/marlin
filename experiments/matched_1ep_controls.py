#!/usr/bin/env python3
"""Matched 1-epoch Ouro-1.4B schedule and gate controls."""
from __future__ import annotations

import argparse
import gc
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from balesni_ouro_huginn import ARM_REGISTRY, run_arm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    new_arms = {
        "j12_ouro14b_marlin_M1_cold_ungated": {
            "model_id": "ByteDance/Ouro-1.4B",
            "family": "ouro",
            "mode": "bridgecommit",
            "n_slots": 1,
            "use_aux": False,
            "p2_drop": 0.0,
            "R": 4,
            "micro_batch": 32,
            "lr": 3e-5,
        },
        "j12_ouro14b_discoloop_aux_1ep": {
            "model_id": "ByteDance/Ouro-1.4B",
            "family": "ouro",
            "mode": "discoloop",
            "n_slots": 1,
            "use_aux": True,
            "p2_drop": 0.0,
            "R": 4,
            "micro_batch": 32,
            "lr": 3e-5,
        },
        "j12_ouro14b_native_aux_1ep": {
            "model_id": "ByteDance/Ouro-1.4B",
            "family": "ouro",
            "mode": "native",
            "n_slots": 1,
            "use_aux": True,
            "p2_drop": 0.0,
            "R": 4,
            "micro_batch": 32,
            "lr": 3e-5,
        },
    }
    ARM_REGISTRY.update(new_arms)

    for arm_name in new_arms:
        run_arm(arm_name, work_dir=args.work_dir, epochs=1, seed=42)
        src = args.work_dir / "results" / f"{arm_name}_ep1.json"
        if src.exists():
            shutil.copy2(src, args.out_dir / src.name)
        gc.collect()


if __name__ == "__main__":
    main()
