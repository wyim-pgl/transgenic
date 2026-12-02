"""CloudBank Step 3 DDP launcher with optional 48 GB VRAM mode (--freeze-hyena-to-2)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

OPS_DIR = Path(os.environ.get("STEP3_OPS_DIR", "/work/ops/step3_biptr_v2_20261202"))
REPO_DIR = Path(os.environ.get("STEP3_REPO_DIR", "/work/repo"))
sys.path.insert(0, str(OPS_DIR))
sys.path.insert(0, str(REPO_DIR / "src"))
sys.path.insert(0, str(REPO_DIR))

import train_step3_ddp as base_trainer  # noqa: E402


def main():
    if "--freeze-hyena-to-2" in sys.argv:
        sys.argv.remove("--freeze-hyena-to-2")
        orig_flag = base_trainer.step3_trainable_flag

        def flag_2hyena(name: str) -> bool:
            if name.startswith("base.transgenic.encoder.hyena."):
                return (".layers.10." in name) or (".layers.11." in name) or (".ln_f." in name)
            return orig_flag(name)

        base_trainer.step3_trainable_flag = flag_2hyena
        if int(os.environ.get("RANK", "0")) == 0:
            print("[CloudBank 48GB Mode] Freezing Hyena layers 0..9 (training 10..11 + ln_f)", flush=True)

    base_trainer.main()


if __name__ == "__main__":
    main()
