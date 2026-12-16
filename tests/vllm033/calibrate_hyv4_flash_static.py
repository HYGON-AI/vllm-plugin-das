# SPDX-License-Identifier: Apache-2.0
"""CPU-only HY4 Flash static EP16 calibration for a single P or D directory."""
import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="16 JSON files with per-rank logical counts for layers 1..41")
    parser.add_argument("--role", choices=("p", "d"), required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Plan filename. Statistics go to <stem>.summary.json.")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adapter_extension/src"))
    from hcu_vllm_das.models.hy_v4_flash.flash_static_calibration import calibrate

    try:
        result = calibrate(args.input_dir, args.role, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
