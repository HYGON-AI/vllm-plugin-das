# SPDX-License-Identifier: Apache-2.0
"""CPU-only HY4 Flash static EP8/EP16 calibration for a P or D directory."""
import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="One JSON file per EP rank with logical counts for layers 1..41")
    parser.add_argument("--role", choices=("p", "d"), required=True)
    parser.add_argument("--ep-size", type=int, choices=(4, 8, 16), default=16,
                        help="P supports 4, 8 or 16; D supports 16")
    parser.add_argument("--source-ep-size", type=int, choices=(4, 8, 16),
                        help="Number of rank files; defaults to --ep-size. "
                             "Use 16 to plan preliminary EP8 maps from P16 routes.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Plan filename. Statistics go to <stem>.summary.json.")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adapter_extension/src"))
    from hcu_vllm_das.models.hy_v4_flash.flash_static_calibration import calibrate

    try:
        result = calibrate(args.input_dir, args.role, args.output,
                           ep_size=args.ep_size,
                           source_ep_size=args.source_ep_size)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
