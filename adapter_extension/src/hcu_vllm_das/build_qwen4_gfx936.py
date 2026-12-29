# SPDX-License-Identifier: Apache-2.0
"""Build selected gfx936 libraries from an installed wheel, outside site-packages."""

import argparse
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

KERNELS = {
    "fast_metadata": (
        "fast_metadata/fast_metadata.hip",
        "VLLM_HCU_FAST_METADATA_LIB",
    ),
    "ipc_agrs": (
        "ipc_agrs/ipc_agrs.hip",
        "VLLM_HCU_IPC_AGRS_LIB",
    ),
    "skinny_lm_head": (
        "skinny_lm_head/skinny_lm_head.hip",
        "VLLM_HCU_SKINNY_LM_HEAD_LIB",
    ),
    "gdn_conv_ssm_mtp_nt": (
        "gdn_conv_ssm_mtp_decode/gdn_conv_ssm_mtp_nt.hip",
        "VLLM_HCU_GDN_NT_SSM_LIB",
    ),
    "moe_map_sort": (
        "moe_sort/moe_map_sort.hip",
        "VLLM_HCU_MOE_MAP_SORT_LIB",
    ),
    "masked_moe_sum": (
        "masked_moe_sum/masked_moe_sum.hip",
        "VLLM_HCU_MASKED_MOE_SUM_LIB",
    ),
}


def build_library(name: str, library: Path) -> None:
    source = Path(__file__).resolve().parent / "csrc" / KERNELS[name][0]
    compiler = os.environ.get("HIPCC") or "hipcc"
    if os.path.dirname(compiler):
        compiler = os.path.abspath(compiler)
    library.parent.mkdir(parents=True, exist_ok=True)
    # Workers can start together. Never dlopen another worker's partial file.
    with tempfile.TemporaryDirectory(dir=library.parent) as tmp:
        staged = Path(tmp) / library.name
        # DTK 2610 splits output paths containing spaces during device linking.
        subprocess.run(
            [
                compiler,
                "-x",
                "hip",
                "--offload-arch=gfx936",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(source),
                "-o",
                staged.name,
            ],
            cwd=tmp,
            check=True,
        )
        staged.replace(library)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("kernels", nargs="+", choices=sorted(KERNELS))
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    exports = []
    # Each invocation owns its staging files. Never expose partial .so files
    # to the plugin, even if compilation fails or another build is in flight.
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        for name in dict.fromkeys(args.kernels):
            _, variable = KERNELS[name]
            library = output / f"lib{name}_v1.so"
            build_library(name, library)
            exports.append(f"export {variable}={shlex.quote(str(library))}")
        env_file = Path(tmp) / "kernels.env"
        env_file.write_text("\n".join(exports) + "\n", encoding="utf-8")
        env_file.replace(output / env_file.name)
    print(
        f"Built {len(exports)} libraries. To enable: source {shlex.quote(str(output / 'kernels.env'))}"
    )


if __name__ == "__main__":
    main()
