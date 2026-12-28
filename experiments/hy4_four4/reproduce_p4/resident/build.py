#!/usr/bin/env python3
"""Rebuild resident-kernel sources from the versioned H32 experiment.

The input is the two-file H32 source snapshot in the plugin repository.
The external FlashMLA headers are required only when --compile is passed.
No source, wheel or service configuration is modified in place.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

BASE_REL = Path("experiments/hy4_four4/resume22/native_sources/h32_strided")
FLASH_REV = "52f346b143c6551104103692197f968a1948b764"
INCLUDE_REL = Path("csrc/gfx93/prefill/sparse/dsa_mls/legacy/include")
HEADERS = {
    "flash.h": "591dd5e131fa7aab6d2c3e3a051a6f8905ad9f2aa28da0cd1f3124a8df4a8656",
    "intrinsic_mls_ds.h": "3bd91afdcfa5c746c2e0a9753fcad168dc468862ad2399749d02c0b5d74a19c2",
}
PINS = {
    "dsa_base": (
        "e7de08ac3d082ebd53d671205ddbfbfcd7817b4f669173bb38bbdfa2c14f0166",
        "7618cd25844631132c75256b7082fb9077c94296d0dc2186c3a493e27b003d73",
    ),
    "dsa_wait4": (
        "ae7a9edff35cec8ad0daaca9237b75fe10df028182857b99c2355cb5e81ca30f",
        "fd77c6bb2b3cb41d605b77ff9716166c15c989ded8aab1e60b5d023ec6e582f5",
    ),
    "dsa_hot": (
        "b2379543feee95e965b6a4990adfcfe3705732d84a29e0c36da4ebdcd98f4fae",
        "2d188b5fd8b473df3fa7ce451ddf2c17df9777f25097a3ba46a454119aee34f6",
    ),
    "swa_base": (
        "662ba5febd2e917cb0cfa1a5ee8e6bc8d7209428b0ba217bc23953715b408faa",
        "19bd447556a6a616a1cf0a4150710cbbbae4507c70783ce945cf33121dbec788",
    ),
    "swa_hot": (
        "d44e1db8757d2f520dc6c6b32632d6246986807195711ce3a7b4f96b845f4b5a",
        "04d5c5414d295ab5ccaaff1fe43cce411a6ab57a91771d0e9342346b264e39f5",
    ),
}
SYMBOL = {32: "hy4_h32_strided", 64: "hy4_swa512"}
# HIP defaults to an ID derived from absolute build paths. Preserve the
# original driver IDs for these exact source pairs only, one per variant.
CUID = {
    "dsa_base": "8087f86516319037", "dsa_wait4": "67d0dcfa027adcf5",
    "dsa_hot": "8adf82604702f1ad", "swa_base": "b4a920883816aab3",
    "swa_hot": "fb15c38c394fd4b8",
}
FLAGS = """
-O3 -std=c++20 -shared -fPIC -ffast-math -DFLASH_MLA_BF16_TYPE=1
-DHIP_ENABLE_WARP_SYNC_BUILTINS -DDCU_ASM -fno-finite-math-only -mcode-object-version=6
-mllvm=-support-768-vgprs=true -mllvm=-disable-machine-sink -mllvm=-disable-code-sink
-mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false -mllvm=-allow-gvn-convergent-call=true
-mllvm=-disallow-uniform-vmed3-combine=true -mllvm=-hcu-pre-emit-load-store-opt=false
-mllvm=-amdgpu-early-inline-all=true -mllvm=-amdgpu-function-calls=false
--gpu-max-threads-per-block=256 --offload-arch=gfx938 -Rpass-analysis=kernel-resource-usage
""".split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected a unique edit at {before!r}")
    return text.replace(before, after)


def rename(header, hip, name):
    sym = "hy4_mls_resident_heads"
    return tuple(s.replace(sym, sym + "_" + name) for s in (header, hip))


def dsa_wait4(header, hip):
    # Both H32 waves issue pairs 8..0. Only pairs 8..4 are accessed before
    # the full wait. Keep both barriers and the H64 fallback unchanged.
    old = r'asm volatile("s_waitcnt vmcnt(2)\n\ts_barrier\n" ::: "memory");'
    new = old.replace("vmcnt(2)", "vmcnt(4)")
    header = once(header, old, "if constexpr (Heads == 32) { " + new + " } else { " + old + " }")
    return rename(header, hip, "dsa_wait4")


def dsa_hot(header, hip):
    # The hot H32 hint is tested independently from H64. Only expose the
    # H32 ABI for this candidate. Preserve the complete wait4 schedule.
    header = once(header, "static_assert(HeadDim == 576);",
                  "static_assert(HeadDim == 576 && Heads == 32);")
    header = header.replace("__builtin_expect(do_rescale,0)", "__builtin_expect(do_rescale,1)")
    hip = once(hip, "(heads != 32 && heads != 64)", "heads != 32")
    start, end = hip.index("    if (heads == 32) {"), hip.index("    return static_cast<int>")
    launch, = (line for line in hip[start:end].splitlines() if "<576, true, 32>" in line)
    hip = hip[:start] + "    " + launch.strip() + "\n" + hip[end:]
    return tuple(s.replace("_dsa_wait4", "_dsa_hot") for s in (header, hip))


def swa_base(header, hip):
    # Reconstruct the K512 control from the K2048 snapshot. Its compact
    # output ABI has no output-stride parameter.
    for before, after in (
        ("tile<120", "tile<24"), ("tile=120", "tile=24"),
        ("tile<127", "tile<31"), ("{},127);", "{},31);"),
    ):
        header = once(header, before, after)
    for before, after in (
        ("int hy4_h32_strided(", "int hy4_swa512("),
        ("int index_stride, int out_stride,", "int index_stride,"),
        ("(heads != 32 && heads != 64)", "(heads != 64)"),
        (" || out_stride < heads*512", ""),
        ("p.o_row_stride=out_stride;", "p.o_row_stride=heads*512;"),
    ):
        hip = once(hip, before, after)
    return header, hip


def swa_hot(header, hip):
    # Two waves for even pairs, two for odd pairs. The scalar offset only
    # addresses the source. The immediate applies both to the source and LDS.
    # Keep the exact per-wave issue order. Pair 8 retains the original guard.
    pair = r"""
    static_assert(Heads == 64);
    auto issue_adjacent = [&](auto even_c, MlsU32x2 coord) {
        constexpr int even = decltype(even_c)::value;
        static_assert(even == 0 || even == 2 || even == 4 || even == 6);
        constexpr int imm = even * 128;
        const int pair = even + (wave >> 1);
        const int address = __builtin_amdgcn_readfirstlane(
            shared_base + (8 - pair) * 2048 + (wave & 1) * 1024 - imm);
        const int column = __builtin_amdgcn_readfirstlane(pair * 128 - imm);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile(
            "s_mov_b32 m0, %1\n\ts_nop 0\n\t"
            "buffer_load_dwordx4 %0, %2, %3, idxen offen offset:%4, lds\n"
            :: "v"(coord), "s"(address), "s"(descriptor), "s"(column), "n"(imm)
            : "m0", "memory");
        __builtin_amdgcn_sched_barrier(0);
    };
"""
    header = once(header, "    auto read_k =", pair + "    auto read_k =")
    old = "    #define MLS_ISSUE(P) issue(std::integral_constant<int, P>{}, io)"
    header = once(header, old, old + "\n    #define MLS_PAIR(P) issue_adjacent(std::integral_constant<int, P>{}, io)")
    header = once(header, "    #undef MLS_ISSUE", "    #undef MLS_ISSUE\n    #undef MLS_PAIR")
    header = once(
        header,
        "\n".join(f"    MLS_ISSUE({p});" for p in range(7, -1, -1)),
        "\n".join(f"    MLS_PAIR({p});" for p in (6, 4, 2, 0)),
    )
    for high in (7, 3):
        header = once(
            header,
            " ".join(f"MLS_ISSUE({p});" for p in range(high, high - 4, -1)),
            " ".join(f"MLS_PAIR({p});" for p in (high - 1, high - 3)),
        )
    header = header.replace("__builtin_expect(do_rescale,0)", "__builtin_expect(do_rescale,1)")
    # The control wrapper rejects heads other than 64. Drop its dead H32
    # instantiation before compiling the H64-only paired loads.
    start, end = hip.index("    if (heads == 32) {"), hip.index("    return static_cast<int>")
    launch, = (line for line in hip[start:end].splitlines() if "<576, true, 64>" in line)
    hip = hip[:start] + "    " + launch.strip() + "\n" + hip[end:]
    return rename(header, hip, "swa_hot")


def sources(base):
    inputs = (base / "candidate.h", base / "native.hip")
    if tuple(map(digest, inputs)) != PINS["dsa_base"]:
        raise ValueError("H32 source hash mismatch")
    dsa = tuple(p.read_text() for p in inputs)
    swa = swa_base(*dsa)
    wait4 = dsa_wait4(*dsa)
    result = dict(dsa_base=dsa, dsa_wait4=wait4, dsa_hot=dsa_hot(*wait4),
                  swa_base=swa, swa_hot=swa_hot(*swa))
    for name, pair in result.items():
        hashes = tuple(hashlib.sha256(t.encode()).hexdigest() for t in pair)
        if hashes != PINS[name]:
            raise ValueError(f"Unexpected generated source for {name}")
    return result


def check_flash(root):
    include = root / INCLUDE_REL
    for rel, expected in HEADERS.items():
        if digest(include / rel) != expected:
            raise ValueError(f"Unreviewed header {rel}")
    if (root / ".git").exists():
        rev = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if rev != FLASH_REV:
            raise ValueError(f"FlashMLA expected {FLASH_REV}, got {rev}")
        subprocess.run(["git", "-C", str(root), "diff", "--exit-code", "--quiet",
                        "HEAD", "--", str(INCLUDE_REL)], check=True)
    return include


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path, help="New scratch directory")
    p.add_argument("--base", type=Path, default=BASE_REL)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--flashmla", type=Path, help="External FlashMLA checkout")
    p.add_argument("--aicc", default="aicc")
    args = p.parse_args()
    if args.compile and args.flashmla is None:
        p.error("--compile requires --flashmla")
    variants = sources(args.base)
    include = check_flash(args.flashmla.resolve()) if args.compile else None
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    for name, (header, hip) in variants.items():
        d = dest / name
        d.mkdir()
        (d / "candidate.h").write_text(header)
        (d / "native.hip").write_text(hip)
        h = 32 if name.startswith("dsa") else 64
        library = d / ("lib" + SYMBOL[h] + ".so")
        flags = [f"-cuid={CUID[name]}", *FLAGS]
        info = dict(variant=name, heads=h, keys=2048 if h == 32 else 512,
                    source_sha256=PINS[name], compiled=False, flags=flags)
        if args.compile:
            env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
                       CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
            with (d / "compile.log").open("x") as log:
                subprocess.run([args.aicc, *flags, "-I" + str(include),
                                str(d / "native.hip"), "-o", str(library)],
                               env=env, cwd=d, timeout=300, check=True,
                               stdout=log, stderr=subprocess.STDOUT)
            info.update(compiled=True, library_sha256=digest(library), headers=HEADERS)
        (d / "build.json").write_text(json.dumps(info, indent=2) + "\n")
        print(name, info.get("library_sha256", "source hashes verified"))


if __name__ == "__main__":
    main()
