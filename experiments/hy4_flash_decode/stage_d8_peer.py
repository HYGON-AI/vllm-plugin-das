# SPDX-License-Identifier: Apache-2.0
"""Build isolated HY4-Flash EP8 MLS candidate from a locally provided S7 V48 bundle."""

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path("hcu_vllm_das/models/hy_v4_flash")
LIB = Path("deepgemm/mega/_C.cpython-312-x86_64-linux-gnu.so")
OWNER = "deepep1536_w4a8_moe.py"


def checked(path, digest):
    data = path.read_bytes()
    if path.resolve() != path.absolute() or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unverified input {path}")
    return data


def change(code, before, after):
    if code.count(before) != 1:
        raise ValueError(before)
    return code.replace(before, after)


def stage(work):
    peer = work.parent / "peer30"
    ref = peer / "s7/ep8pack46/adapter_extension/src" / ROOT / "d8mega.py"
    runtime = peer / "runtime"
    source = work / "superdp8d"
    destination = work / "d8peer_mls"
    checked(
        runtime / LIB,
        "2ceafcf080e0d5a5cc1fb3819e62d752518754d33287eb820e8ad4d4baaa37fb",
    )
    module = checked(
        ref, "c54473b1e75f1722fe8cf9b82babdd01fd1774770629f7dee84c170bace7287f"
    ).decode()
    code = checked(
        source / ROOT / OWNER,
        "e99b1d04c2c7bdd9f3675f128bfaabf6562e151c07263ea405eacaa735533c93",
    ).decode()
    module = change(
        module,
        "'/workspace/dg27h/' in _C.__file__",
        f"_C.__file__ == {str(destination / LIB)!r}",
    )
    module = change(
        module,
        "mega.tile256_gate_up(raw1.detach())",
        "mega.tile256_gate_up(raw1.detach().clone())",
    )
    module = change(
        module,
        "assert mega.w4a8_mls_enabled_for_config(512,128,16,1536,1536,8)",
        """if not mega.w4a8_mls_enabled_for_config(512,128,16,1536,1536,8):
            raise RuntimeError("EP8 MLS unavailable")
        if not __debug__ or os.getenv("DG_HY41_EP8") != "1":
            raise RuntimeError("Expected guarded EP8 diagnostic")""",
    )
    code = change(
        code,
        "            self._packed.pack(deepgemm.pack_w4a8_moe_hipc_weight)",
        """            if not hasattr(self, "_d8mega"):
                from .d8mega import D8Mega
                self._d8mega = D8Mega(self, layer)
            self._packed.pack(deepgemm.pack_w4a8_moe_hipc_weight)""",
    )
    code = change(
        code,
        "        return self.moe_kernel.apply(hidden_states=x,",
        """        mega = self._d8mega
        if not mega.logged:
            mega.verify(lambda z, i, w: self._reference(layer, z, w, i))
        return mega.run(x, topk_ids, topk_weights)

    def _reference(self, layer, x, topk_weights, topk_ids):
        return self.moe_kernel.apply(hidden_states=x,""",
    )
    compile(code, OWNER, "exec")
    compile(module, "d8mega.py", "exec")
    if (source / "deepgemm").exists() or (source / ROOT / "d8mega.py").exists():
        raise ValueError("Unexpected source overlays")
    shutil.copytree(source, destination, symlinks=True)
    shutil.copytree(
        runtime / "deepgemm",
        destination / "deepgemm",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (destination / ROOT / OWNER).write_text(code)
    (destination / ROOT / "d8mega.py").write_text(module)
    # Dedicated launcher only. No global exports into serving containers.
    launch = change((work / "godp8d.sh").read_text(), "superdp8d", "d8peer_mls")
    launch = change(
        launch,
        '"$c" python3',
        """"$c" env DG_MEGA_PEER_MEMORY=ipc DG_W4A8_MLS=1 DG_W4A8_MLS_DECODE=2 DG_W4A8_MLS_DECODE_BF16=1 W4A8_HANG_FIX=0 DG_HY41_EP8=1 DG_HY41_EP8_TAIL=3 DG_HY41_EP8_COOP_A=1 DG_HY41_EP8_DIRECT=1 DG_W4A8_MLS_DECODE_GRID=128 python3""",
    )
    (work / "god8peer.sh").write_text(launch)


if __name__ == "__main__":
    stage(Path(sys.argv[1]).resolve())
