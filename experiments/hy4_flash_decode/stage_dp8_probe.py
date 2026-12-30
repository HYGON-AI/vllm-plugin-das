# SPDX-License-Identifier: Apache-2.0
"""Split the DP8 native LL diagnostics without modifying values or masks."""
import hashlib
import shutil
import sys
from pathlib import Path

FILE = Path("hcu_vllm_das/models/hy_v4_flash/deepep1536_w4a8_moe.py")
PIN = "a3f519d18fbdfa06ff535affb0aad1a9f9f1b9e87ebe3ee54a758166ee63fb00"
OLD = """torch._assert_async(torch.isfinite(values).all() & torch.isfinite(weights).all(),
                                'Flash LL input or router weights are nonfinite')"""
NEW = """torch._assert_async(torch.isfinite(values).all(), 'Flash LL activation nonfinite')
            torch._assert_async(torch.isfinite(weights).all(), 'Flash LL router nonfinite')"""


def stage(src, dst):
    data = (src / FILE).read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN or data.decode().count(OLD) != 1:
        raise ValueError("Unexpected DP8 prepare implementation")
    code = data.decode().replace(OLD, NEW)
    compile(code, str(FILE), "exec")
    if (src / FILE).is_symlink() or (src / FILE).resolve() != src.resolve() / FILE:
        raise ValueError("Refuse linked implementation")
    phase = (src / PHASE).read_bytes()
    if hashlib.sha256(phase).hexdigest() != PHASE_PIN or (src / PHASE).is_symlink():
        raise ValueError("Unexpected native1536 phase source")
    phase = phase.decode()
    if phase.count(ANCHOR) != 1:
        raise ValueError("Unexpected handler binding")
    phase = phase.replace(ANCHOR, ANCHOR + CAPTURE)
    compile(phase, str(PHASE), "exec")
    shutil.copytree(src, dst, symlinks=True)
    (dst / PHASE).write_text(phase)
    (dst / FILE).write_text(code)


PHASE = FILE.with_name("deepep1536_phase.py")
PHASE_PIN = "768f81778c3494db1cd3d1da2faaf691123173b6fe0a9a5c58ed0387fb0af3c7"
ANCHOR = "        runner._hy4_native1536_graph_mask = mask"
CAPTURE = """
        # Core fills is_padding=True for the entire recording and bypasses
        # prepare_inputs. Keep the graph's existing scalar address stable.
        native_capture = runner.capture_model
        if ('capture_model' in runner.__dict__ or
                tuple(inspect.signature(native_capture).parameters) != ('profile_only',)):
            raise RuntimeError('Unexpected capture handler')

        @wraps(native_capture)
        def capture(this, *, profile_only=False):
            with torch.inference_mode():
                if this._hy4_native1536_graph_mask is not mask or mask.ndim != 0:
                    raise RuntimeError('DP8 graph mask changed')
                previous_mask = mask.clone()
                mask.zero_()
                try:
                    print('DP8 dummy capture mask cleared', os.getpid(), flush=True)
                    return native_capture(profile_only=profile_only)
                finally:
                    mask.copy_(previous_mask)

        runner.capture_model = MethodType(capture, runner)
"""


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
