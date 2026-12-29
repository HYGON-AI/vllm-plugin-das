# SPDX-License-Identifier: Apache-2.0
import ast
import hashlib
import tempfile
import unittest
from pathlib import Path

from stage_ihc import check, rewrite, rms_chain

MODEL = """
class HYV4FlashDecoderLayer(Base):
    def __init__(self):
        self.hc_mlp_layer = object()


# The pinned Core HYV4 backbone.
"""
BACKEND = """
def make_flash_hc_layer():
    if (torch.cuda.is_available()
            and torch.cuda.get_device_properties().gcnArchName.split(":")[0] == "gfx936"):
        return tuned
    return control
"""


class TestIhc(unittest.TestCase):
    def test_pinned_code_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            p = root / "file"
            p.write_text(MODEL)
            pins = {"file": hashlib.sha256(MODEL.encode()).hexdigest()}
            check(root, pins)
            p.write_text(BACKEND)
            with self.assertRaises(ValueError):
                check(root, pins)
            p.rename(root / "other")
            p.symlink_to(root / "other")
            with self.assertRaises(ValueError):
                check(root, {"file": hashlib.sha256(BACKEND.encode()).hexdigest()})

    def test_local_forward(self):
        model, backend = rewrite(MODEL, BACKEND)
        layer = ast.parse(model).body[0]
        self.assertEqual([f.name for f in layer.body], ["__init__", "_forward_ihc"])
        self.assertEqual(model.count("torch.ops.vllm.hcu_hy4_d_ihc_chain("), 1)
        self.assertIn("self.post_attention_layernorm.weight", model)
        self.assertIn('spec.rejection_sample_method == "standard"', backend)
        self.assertIn("spec.num_speculative_tokens == 3", backend)
        self.assertIn("return b.post(self.mlp(x), residual, gates), None", model)
        for pair in ((MODEL * 2, BACKEND), (MODEL, BACKEND * 2), (model, backend)):
            with self.assertRaises(ValueError):
                rewrite(*pair)

    def test_tp_scope(self):
        self.assertEqual(rewrite(MODEL, BACKEND), rewrite(MODEL, BACKEND, 4))
        for tp, other in ((4, 8), (8, 4)):
            _, backend = rewrite(MODEL, BACKEND, tp)
            self.assertIn(f"== ({tp}, 1, 1, 1, 1)", backend)
            self.assertNotIn(f"== ({other}, 1, 1, 1, 1)", backend)
            self.assertIn(f"TP{tp} D iHC chain selected", backend)
        with self.assertRaises(ValueError):
            rewrite(MODEL, BACKEND, 2)

    def test_draft_width(self):
        for k in (2, 3, 5):
            model, backend = rewrite(MODEL, BACKEND, 4, k)
            self.assertEqual(model, rewrite(MODEL, BACKEND)[0])
            self.assertIn(f"spec.num_speculative_tokens == {k}", backend)
            self.assertIn('spec.rejection_sample_method == "standard"', backend)
            self.assertEqual(backend.count("spec.num_speculative_tokens"), 1)
        for tp, k in [(4, 1), (4, 3.0), (4, 4), (8, 5), (8, 2)]:
            with self.assertRaises(ValueError):
                rewrite(MODEL, BACKEND, tp, k)

    def test_affine_cast_order(self):
        text = """@triton.jit
def _ihc_post_pre_rms_norm_stage2():
    return (output * reciprocal_rms * norm_weight)

def triton_ihc_post_pre_rms_norm():
    pass
"""
        source = rms_chain(text)
        self.assertIn(
            "(output * reciprocal_rms).to(output_ptr.dtype.element_ty).to(tl.float32) * norm_weight",
            source,
        )
        self.assertIn("bind_constructor(triton_ihc_post_pre_rms_norm", source)
        with self.assertRaises(ValueError):
            rms_chain(text.replace(" * norm_weight", ""))
