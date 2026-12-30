# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace as Obj
from unittest import TestCase, skipUnless

from ep8_proof import check_text, read_flags
from ep8_slots import admit
from ep8_tail_checks import ROWS
from test_ep8_proof import service_log, trial


class Admission(TestCase):
    def test_active(self):
        class Group:
            num_layers = 1
            has_indexer = True

        class Special(Group):
            pass

        impl = Obj(
            _ep8_slots=True,
            _hcu_ops=Obj(),
            _hcu_d_swa_k512=True,
            _hcu_d_h32=False,
            kv_cache_dtype="fp8_ds_mla",
            dcp_world_size=1,
            index_group=Group(),
            index_group_index=0,
            need_to_return_lse_for_decode=False,
            _hcu_use_resident_hisparse=False,
        )
        meta = Obj(
            block_size=256,
            num_decode_tokens=12,
            num_actual_tokens=12,
            fp8_extra_metadata=Obj(),
            compact_prefill=None,
        )

        def ok(rows=12, h=64):
            return admit(impl, Group, meta, rows, h, Obj)

        self.assertTrue(ok())
        self.assertFalse(ok(h=32))
        self.assertFalse(ok(rows=11))
        for d in (
            {"index_group_index": 1},
            {"index_group": Special()},
            {"_hcu_use_resident_hisparse": True},
            {"dcp_world_size": 2},
            {"need_to_return_lse_for_decode": True},
            {"_ep8_slots": False},
        ):
            with self.subTest(d):
                self.assertFalse(
                    admit(Obj(**(vars(impl) | d)), Group, meta, 12, 64, Obj)
                )
        for d in (
            {"block_size": 32},
            {"num_decode_tokens": 6},
            {"compact_prefill": Obj()},
            {"num_actual_tokens": 13},
            {"fp8_extra_metadata": None},
        ):
            self.assertFalse(admit(impl, Group, Obj(**(vars(meta) | d)), 12, 64, Obj))
        impl._hcu_d_h32 = True
        self.assertTrue(ok(h=32))
        impl.index_group.num_layers = 2
        self.assertFalse(ok())

    def test_required_captures(self):
        t = trial()
        base = read_flags(t, "256k")
        t["env"]["HY4_EP8_SLOTS"] = "1"
        want = read_flags(t, "256k")
        cmds = [
            f"EP8_OWNED_SLOTS {p} {m} {w}"
            for p in range(8)
            for m in ROWS
            for w in (512, 2048)
        ]
        s = service_log() + "\n" + "\n".join(cmds)
        self.assertEqual(check_text(s, want)["moe"], 328)
        with self.assertRaises(ValueError):
            check_text(s.replace(cmds[1], ""), want)
        with self.assertRaises(ValueError):
            check_text(s, base)


@skipUnless(os.environ.get("TRITON_INTERPRET") == "1", "CPU Triton interpreter run")
class Oracle(TestCase):
    def test_interpret(self):
        import torch

        from ep8_slot_op import _ep8_mla_slots

        torch.manual_seed(3020)
        for p, stride in ((64, 64), (128, 128), (256, 3072)):
            for n, k in ((6, 512), (12, 2048), (48, 512), (48, 2048)):
                req = torch.arange(n, dtype=torch.int32) % 8
                req[-1] = -1
                req[-2] = 8
                pages = torch.randint(0, 2048, (8, 40), dtype=torch.int32)[:, :31]
                pages[:, 0] = 0
                keys = torch.randint(-p, p * 35, (n, 2048), dtype=torch.int32)
                keys[:, :6] = torch.tensor([-1, 0, 1, p - 1, p, p * 31])
                copy = keys.clone()
                out = torch.full((1, n, k), -7, dtype=torch.int32)
                _ep8_mla_slots[(n, 1)](
                    keys,
                    req,
                    pages,
                    out,
                    8,
                    pages.shape[1],
                    pages.stride(0),
                    P=p,
                    STEP=stride,
                    K=k,
                    TILE=k,
                    num_warps=4,
                )
                tok = keys[:, :k]
                ref = torch.full_like(tok, -1)
                valid = (
                    (req[:, None] >= 0)
                    & (req[:, None] < 8)
                    & (tok >= 0)
                    & (tok < p * 31)
                )
                row, col = valid.nonzero(as_tuple=True)
                v = tok[row, col]
                ref[row, col] = pages[req[row], v // p] * stride + v % p
                self.assertTrue(torch.equal(out[0], ref))
                self.assertTrue(torch.equal(keys, copy))
