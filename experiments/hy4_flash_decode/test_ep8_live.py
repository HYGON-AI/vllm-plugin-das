# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import ep8_live as live

try:
    import torch
except ImportError:
    torch = None


class TestScope(unittest.TestCase):
    def test_requirements(self):
        p = NS(
            data_parallel_size=8,
            data_parallel_size_local=8,
            decode_context_parallel_size=1,
            nnodes=1,
            enable_dbo=False,
        )
        spec = NS(
            method="dfly", num_speculative_tokens=5, rejection_sample_method="synthetic"
        )
        cfg = NS(
            additional_config={
                "hy4_decode_ep8_trial": True,
                "hy4_flash_ll_capacity": 128,
            },
            parallel_config=p,
            speculative_config=spec,
            model_config=NS(
                hf_text_config=NS(flash_deepep_native1536=True), enforce_eager=False
            ),
            use_v2_model_runner=True,
            kv_transfer_config=None,
            lora_config=None,
            cache_config=NS(enable_prefix_caching=True),
        )
        with patch.dict(os.environ, HY4_EP8_LIVE="1", DG_HY41_EP8="1"):
            live.check_scope(cfg)
            for obj, k, v in (
                (p, "data_parallel_size_local", 4),
                (p, "enable_dbo", True),
                (spec, "num_speculative_tokens", 7),
                (cfg, "kv_transfer_config", "producer"),
                (spec, "rejection_sample_method", "standard"),
            ):
                with patch.object(obj, k, v), self.assertRaises(ValueError):
                    live.check_scope(cfg)
            with (
                patch.dict(os.environ, HY4_EP8_LIVE="0"),
                self.assertRaises(ValueError),
            ):
                live.check_scope(cfg)


@unittest.skipIf(torch is None, "Requires PyTorch CPU")
class TestRouting(unittest.TestCase):
    def setUp(self):
        self.mask = torch.ones((128, 1), dtype=torch.bool)

    def test_ragged(self):
        address = self.mask.data_ptr()
        for count in (1, 12, 17, 6, 0, 128, 88, 0):
            live.refresh(
                self.mask,
                NS(
                    num_tokens=count,
                    num_reqs=int(count > 0),
                    num_tokens_after_padding=128,
                ),
            )
            self.assertEqual(address, self.mask.data_ptr())
            self.assertEqual(self.mask.sum().item(), count)
            self.assertFalse(self.mask[count:].any())
            self.assertTrue(self.mask[:count].all())
        for items in ((0, 1, 12), (129, 5, 129), (7, 1, 6)):
            with self.assertRaises(ValueError):
                live.refresh(
                    self.mask,
                    NS(
                        num_tokens=items[0],
                        num_reqs=items[1],
                        num_tokens_after_padding=items[2],
                    ),
                )

    def test_permutation(self):
        logical = torch.arange(512).reshape(32, 16)
        generator = torch.Generator().manual_seed(723)
        for _ in range(41):
            slots = torch.randperm(512, generator=generator)
            table = slots.argsort()
            weights = torch.rand(512, 16, generator=generator)
            scales = torch.rand(512, generator=generator)
            ref = weights[logical] * scales[logical][..., None]
            ids = live.physical(logical, table)
            cand = weights[slots][ids] * scales[slots][ids][..., None]
            self.assertTrue(torch.equal(ref, cand))
        logical[0] = -1
        self.assertTrue((live.physical(logical.int(), table)[0] == -1).all())

    def test_samples(self):
        import numpy as np

        total = torch.zeros((41, 513), dtype=torch.long)
        probe = live.Samples(total, 4)
        cursors = [probe.layer(i + 1) for i in range(41)]
        for tick in range(8):
            ids = torch.arange(tick, tick + 16).expand(12, -1)
            self.mask.fill_(False)
            self.mask[:tick].fill_(True)
            for c in cursors:
                live.logical_counts(c, ids, self.mask[:12])
            if tick == 1:
                probe.start()
        batch, iters = probe.finish()
        self.assertEqual(iters, 6)
        self.assertEqual(tuple(batch.shape), (41, 4, 513))
        for j, tick in enumerate(range(4, 8)):
            self.assertTrue((batch[:, j, 0] == 16 * (12 - tick)).all())
            self.assertTrue((batch[:, j, tick + 1 : tick + 17] == tick).all())
        self.assertTrue((total[:, 1:].sum(1) == sum(range(8)) * 16).all())
        with TemporaryDirectory() as parent:
            probe.store(parent, 3)
            with np.load(
                Path(parent) / "steps" / "rank_03.npz", allow_pickle=False
            ) as data:
                self.assertEqual(data["counts"].dtype, np.uint16)
                self.assertTrue(np.array_equal(data["counts"], batch.numpy()))
                self.assertEqual(data["iterations"], 6)
        live.logical_counts(cursors[0], ids, self.mask[:12])
        with self.assertRaises(ValueError):
            probe.finish()

    def test_one_layer(self):
        m = live.Samples(torch.zeros((41, 513), dtype=torch.long), 4)
        with self.assertRaises(ValueError):
            m.finish()
        m.start()
        with self.assertRaises(ValueError):
            m.finish()
        with self.assertRaises(ValueError):
            m.layer(0)
        with self.assertRaises(ValueError):
            live.masked(torch.arange(16), self.mask)
        ids = torch.arange(48).view(3, 16)
        ids[0, 1] = -1
        before = ids.clone()
        live.logical_counts(m.layer(2), ids, self.mask[:3])
        self.assertTrue(torch.equal(before, ids))
        self.assertEqual(m.totals[1, 0].item(), 1)
        self.assertEqual(m.totals[1, 1:].sum().item(), 47)
