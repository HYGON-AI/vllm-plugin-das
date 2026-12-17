"""Test the actual Triton program via its interpreter with no device access."""
import json
import os
import struct
import sys
from pathlib import Path
import unittest

import numpy as np
import torch
from gate_topk import select_ids

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'mls16'))
from flash_ref import CONFIG_SHA, INDEX_SHA, read_checked


def key(x):
    bits=x.view(np.int32)
    return np.where(np.isnan(x),np.int32(0x7fffffff),
                    np.where(bits<0,bits^0x7fffffff,bits))


def reference(scores):
    result = []
    for row in key(scores):
        threshold=np.sort(row)[-16]
        result.append(np.concatenate((np.flatnonzero(row>threshold),
                                      np.flatnonzero(row==threshold)))[:16])
    return np.array(result,dtype=np.int64).reshape(-1,16)


def tensor(model,index,name,shape,fmt):
    file=model/index[name]
    if file.parent!=model or file.resolve()!=file:
        raise ValueError('unexpected safetensors path')
    with file.open('rb') as f:
        size,=struct.unpack('<Q',f.read(8))
        if not 0 < size <= 32*1024**2:
            raise ValueError('bad header length')
        meta=json.loads(f.read(size))[name]
        dtype={'BF16':'<u2','F32':'<f4'}[fmt]
        a,b=meta['data_offsets']
        if (meta['dtype']!=fmt or tuple(meta['shape'])!=shape or
                a<0 or b-a != np.prod(shape)*np.dtype(dtype).itemsize):
            raise ValueError('wrong tensor')
        f.seek(8+size+a)
        data=np.frombuffer(f.read(b-a),dtype=dtype).reshape(shape)
    return torch.from_numpy(data.copy()).view(torch.bfloat16 if fmt=='BF16' else torch.float32)


def gate_examples(model, layers, rows):
    read_checked(model/'config.json',CONFIG_SHA)
    index=json.loads(read_checked(model/'model.safetensors.index.json',INDEX_SHA))['weight_map']
    for layer in layers:
        root=f'model.layers.{layer}.mlp.gate.'
        weight=tensor(model,index,root+'weight',(512,3072),'BF16')
        bias=tensor(model,index,root+'e_score_correction_bias',(512,),'F32')
        rng=torch.Generator().manual_seed(20261217+layer)
        x=torch.randn((rows,3072),generator=rng).bfloat16()
        yield torch.sigmoid(x.float() @ weight.float().T),bias


@unittest.skipUnless(os.environ.get('TRITON_INTERPRET')=='1','requires CPU interpretation')
class GateTest(unittest.TestCase):
    def check(self,input_scores):
        actual = select_ids(input_scores,4)
        expected = reference(input_scores.numpy())
        np.testing.assert_array_equal(actual.numpy(),expected)
        # Validate selected scores independently. PyTorch does not specify a tie
        # order, so never infer slot equality on HCU from this comparison.
        self.assertEqual(actual.dtype,torch.int64)
        keys=torch.from_numpy(key(input_scores.numpy()))
        torch.testing.assert_close(keys.gather(1,actual).sort(1).values,
                                   keys.topk(16,dim=1).values.sort(1).values,rtol=0,atol=0)
        return actual

    def test_degenerate(self):
        x=torch.zeros(7,512)
        x[1,:15]=1.
        x[1,15:31]=.5
        x[2,:]=-torch.arange(512,dtype=torch.float32)
        x[3].fill_(-1e7)
        x[3,::17]=1e-6
        x[4,::24]=torch.nan
        x[4,1::24]=torch.inf
        x[5,::2]=-0.
        x[6].fill_(-torch.inf)
        self.check(x)

    def test_distribution(self):
        r=torch.Generator().manual_seed(20261217)
        x=torch.randn((32,512),generator=r)
        self.check(x)
        self.check((x*2).round())
        self.check(x[:0])

    def test_contract(self):
        for x in (torch.zeros(4,511),torch.zeros(512,3).T,torch.zeros(1,512).half()):
            with self.assertRaises(ValueError):
                select_ids(x,4)

    @unittest.skipUnless(os.environ.get('MODEL'),'requires local W4A8 weights')
    def test_target_gates(self):
        for scores,bias in gate_examples(Path(os.environ['MODEL']).resolve(),range(1,42),4):
            picked=self.check(scores+bias)
            ref=torch.topk(scores+bias,16,sorted=False).indices
            # Compare selected experts and their unbiased score before normalization.
            # Only unique boundaries are comparable as sets. Slot order is checked
            # in the HCU microbenchmark, not against CPU torch.topk.
            ids=picked.sort(1).values
            tied=(scores+bias).topk(17).values
            distinct=tied[:,15]!=tied[:,16]
            self.assertTrue(distinct.any())
            torch.testing.assert_close(ids[distinct],ref.sort(1).values[distinct],rtol=0,atol=0)
            torch.testing.assert_close(scores.gather(1,ids)[distinct],
                                       scores.gather(1,ref.sort(1).values)[distinct],rtol=0,atol=0)


class Reject(unittest.TestCase):
    def test_gate_diagnostic(self):
        from gate_probe import compare
        scores=torch.arange(512,dtype=torch.float32).view(1,512)/512.
        ids=scores.topk(16,sorted=False).indices
        self.assertEqual(compare(scores,scores,ids,ids)['slots_different'],0)
        diff=compare(scores,scores,ids,ids.flip(1))
        self.assertEqual(diff['slots_different'],1)
        self.assertEqual(diff['weights_different'],1)
        self.assertEqual(diff['sets_different'],0)
        changed=ids.clone()
        changed[0,0]=0
        self.assertEqual(compare(scores,scores,ids,changed)['non_tied_sets_different'],1)
        duplicate=ids.clone()
        duplicate[0,0]=duplicate[0,1]
        with self.assertRaises(ValueError):
            compare(scores,scores,ids,duplicate)

    def test_c9_formula(self):
        from stability import spread
        self.assertAlmostEqual(spread([100.,103.]),3/101.5)
        self.assertEqual(spread([2.,2.]),0.)
        with self.assertRaises(ValueError):
            spread([2.])


if __name__=='__main__':
    unittest.main()
