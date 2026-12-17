"""Offline tests for the official weight mapping, reference and device evidence contract."""
import ast
import hashlib
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from flash_ref import (H, E, K, LOCAL, WORLD, Layer, SENTINELS, TRACE_ROWS,
                       bf16, decode_int4, errors, probes, workload)
from probe import CAPACITIES, VERSION, events, to_hipc_input
from verify import summarize


def from_hipc_input(words):
    raw=to_hipc_input(words).view(np.uint8)
    signed=np.stack([raw >> 4, raw & 15],axis=-1).astype(np.int16)
    return np.where(signed>=8,signed-16,signed).reshape(len(raw),-1)


class Contracts(unittest.TestCase):
    def test_all_nibble_pairs(self):
        u=np.arange(256,dtype=np.uint8).reshape(4,-1).view('<i4')
        np.testing.assert_array_equal(from_hipc_input(u),decode_int4(u))
        np.testing.assert_array_equal(from_hipc_input(u)[0,:4],[-8,-8,-7,-8])

    def test_ties(self):
        x=np.array([1,1+2**-8,1+3*2**-8,-1-3*2**-8],np.float32)
        np.testing.assert_equal(bf16(x),[1,1,1+2**-6,-1-2**-6])

    def test_selectors(self):
        from probe import alt_env, ALT
        for case,(size,selector,bf16) in ALT.items():
            env=alt_env(case,size)
            self.assertEqual(env["DG_W4A8_MLS_DECODE"],"4")
            self.assertEqual(env["DG_W4A8_MLS_DECODE_BF16"],"1" if size<=256 else "0")
            for r in range(WORLD):
                ns=events(size,case,r)
                self.assertEqual(ns[:4],[3,17,63,64])
                self.assertEqual(ns[11],0 if r==13 else 17+r)
                self.assertEqual(max(ns),size)
                for n in ns:
                    self.assertTrue(0<=n<=size)
            for other in CAPACITIES:
                if other!=size:
                    with self.assertRaises(ValueError): events(other,case,0)

    def test_schedule(self):
        for cap in CAPACITIES:
            for case in ("layout","smoke","boundary","trace","profile"):
                if case in ("trace","profile") and cap<max(TRACE_ROWS):
                    with self.assertRaises(ValueError):
                        events(cap,case,0)
                    continue
                schedules=[events(cap,case,r) for r in range(WORLD)]
                self.assertEqual(len({len(a) for a in schedules}),1)
                self.assertTrue(all(0<=n<=cap for phase in schedules for n in phase))
                if case=="profile":self.assertEqual(sum(schedules[0]),40960)
                if case=="trace":self.assertEqual(tuple(schedules[0]),TRACE_ROWS)
        for r in range(WORLD):
            seq=events(1280,"p19",r)
            self.assertEqual(sum(seq[-16:]),19456)
            self.assertEqual(max(seq),1280)
            with self.assertRaises(ValueError):
                events(3072,"p19",r)
        self.assertEqual(events(4608,"profile",0),[4608]*8+[4096])
        self.assertEqual(events(3072,"profile",0),[3072]*13+[1024])
        for rank in range(WORLD):
            self.assertEqual(events(4608,"profile65",rank),[4608]*14+[1024])
        for cap in CAPACITIES:
            if cap != 4608:
                with self.assertRaises(ValueError):
                    events(cap,"profile65",0)

    def test_routes(self):
        np.testing.assert_equal(SENTINELS//LOCAL,np.arange(WORLD))
        for rank in range(WORLD):
            for n in (0,1,3,*TRACE_ROWS,4608):
                ids,weights,idx,x=workload(n,rank,3)
                self.assertEqual(ids.shape,(n,16))
                self.assertTrue((ids>=0).all() and (ids<E).all())
                self.assertTrue((np.diff(np.sort(ids,axis=1),axis=1)>0).all())
                np.testing.assert_allclose(weights.sum(1),1,atol=3e-7)
                self.assertEqual(len(x),len(idx))
                if n:
                    np.testing.assert_equal(ids[idx],np.tile(SENTINELS,(len(idx),1)))

    def test_fail_closed(self):
        y=np.ones((3,H),np.float32)
        for bad in (np.zeros_like(y),np.full_like(y,np.nan),np.vstack([y[:2],y[2:]*1.1])):
            with self.assertRaises(ValueError):
                errors(bad,y)
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaises(ValueError):
                summarize(path)
            for i in range(WORLD):
                base=dict(rank=i)
                records=[dict(base,stage="start",case="smoke",capacity=64,
                              versions={"deepgemm":VERSION},transport="ipc")]
                for c in CAPACITIES:
                    records.append(dict(base,stage="layout",capacity=c,local_bytes=1,combine_bytes=2,
                                        uncached_bytes=3,mailbox_bytes=4,max_pool_tokens=5))
                records.extend([dict(base,stage="weights"),dict(base,stage="allocated")])
                for epoch,n in enumerate(events(64,"smoke",i)):
                    for fmt in ("5d","3d"):
                        meta=dict(base,epoch=epoch,rows=n,fmt=fmt)
                        for stage in ("prepare_begin","prepare_done","launch_done"):
                            records.append(dict(meta,stage=stage))
                        records.append(dict(meta,stage="verified",probes=3,worst_relative_l2=.001,max_abs=.0001))
                records.append(dict(base,stage="done",diagnostic="correctness_only"))
                f=Path(path,f"rank_{i:02d}.jsonl")
                f.write_text("".join(json.dumps(a)+"\n" for a in records))
            self.assertEqual(summarize(path)["checks"],128)
            f.write_text("".join(json.dumps(a)+"\n" for a in records[:-3]))
            with self.assertRaisesRegex(ValueError,"rank 15"):
                summarize(path)

    @unittest.skipUnless(os.getenv("MODEL"),"local checkpoint required")
    def test_checkpoint(self):
        l=Layer(os.environ["MODEL"])
        # Independent path through signed HIPC input and integer dot products.
        rank=13
        x,ids,w=probes(rank,1)
        samples=l.reference(x,ids,w)
        def mul(v,expert,name):
            words,s=l.raw(expert,name)
            a=from_hipc_input(words).astype(np.int32)
            f=max(1e-4,float(np.max(np.abs(v))))/127
            i=np.rint(v/f).clip(-127,127).astype(np.int32)
            return (a @ i).astype(np.float32)*np.float32(f)*s
        ref=np.zeros(H,np.float32)
        for j,expert in enumerate(ids[0]):
            gate=bf16(mul(x[0],expert,"gate")).clip(max=10.)
            up=bf16(mul(x[0],expert,"up")).clip(-10.,10.)
            act=gate/(1+np.exp(-gate))*up
            ref += mul(act,expert,"down")*w[0,j]
        np.testing.assert_allclose(samples[0],bf16(ref),rtol=1e-5,atol=1e-7)
        with self.assertRaises(ValueError):
            errors(samples[::-1],samples)
        with self.assertRaises(ValueError):
            errors(l.reference(x,ids,w[:,::-1]),samples)

    @unittest.skipUnless(os.getenv("MLS_WHEEL"),"wheel required")
    def test_wheel_contract(self):
        path=Path(os.environ['MLS_WHEEL'])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "d3c850e4e6b12755935a3a6fe57646d0ca850ce05cd74f91017760d210641d20")
        with zipfile.ZipFile(path) as wh:
            tree=ast.parse(wh.read("deepgemm/mega/mega_moe.py"))
            cls=ast.parse(wh.read("deepgemm/mega/_w4a8_mls.py"))
        defs={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        # CPU test only. The build/hardware flag is supplied, never executed.
        env={'w4a8_mls_build_enabled': lambda tile256: tile256}
        name='w4a8_mls_enabled_for_config'
        exec(compile(ast.Module(body=[defs[name]],type_ignores=[]),'shape','exec'),env)
        for cap in CAPACITIES:
            self.assertTrue(env[name](512,cap,16,1536,1536,16))
        for dims in [(512,0,16,1536,1536,16),(512,4608,16,1535,1536,16),
                     (511,3072,16,1536,1536,16),(512,131073,16,1536,1536,16)]:
            self.assertFalse(env[name](*dims))
        for func,argc,kwargs in [
                ("get_symm_buffer_for_mega_moe",6,["quant_mode","peer_memory_mode"]),
                ("mega_moe_preprocess",5,["mode"]),("fp8_mega_moe",4,["mode","activation_clamp"])]:
            node=defs[func]
            names=[n.arg for n in node.args.args]
            required=len(names)-len(node.args.defaults)
            self.assertGreaterEqual(argc,required)
            self.assertTrue(set(kwargs)<=set(names[argc:]))
        attrs={n.attr for n in ast.walk(cls) if isinstance(n,ast.Attribute)}
        self.assertTrue({"pending","pending_stream","peer_memory_mode","w4a8_mls_layout_sizes"}<=attrs)


if __name__=="__main__":
    unittest.main()
