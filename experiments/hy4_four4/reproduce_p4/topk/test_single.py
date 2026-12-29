# SPDX-License-Identifier: Apache-2.0
"""CPU model of both reduction variants against the exact two-sort rule."""
import unittest
import numpy as np


def select(raw, idx, length):
    # raw contains already-encoded FP32 bits. Exclude invalid IDs and -inf.
    rows, width=raw.shape
    ids=idx.astype(np.int64)
    valid=(ids>=0)&(ids<width)&(ids<length[:,None])
    values=np.take_along_axis(raw,np.clip(ids,0,width-1),axis=1)
    valid&=values!=0xff800000
    key=np.where(values&0x80000000,~values,values^0x80000000).astype(np.uint64)
    key=np.where(valid,key,0)
    packed=np.where(valid,(key<<32)|((~idx).astype(np.uint32).astype(np.uint64)),0)
    lane=np.arange(512,dtype=np.int64)[None,:]
    # Mirrors current Triton, including packed invalid key and -1 suffix.
    ordered=np.sort(packed,axis=1)[:,::-1]
    extracted=(~(ordered&0xffffffff).astype(np.uint32)).astype(np.int32)
    retained=np.where((lane<511)&((ordered>>32)!=0),extracted,2147483647)
    def finish(x):
        x=np.sort(x,axis=1)[:,:511]
        return np.where(x==2147483647,-1,x)
    expected=finish(retained)
    minimum=np.min(packed,axis=1,keepdims=True)
    drop=np.min(np.where(packed==minimum,lane,512),axis=1,keepdims=True)
    mode0=finish(np.where(valid&(lane!=drop),idx,2147483647))
    tag=np.where(valid,idx,0)*512+lane
    min_key=np.min(key,axis=1,keepdims=True)
    tag0=np.max(np.where(key==min_key,tag,-1),axis=1,keepdims=True)
    mode1=finish(np.where(valid&(tag!=tag0),idx,2147483647))
    np.testing.assert_array_equal(expected,mode0)
    np.testing.assert_array_equal(expected,mode1)
    return expected


class Tests(unittest.TestCase):
    def test_mixed(self):
        rng=np.random.default_rng(511)
        for n in [512,576,1025,26048,76672,81920]:
            for _ in range(4):
                x=rng.integers(0,2**32,size=(96,n),dtype=np.uint32)
                # Preserve MQA's encoded-packet contract, excluding raw NaNs.
                x[(x&0x7fffffff)>0x7f800000]=0x7f800000
                x[:24,:]=rng.choice([0,0x80000000,1,0x80000001,0x7f7fffff,0xff800000],size=(24,n))
                lens=rng.integers(-1,n+2,size=96,dtype=np.int32)
                lens[24:64]=n
                ids=rng.integers(0,n,size=(96,512),dtype=np.int32)
                ids[64:,::5]=-1
                ids[64:,1::5]=n
                select(x,ids,lens)

    def test_duplicates(self):
        x=np.zeros((8,512),np.uint32)
        x[0]=0xff800000
        x[1]=0x80000000
        x[1,511]=0
        x[2]=0x7f800000
        ids=np.broadcast_to(np.arange(512,dtype=np.int32),(8,512)).copy()
        ids[3].fill(7)
        ids[4,1::2]=ids[4,::2]
        ids[5]=ids[5,::-1]
        lens=np.array([512]*6+[0,510],dtype=np.int32)
        out=select(x,ids,lens)
        self.assertTrue((out[0]==-1).all())
        self.assertIn(511,out[1])
        self.assertNotIn(510,out[1])
        self.assertNotIn(511,out[2])
        self.assertTrue((out[3]==7).all())
        self.assertEqual((out[4]==510).sum(),1)
        self.assertNotIn(511,out[5])
        self.assertTrue((out[6]==-1).all())
        self.assertEqual(out[7,-1],-1)


if __name__=='__main__':
    unittest.main()
