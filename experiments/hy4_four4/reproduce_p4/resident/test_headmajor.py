"""Check tuned layout coverage and ensure the control rows are unchanged."""
import csv
import hashlib
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent

class TestHeadMajor(unittest.TestCase):
    def test_table(self):
        tuned = (HERE.parent/'data/head.csv').read_bytes()
        self.assertEqual(hashlib.sha256(tuned).hexdigest(),
                         '033ce475ac27d6a11d4bb5915577477b1ed2a66b64ae845c6b934bc0eb7e55b4')
        original = (HERE.parent/'data/value.csv').read_bytes()
        self.assertTrue(tuned.startswith(original))
        rows = list(csv.reader(tuned[len(original):].decode().splitlines()))
        pairs = {(n,h) for n in [10166,10172,10178,10208,10218,10220,10222] for h in (32,64)}
        for row in rows:
            n,h = map(int,row[3:5])
            pairs.remove((n,h))
            self.assertEqual(row[:-1], list(map(str,[
                'T','N',256,n,h,512,1,0,512,512,h*256,229376,n*512,256,'bf16_r','bf16_r','f32_r'])))
            self.assertGreater(int(row[-1]),0)
        self.assertFalse(pairs)

    def test_script(self):
        p=HERE/'bench_headmajor.py'
        compile(p.read_text(),str(p),'exec')

if __name__=='__main__':
    unittest.main()
