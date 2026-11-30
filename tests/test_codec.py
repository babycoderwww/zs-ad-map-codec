"""Properties that matter: threshold equality, packing, fallback, validation."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from zsad_codec.codec import encode_map,decode_map


class CodecProperties(unittest.TestCase):
    def roundtrip(self,scores,thresholds=(.37,),bits=4):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"map.npz"
            info=encode_map(scores,path,thresholds,bits)
            restored,registered=decode_map(path)
        for t in registered:
            np.testing.assert_array_equal(scores>=t,restored>=t)
        return restored,info

    def test_random_multithreshold_and_odd_shape(self):
        rng=np.random.default_rng(2026)
        for shape in [(7,9),(96,96),(257,257)]:
            scores=rng.random(shape,dtype=np.float32)
            for bits in [4,8]:
                restored,_=self.roundtrip(scores,[0,.37,.5,.73,1],bits)
                self.assertLessEqual(float(np.max(np.abs(scores-restored))),.5/((1<<bits)-1)+1e-7)

    def test_threshold_nextafter_and_endpoints(self):
        t=np.float32(.37)
        scores=np.array([[0,1,t,np.nextafter(t,np.float32(0)),np.nextafter(t,np.float32(1))]],np.float32)
        self.roundtrip(scores,[0,t,1])

    def test_dense_crossing_falls_back_losslessly(self):
        scores=np.full((17,19),.369,dtype=np.float32)
        restored,info=self.roundtrip(scores)
        self.assertEqual(info["mode"],"raw")
        np.testing.assert_array_equal(scores,restored)

    def test_constant_and_empty_repairs(self):
        for v in [0,.2,1]:
            self.roundtrip(np.full((8,8),v,np.float32))

    def test_reject_bad_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            for scores in [np.array([[np.nan]],np.float32),np.array([[1.1]],np.float32),
                           np.ones((2,2),np.float64),np.empty((0,0),np.float32),np.ones(3,np.float32)]:
                with self.assertRaises(ValueError): encode_map(scores,Path(folder)/"bad.npz")
            with self.assertRaises(ValueError): encode_map(np.ones((2,2),np.float32),Path(folder)/"bad.npz",[float('nan')])


if __name__=="__main__": unittest.main()
