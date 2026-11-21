"""CPU checks of coordinate conventions and conservative support rejection."""
from pathlib import Path
import sys, unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from part1.geometry import fit_sim3
from part3.protocol import geometry_consistency, build_protocol

class GeometryTests(unittest.TestCase):
    def test_sim3_known_transform(self):
        x=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=float)
        R=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        y=2.5*(x@R.T)+[2,-4,1]
        s,r,t=fit_sim3(x,y)
        np.testing.assert_allclose(s*(x@r.T)+t,y,atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(r),1.)

    def test_degenerate_alignment_rejected(self):
        x=np.array([[0,0,0],[1,0,0],[2,0,0]],dtype=float)
        with self.assertRaises(ValueError):fit_sim3(x,x)

    def test_consistency_rejects_missing_depth(self):
        rgb=np.ones((5,5,3),np.float32)*.4;depth=np.ones((5,5))
        K=np.array([[3,0,2],[0,3,2],[0,0,1.]])
        args=[rgb,depth,K,np.eye(4),rgb,depth,K,np.eye(4),np.ones((5,5))]
        weights,_=geometry_consistency(*args)
        self.assertGreater(weights[2,2],.99)
        args[5]=np.zeros_like(depth)
        weights,_=geometry_consistency(*args)
        self.assertEqual(float(weights.sum()),0.)

    def test_train_test_overlap_rejected_before_io(self):
        manifest={'train':['same.png'],'test':['same.png']}
        with self.assertRaisesRegex(ValueError,'overlap'):
            build_protocol('scene',manifest,Path('absent'),Path('absent'),30)

if __name__=='__main__':unittest.main()
