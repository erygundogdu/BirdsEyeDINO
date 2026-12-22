import unittest
import numpy as np
from core.feature_bank import KNNIndex, FeatureBank
from core.multiscale import views, decisions, fuse


class TestMultiscale(unittest.TestCase):
    def test_edge_views(self):
        image = np.zeros((8,10,3), np.uint8)
        image[0:2,0:2,2] = 255
        tight, near, wide = views(image,(0,0,2,2))
        self.assertEqual(tight.shape,(224,224,3))
        self.assertEqual(tight[0,0].tolist(),[255,0,0])
        self.assertLess(wide.mean(),tight.mean())

    def test_weighted_scales(self):
        scores = np.eye(3)[None,:,:]
        mix, cosine = fuse([[0.,0.,1.]],scores)
        np.testing.assert_allclose(cosine,[[.5,.3,.2]])
        self.assertEqual(mix.argmax(),2)

    def test_correction_changes_other_drafts_only(self):
        x = np.array([[1.,0.]],np.float32)
        base = FeatureBank.build(np.array([[0.,1.]],np.float32),np.array([1]),range(3))
        index = KNNIndex(base,'cpu')
        box = (1,1,8,7)
        def label(key):
            return decisions(index,key,[box],x,np.zeros((1,3,3)))[0][box][0]
        self.assertEqual(label('next'),1)
        index.replace('current',x,[2])
        self.assertEqual(label('next'),2)
        self.assertEqual(label('current'),1)
        index.replace('current',x,[0])
        self.assertEqual(label('next'),0)
        index.replace('current',[],[])
        self.assertEqual(label('next'),1)

    def test_source_civil_candidates(self):
        features = np.eye(3,dtype=np.float32)
        bank = FeatureBank.build(features,np.arange(3),range(3))
        index = KNNIndex(bank,'cpu')
        query = np.array([[.99,.1,.05]],dtype=np.float32)
        box = (0.,0.,12.,14.)
        cosine = np.array([[[.34,.22,.27]]*3])
        full,_ = decisions(index,'sample',[box],query,cosine)
        split,details = decisions(index,'sample',[box],query,cosine,civil_split=True)
        self.assertEqual(full[box][0],0)
        self.assertIn(split[box][0],(1,2))
        self.assertEqual(details[box][1][0],0.)
