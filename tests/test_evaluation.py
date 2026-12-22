import unittest
import pandas as pd
from video_analysis.evaluation import evaluate
from video_analysis.inference import sample_indices
class VideoTests(unittest.TestCase):
    def test_holdout(self):
        d=pd.DataFrame({"clip_id":["a","b","c","d"],"group_id":["a","b","c","d"],"split":["validation","validation","test","test"],"label":[0,1,0,1],"score":[.1,.9,.2,.8]})
        r=evaluate(d);self.assertEqual(r["test"]["f1"],1)
    def test_leakage(self):
        d=pd.DataFrame({"clip_id":["a","b"],"group_id":["same","same"],"split":["validation","test"],"label":[0,1],"score":[.2,.8]})
        with self.assertRaisesRegex(ValueError,"leakage"):evaluate(d)
    def test_short_clip(self):
        idx=sample_indices(2);self.assertEqual(len(idx),20);self.assertEqual((idx[0],idx[-1]),(0,1))
