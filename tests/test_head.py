import unittest
import numpy as np
from analyzer import Analyzer
from contracts import PoseResult

def pose(t, nose=(320,100)):
    k = np.zeros((17,3))
    for i, xy in {0:nose, 1:(305,90), 2:(335,90), 5:(260,200), 6:(380,200), 11:(280,400), 12:(360,400)}.items():
        k[i] = [xy[0], xy[1], .9]
    return PoseResult(0, t, None, 1, True, None, k)

def run(nose, seconds):
    a = Analyzer()
    for i in range(31): a.calibrate(pose(i/10))
    return [a.update(pose(i/10, nose), i/10).session_summary["head"]["direction"] for i in range(int(seconds*10)+1)]

class Head(unittest.TestCase):
    def test_front(self): self.assertEqual(set(run((320,100), 2)), {"front"})
    def test_needs_one_second(self): self.assertEqual(set(run((335,100), .9)), {"front"})
    def test_left_right_down(self):
        self.assertEqual(run((335,100), 1.5)[-1], "image_right")
        self.assertEqual(run((305,100), 1.5)[-1], "image_left")
        self.assertEqual(run((320,130), 1.5)[-1], "down")
