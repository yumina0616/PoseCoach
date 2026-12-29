import unittest,tempfile
from pathlib import Path
import numpy as np
from session import Session
from inference import mock_pose
from analyzer import angles, Analyzer
from main import smoke
from postprocess import decode
from contracts import InferenceResult

class CoreTest(unittest.TestCase):
    def test_timer(self):
        s=Session(5); s.space(10); self.assertEqual(s.elapsed(13),0)
        s.calibrated(13); s.tick(18); self.assertEqual(len(s.time_feedback_events),1)
        s.tick(19); self.assertEqual(len(s.time_feedback_events),1)
        s.tick(33); self.assertEqual(len(s.time_feedback_events),2)
        s.space(34); self.assertEqual(s.state,"RESULT")
        self.assertEqual(s.elapsed(99),21)
    def test_calibration_and_invalid(self):
        a=Analyzer()
        for i in range(61): a.calibrate(mock_pose(i/20,-1))
        self.assertIsNotNone(a.baseline)
        p=mock_pose(4,0); p.keypoints[5,2]=0
        result=a.update(p,0); self.assertFalse(result.valid_observation)
    def test_decode_synthetic(self):
        raw=np.zeros((1,300,57),np.float32)
        raw[0,0,:6]=[100,150,400,450,.8,0]
        raw[0,0,6:]=np.tile([200,250,.9],17)
        r=InferenceResult(1,0,np.zeros((720,1280,3),np.uint8),[raw],"yolo26s-pose.dxnn",(720,1280),(640,640),(.5,.5),(0,140),10)
        pose=decode(r); self.assertTrue(pose.detected)
        np.testing.assert_allclose(pose.keypoints[0,:2],[400,220])
    def test_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            r=smoke(Path(d)/"smoke.json",8)
            self.assertEqual(r["source"],"mock")
            self.assertGreater(r["overtime_sec"],0)
            self.assertEqual(r["shoulder"]["event_count"],1)
            self.assertEqual(r["torso"]["event_count"],1)
            self.assertGreaterEqual(sum(e["recovered"] for e in r["events"]),2)
if __name__=="__main__": unittest.main()
