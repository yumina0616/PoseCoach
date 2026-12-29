import unittest
import numpy as np

from contracts import InferenceResult
from postprocess import decode, decode_candidates


class KeypointBoundsTest(unittest.TestCase):

    def test_outside_joint_is_invalid(self):
        raw=np.zeros((1,300,57),np.float32)

        raw[0,0,:6]=[100,150,400,450,.9,0]
        raw[0,0,6:]=np.tile([200,250,.95],17)

        # Left shoulder outside the image
        raw[0,0,6+5*3:6+6*3]=[-10,250,.95]

        result=InferenceResult(
            1,0,
            np.zeros((720,1280,3),np.uint8),
            [raw],
            "yolo26s-pose.dxnn",
            (720,1280),
            (640,640),
            (.5,.5),
            (0,140),
            10
        )

        candidates=decode_candidates(result)
        pose=decode(result)

        self.assertTrue(pose.detected)

        # Official reference coordinate is clipped
        self.assertEqual(
            candidates[0]["keypoints"][5,0],0
        )

        # Evaluation coordinate remains outside
        self.assertEqual(pose.keypoints[5,0],-20)

        # Out-of-frame joint is invalid
        self.assertEqual(pose.keypoints[5,2],0)

        # Other valid joints are unaffected
        self.assertAlmostEqual(
            float(pose.keypoints[6,2]),.95,places=5
        )


if __name__=="__main__":
    unittest.main()
