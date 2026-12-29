import unittest
import numpy as np

from presenter_tracker import PresenterTracker


class AppearanceTrackingTest(unittest.TestCase):

    def test_different_person_same_position(self):
        tracker=PresenterTracker()

        candidate={
            "bbox":np.array(
                [100,100,300,500],dtype=np.float32
            ),
            "visible_count":17,
            "visible_mean":.95
        }

        blue=np.zeros((720,1280,3),np.uint8)
        blue[100:500,100:300]=(255,0,0)

        red=np.zeros_like(blue)
        red[100:500,100:300]=(0,0,255)

        self.assertEqual(
            tracker.select([candidate],1280,0,blue),0
        )

        # A different shirt enters at the same position
        self.assertIsNone(
            tracker.select([candidate],1280,.1,red)
        )

        self.assertEqual(tracker.state,"OCCLUDED")

        # Original presenter returns
        self.assertEqual(
            tracker.select([candidate],1280,.2,blue),0
        )


if __name__=="__main__":
    unittest.main()
