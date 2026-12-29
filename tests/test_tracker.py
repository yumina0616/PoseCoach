import unittest
import numpy as np

from presenter_tracker import PresenterTracker


def person(box,visible):
    return {
        "bbox":np.array(box,dtype=np.float32),
        "visible_count":visible,
        "visible_mean":.95
    }


class TrackingTest(unittest.TestCase):

    def test_keep_presenter(self):
        tracker=PresenterTracker()

        a=person([100,100,300,600],17)
        b=person([600,100,800,600],10)

        self.assertEqual(
            tracker.select([a,b],1280,0),0
        )

        a=person([110,100,310,600],8)
        b=person([600,100,800,600],17)

        # B now has more visible joints.
        # Tracking must keep presenter A.
        self.assertEqual(
            tracker.select([b,a],1280,.1),1
        )

    def test_lost_and_reset(self):
        tracker=PresenterTracker()

        a=person([100,100,300,600],17)
        b=person([600,100,800,600],15)

        tracker.select([a],1280,0)

        self.assertIsNone(
            tracker.select([b],1280,.2)
        )

        self.assertEqual(tracker.state,"OCCLUDED")

        self.assertIsNone(
            tracker.select([b],1280,1.1)
        )

        self.assertEqual(tracker.state,"LOST")

        tracker.reset()

        self.assertEqual(
            tracker.select([b],1280,2),0
        )


if __name__=="__main__":
    unittest.main()
