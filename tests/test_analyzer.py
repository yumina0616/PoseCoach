"""B: analyzer P0 checks with synthetic joints. No camera or NPU."""
import math, unittest
from analyzer import Analyzer, angles
from inference import mock_pose

def pose(t, shoulder=0.0, torso=0.0):
    p = mock_pose(t, -1)
    k = p.keypoints
    k[6, 1] += 120 * math.tan(math.radians(shoulder))          # image-right shoulder down
    k[[5, 6], 0] += (290 - k[[5, 6], 1].mean()) * math.tan(math.radians(torso))
    return p

def calibrated():
    a = Analyzer()
    for i in range(31):
        a.calibrate(pose(i / 10))
    return a

def feed(a, start, end, **kw):
    """start..end (tenths of a second, inclusive) -> list of results"""
    return [a.update(pose(i / 10, **kw), i / 10) for i in range(start, end + 1)]

class Calibration(unittest.TestCase):
    def done_at(self, bad=None, skip=()):
        a = Analyzer()
        for i in range(80):
            if i in skip: continue
            p = pose(i / 10)
            if i == bad: p.keypoints[5, 2] = 0
            if a.calibrate(p): return i / 10
    def test_three_seconds(self): self.assertEqual(self.done_at(), 3.0)
    def test_occlusion_restarts(self): self.assertEqual(self.done_at(bad=15), 4.6)
    def test_gap_restarts(self): self.assertEqual(self.done_at(skip=range(15, 19)), 4.9)

class Angles(unittest.TestCase):
    def test_values_and_sign(self):
        base = angles(pose(0))
        for s, t in [(12, 0), (-12, 0), (0, 12), (0, -12)]:
            d = angles(pose(0, s, t)) - base
            self.assertAlmostEqual(d[0], s, delta=0.1)
            self.assertAlmostEqual(d[1], t, delta=0.1)

class Events(unittest.TestCase):
    def test_below_threshold(self):
        a = calibrated(); feed(a, 0, 50, shoulder=9.5); self.assertEqual(a.events, [])
    def test_needs_one_second(self):
        a = calibrated(); feed(a, 0, 9, shoulder=12); self.assertEqual(a.events, [])
        r = feed(a, 10, 10, shoulder=12)[0]; self.assertEqual(len(r.events_started), 1)
    def test_hysteresis_and_recovery(self):
        a = calibrated(); feed(a, 0, 15, shoulder=12)
        self.assertEqual(feed(a, 16, 20, shoulder=9)[-1].state, "CORRECTION")
        self.assertEqual(len(feed(a, 21, 21, shoulder=7)[0].events_ended), 1)
        self.assertFalse(any(r.events_recovered for r in feed(a, 22, 40)))
        self.assertEqual(len(feed(a, 41, 41)[0].events_recovered), 1)
    def test_both_corrected_one_after_other(self):
        a = calibrated(); feed(a, 0, 15, shoulder=12, torso=12)
        feed(a, 16, 20, torso=12); feed(a, 21, 50)
        self.assertEqual([e.recovered for e in a.events], [True, True])

    def test_recurrence_cancels_old_recovery(self):
        a = calibrated(); feed(a, 0, 15, shoulder=12); feed(a, 16, 20)
        feed(a, 21, 35, shoulder=12); feed(a, 36, 60)
        self.assertEqual([e.recovered for e in a.events], [False, True])

class Invalid(unittest.TestCase):
    def check(self, change, t=1.6):
        a = calibrated(); feed(a, 0, 15, shoulder=12)
        p = pose(t, 12); change(p); r = a.update(p, t)
        self.assertFalse(r.valid_observation); self.assertIsNone(r.shoulder_delta_deg)
        self.assertEqual(r.events_ended[0].end_reason, "observation_lost")
    def test_low_confidence(self): self.check(lambda p: p.keypoints.__setitem__((11, 2), 0.49))
    def test_two_people(self): self.check(lambda p: setattr(p, "person_count", 2))
    def test_no_person(self): self.check(lambda p: setattr(p, "detected", False))
    def test_time_gap(self):
        a = calibrated(); feed(a, 0, 15, shoulder=12)
        r = a.update(pose(2.0, 12), 2.0)
        self.assertEqual(r.events_ended[0].end_reason, "observation_lost")
        self.assertEqual(r.events_started, [])

if __name__ == "__main__":
    unittest.main()
