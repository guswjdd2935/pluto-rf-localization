import unittest

import numpy as np

from inference import KalmanLocations, TinyCNN


def observation(zones):
    probabilities = np.full(9, .01)
    probabilities[np.asarray(zones, dtype=int) - 1] = .99
    return len(zones), probabilities, len(zones), "off"


class ExitPathTests(unittest.TestCase):
    def setUp(self):
        # Exercise the route decoder independently of the network and recorded IQ.
        self.model = TinyCNN.__new__(TinyCNN)
        self.model.coordinates = tuple((i % 3 * 2.5 / 3, i // 3 * 2.5 / 3) for i in range(9))

    def test_exit_revises_multiple_observed_positions(self):
        observations = list(map(observation, ([3], [6], [9], [9])))
        before = self.model.decode_route(observations)
        after = self.model.decode_route(observations + [observation([])])
        self.assertEqual([f["zones"] for f in before[-2:]], [[9], [9]])
        self.assertEqual(after[-2]["zones"], [3])
        self.assertNotEqual(after[-3]["zones"], [9])
        self.assertTrue(all(len(f["steps"]) == 1 for f in after))

    def test_multiple_exits_use_distinct_gate_states(self):
        frames = self.model.decode_route(list(map(observation, ([3, 6, 9], [4, 7, 8], []))))
        old = frames[-2]["zones"]
        steps = frames[-1]["steps"]
        self.assertEqual([s["inferred"] for s in steps], [True, True, False])
        for step in steps:
            self.assertEqual([z for i, z in enumerate(old) if i not in step["links"]], [3])
            self.assertEqual(len(set(step["zones"])), len(old) - 1)
            old = step["zones"]

    def test_gate_off_allows_entries_and_exits_away_from_z3(self):
        obs = list(map(observation, ([], [7, 9], [9], [])))
        frames = self.model.decode_route(obs, gate=False)
        self.assertEqual([f["zones"] for f in frames], [[], [7, 9], [9], []])
        self.assertTrue(all(f["gate_xy"] is None and len(f["steps"]) == 1 for f in frames))
        self.assertEqual(frames[2]["links"], (1,))

    def test_kalman_association_follows_positions_through_reordering_and_empty_room(self):
        k = KalmanLocations()
        k.update(np.array([[0., 0.], [2., 2.]]))
        observed = np.array([[2., 1.5], [.5, 0.]])
        filtered = k.update(observed)
        self.assertTrue(1.5 < filtered[0, 1] < 2.)
        self.assertTrue(0. < filtered[1, 0] < .5)
        self.assertAlmostEqual(filtered[0, 0], 2.)
        self.assertAlmostEqual(filtered[1, 1], 0.)
        k.update(np.empty((0, 2)))
        np.testing.assert_array_equal(k.update(observed), observed)
