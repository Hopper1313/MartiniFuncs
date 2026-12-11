"""Contact episodes from pair candidates (enter/leave rule) and first-shell environment cases."""
import unittest

import numpy as np

from MartiniFuncs.pairs.candidates import metric_columns
from MartiniFuncs.pairs.lifetimes import (contact_episodes, environment_cases, first_shell,
                                          get_pair_lifetime, shell_overlap)
from MartiniFuncs.pairs.model import get_pair_model

MODEL = get_pair_model("cpd_n4t")
WIDTH = len(metric_columns(MODEL))


def candidates(series, radius=3.75):
    """Candidate arrays from {(first, second): [screen distance per frame, None = not collected]}."""
    frames = len(next(iter(series.values())))
    rows = [[] for _ in range(frames)]
    for (a, b), values in series.items():
        for f, d in enumerate(values):
            if d is not None and d <= radius:
                metrics = np.zeros(WIDTH)
                metrics[0], metrics[-1] = d, 1.0
                rows[f].append((a, b, metrics))
    flat = [r for frame in rows for r in frame]
    return {"offsets": np.r_[0, np.cumsum([len(r) for r in rows])].astype(np.int64),
            "molecules": np.array([[a, b] for a, b, _ in flat], dtype=np.int32).reshape(-1, 2),
            "shifts": np.zeros((len(flat), 3), dtype=np.int32),
            "metrics": np.array([m for _, _, m in flat]).reshape(-1, WIDTH),
            "reactive_radius": radius, "model": MODEL.name, "metric_names": list(MODEL.metric_names)}


def spans(episodes):
    return [(e.pair, e.first_frame, e.last_frame, e.detected_frames, e.left_censored, e.right_censored)
            for e in episodes]


class ContactEpisodeTests(unittest.TestCase):
    def setUp(self):
        self.times = np.arange(12) * 0.5

    def test_single_threshold_matches_get_pair_lifetime(self):
        series = {(0, 1): [3.0, 3.1, None, 3.2, 3.6, 3.1, None, None, 3.0, 3.0, 3.0, 3.0],
                  (2, 1): [None, 3.7, 3.3, 3.4, None, None, None, 3.2, 3.2, None, None, None]}
        data = candidates(series)
        ids = {0: (10, 11), 1: (20, 21), 2: (30, 31)}          # molecule index -> atom IDs
        pair_lists = [[[ids[a], ids[b]] for (a, b), values in series.items()
                       if values[f] is not None and values[f] <= 3.5] for f in range(12)]
        for gap in (0, 1, 2):
            reference = get_pair_lifetime(pair_lists, self.times, max_gap_frames=gap)
            mine = contact_episodes(data, self.times, enter=3.5, max_gap_frames=gap)
            self.assertGreaterEqual(len(reference), 2)
            as_reference = sorted((tuple(sorted((ids[e.first], ids[e.second]))), e.first_frame, e.last_frame,
                                   e.detected_frames, e.left_censored, e.right_censored) for e in mine)
            self.assertEqual(as_reference, sorted((r.pair, r.first_frame, r.last_frame, r.detected_frames,
                                                   r.left_censored, r.right_censored) for r in reference))

    def test_hysteresis_keeps_a_rattling_pair_in_one_episode(self):
        # Rattles across 3.25 A but never leaves 3.75 A until frame 8.
        series = {(0, 1): [3.6, 3.4, 3.2, 3.5, 3.3, 3.2, 3.7, 3.3, None, None, 3.6, 3.7]}
        data = candidates(series)
        single = contact_episodes(data, self.times, enter=3.25)
        self.assertEqual([(e.first_frame, e.last_frame) for e in single], [(2, 2), (5, 5)])
        both = contact_episodes(data, self.times, enter=3.25, leave=3.75)
        # Starts at the first frame within enter, not at the earlier approach frames.
        self.assertEqual(spans(both), [((0, 1), 2, 7, 6, True, False)])
        self.assertAlmostEqual(both[0].observed_span_ps, 2.5)
        # The late run (frames 10-11) never comes within enter: no episode.
        self.assertEqual(len(both), 1)

    def test_gap_bridging_and_censoring(self):
        series = {(0, 1): [None, None, 3.0, None, 3.0, 3.0, None, None, None, 3.0, 3.0, 3.0]}
        data = candidates(series)
        self.assertEqual(spans(contact_episodes(data, self.times, enter=3.25)),
                         [((0, 1), 2, 2, 1, False, False), ((0, 1), 4, 5, 2, False, False),
                          ((0, 1), 9, 11, 3, False, True)])
        self.assertEqual(spans(contact_episodes(data, self.times, enter=3.25, max_gap_frames=1)),
                         [((0, 1), 2, 5, 3, False, False), ((0, 1), 9, 11, 3, False, True)])
        self.assertEqual(spans(contact_episodes(data, self.times, enter=3.25, max_gap_frames=2)),
                         [((0, 1), 2, 5, 3, True, False), ((0, 1), 9, 11, 3, False, True)])
        self.assertEqual(spans(contact_episodes(data, self.times, enter=3.25, max_gap_frames=3)),
                         [((0, 1), 2, 11, 6, True, True)])

    def test_validation(self):
        data = candidates({(0, 1): [3.0] * 12})
        for kwargs in (dict(enter=3.5, leave=3.0), dict(enter=3.0, leave=4.0), dict(enter=0),
                       dict(enter=3.0, max_gap_frames=-1)):
            with self.assertRaises(ValueError):
                contact_episodes(data, self.times, **kwargs)
        with self.assertRaises(ValueError):
            contact_episodes(data, self.times[:-1], enter=3.0)
        bad = candidates({(-1, 1): [3.0] * 12})
        with self.assertRaisesRegex(ValueError, "initial molecules"):
            contact_episodes(bad, self.times, enter=3.5)


class EnvironmentTests(unittest.TestCase):
    def test_first_shell_uses_minimum_image_and_excludes_members(self):
        cell = np.diag([20.0, 20.0, 20.0])
        com = np.array([[0.5, 0, 0], [2.0, 0, 0], [19.0, 0, 0], [6.0, 0, 0], [10.0, 10.0, 10.0]])
        self.assertEqual(first_shell(com, cell, [0, 1], 3.0), frozenset({2}))    # 19 is 1.5 A from 0.5
        self.assertEqual(first_shell(com, cell, [0, 1], 4.5), frozenset({2, 3}))
        tilted = np.array([[20.0, 0, 0], [5.0, 20.0, 0], [0, 0, 20.0]])
        com = np.array([[0, 0.5, 0], [4.0, 19.0, 0], [10.0, 10.0, 0]])            # image of 1 is (-1, -1, 0)
        self.assertEqual(first_shell(com, tilted, [0], 2.5), frozenset({1}))
        with self.assertRaises(ValueError):
            first_shell(com, cell, [0], 10.0)

    def test_shell_overlap(self):
        self.assertEqual(shell_overlap({1, 2, 3}, {2, 3, 4}), 0.5)
        self.assertEqual(shell_overlap(set(), set()), 1.0)
        self.assertEqual(shell_overlap({1}, set()), 0.0)

    def test_environment_cases_split_only_when_the_shell_changes(self):
        times = np.arange(12) * 0.5
        series = {(0, 1): [3.0, 3.0, None, None, 3.0, 3.0, None, None, 3.0, 3.0, None, None]}
        episodes = contact_episodes(candidates(series), times, enter=3.25)
        self.assertEqual(len(episodes), 3)
        cell = np.diag([30.0, 30.0, 30.0])
        com = np.zeros((12, 6, 3))
        com[:, 0], com[:, 1] = [0, 0, 0], [3, 0, 0]
        com[:, 2], com[:, 3] = [0, 4, 0], [0, -4, 0]          # shell {2, 3} ...
        com[:, 4], com[:, 5] = [15, 15, 15], [14, 14, 14]     # ... 4 and 5 far away
        com[8:, 2], com[8:, 3] = [15, 0, 0], [15, 5, 0]       # before episode 3 the shell is replaced
        com[8:, 4], com[8:, 5] = [0, 0, 4], [3, 0, -4]
        cases = environment_cases(episodes, com, np.repeat(cell[None], 12, axis=0), radius=6.0)
        self.assertEqual([len(c.episodes) for c in cases], [2, 1])
        self.assertEqual(cases[0].shell, frozenset({2, 3}))
        self.assertIsNone(cases[0].overlap_with_previous)
        self.assertEqual(cases[1].shell, frozenset({4, 5}))
        self.assertEqual(cases[1].overlap_with_previous, 0.0)
        self.assertAlmostEqual(cases[0].contact_ps, 1.0)
        merged = environment_cases(episodes, com, np.repeat(cell[None], 12, axis=0), radius=6.0, min_overlap=0)
        self.assertEqual([len(c.episodes) for c in merged], [3])


if __name__ == "__main__":
    unittest.main()
