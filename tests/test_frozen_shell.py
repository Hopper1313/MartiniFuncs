"""MartiniFuncs.reactions.frozen_shell: choosing the solvation shell around an MD pair."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from ase import Atoms

from MartiniFuncs.chemistry.anthracene_ma.build import reference_structure
from MartiniFuncs.reactions.frozen_shell import BONDI_RADII, select_shell, shell_contact_margins


def cluster_with_shell(offsets):
    """The reactant complex (pair_role ANT/MA) plus one MA copy per offset vector, labelled shell, shuffled."""
    pair = reference_structure("reactant_complex")
    ma = pair[np.asarray(pair.arrays["pair_role"]).astype(str) == "MA"]
    symbols = list(pair.get_chemical_symbols())
    positions = [pair.positions]
    roles = list(np.asarray(pair.arrays["pair_role"]).astype(str))
    for offset in offsets:
        symbols += ma.get_chemical_symbols()
        positions.append(ma.positions + np.asarray(offset))
        roles += ["shell"] * len(ma)
    out = Atoms(symbols, positions=np.vstack(positions))
    out.new_array("pair_role", np.array(roles))
    out.new_array("tag_row", np.arange(len(out)))
    order = np.random.default_rng(2).permutation(len(out))
    shuffled = out[order]
    shuffled.info["frame_index"] = 3
    return shuffled


def min_contact(cluster, rows_a, rows_b):
    x = cluster.positions
    return np.linalg.norm(x[rows_a][:, None] - x[rows_b][None], axis=2).min()


class SelectShellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # two shell copies of MA: one pushed 20 A away, one 60 A away; then pull one in to a chosen contact
        cls.cluster = cluster_with_shell([(20.0, 0, 0), (60.0, 0, 0)])

    def test_margins_are_distance_minus_radius_sum(self):
        rows, margins = shell_contact_margins(self.cluster, role_labels=("ANT", "MA"))
        roles = np.asarray(self.cluster.arrays["pair_role"]).astype(str)
        pair = np.flatnonzero(roles != "shell")
        symbols = np.asarray(self.cluster.get_chemical_symbols())
        r = np.array([BONDI_RADII[s] for s in symbols])
        x = self.cluster.positions
        for molecule, margin in zip(rows, margins):
            d = np.linalg.norm(x[molecule][:, None] - x[pair][None], axis=2) - (r[molecule][:, None] + r[pair][None])
            self.assertAlmostEqual(margin, d.min(), places=10)

    def test_contact_keeps_only_molecules_within_the_margin(self):
        rows, margins = shell_contact_margins(self.cluster, role_labels=("ANT", "MA"))
        near = float(np.min(margins))
        kept = select_shell(self.cluster, mode="contact", margin=near + 1.0, role_labels=("ANT", "MA"))
        self.assertEqual(kept.info["n_shell_molecules"], int(np.sum(margins < near + 1.0)))
        none = select_shell(self.cluster, mode="contact", margin=near - 0.1, role_labels=("ANT", "MA"))
        self.assertEqual(none.info["n_shell_molecules"], 0)
        self.assertEqual(len(none), 33)

    def test_cutoff_keeps_whole_molecules_by_closest_atom(self):
        roles = np.asarray(self.cluster.arrays["pair_role"]).astype(str)
        pair = np.flatnonzero(roles != "shell")
        out = select_shell(self.cluster, mode="cutoff", radius=30.0, role_labels=("ANT", "MA"))
        self.assertEqual(out.info["n_shell_molecules"], 1)                   # the 20 A copy, not the 60 A one
        self.assertEqual(out.info["n_shell"], 9)
        shell_rows = out.arrays["source_row"][33:]
        self.assertLess(min_contact(self.cluster, shell_rows, pair), 30.0)

    def test_pair_first_and_rows_traceable(self):
        out = select_shell(self.cluster, mode="cutoff", radius=30.0, role_labels=("ANT", "MA"))
        roles = np.asarray(out.arrays["pair_role"]).astype(str)
        self.assertTrue(np.all(roles[:33] != "shell") and np.all(roles[33:] == "shell"))
        assert_allclose(out.positions, self.cluster.positions[out.arrays["source_row"]])
        assert_array_equal(out.arrays["tag_row"], self.cluster.arrays["tag_row"][out.arrays["source_row"]])
        self.assertEqual(out.info["frame_index"], 3)
        self.assertEqual(out.info["shell_mode"], "cutoff")
        self.assertEqual(out.info["shell_radius"], 30.0)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            select_shell(self.cluster, mode="cutoff", role_labels=("ANT", "MA"))
        with self.assertRaises(ValueError):
            select_shell(self.cluster, mode="nearest", role_labels=("ANT", "MA"))


if __name__ == "__main__":
    unittest.main()
