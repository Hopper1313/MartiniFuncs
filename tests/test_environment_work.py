"""MartiniFuncs.reactions.environment_work: frame averaging and the surroundings along a path (toy calculators)."""
import importlib.util
import unittest

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from numpy.testing import assert_allclose

from MartiniFuncs.chemistry.anthracene_ma.build import reference_structure
from MartiniFuncs.reactions.environment_work import (environment_profile, mean_generalized_force, place_in_cavity,
                                                     standard_error, statistical_inefficiency)

HAS_CMCC = importlib.util.find_spec("cmcc_reactions") is not None and importlib.util.find_spec("Psience") is not None


class Springs(Calculator):
    """Every atom pair joined by the same weak spring: E = k/2 sum_ij (d_ij - 3)^2, any number of atoms."""
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x = self.atoms.positions
        v = x[:, None] - x[None]
        d = np.linalg.norm(v, axis=-1) + np.eye(len(x))
        s = 0.05 * (d - 3.0) * (1 - np.eye(len(x)))
        self.results = {"energy": 0.5 * 0.05 * float((((d - 3.0) * (1 - np.eye(len(x)))) ** 2).sum()) / 2,
                        "forces": -(s[..., None] * v / d[..., None]).sum(1)}


class StatisticsTests(unittest.TestCase):
    def test_independent_values_count_fully(self):
        x = np.random.default_rng(0).normal(size=4000)
        self.assertLess(statistical_inefficiency(x), 1.2)
        self.assertAlmostEqual(standard_error(x), 1 / np.sqrt(4000), delta=0.003)

    def test_correlated_values_count_less(self):
        rng, x = np.random.default_rng(1), np.zeros(20000)
        for k in range(1, len(x)):
            x[k] = 0.8 * x[k - 1] + rng.normal()
        self.assertAlmostEqual(statistical_inefficiency(x), 9.0, delta=1.5)          # (1 + 0.8) / (1 - 0.8)

    def test_mean_needs_finite_rows(self):
        assert_allclose(mean_generalized_force([[1.0, 2.0], [3.0, 4.0]]), [2.0, 3.0])
        for bad in ([[np.nan, 1.0]], np.empty((0, 3)), [1.0, 2.0]):
            with self.assertRaises(ValueError):
                mean_generalized_force(bad)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.cluster = Atoms("C2H2O4", positions=rng.uniform(0, 5, size=(8, 3)))
        self.rows = np.array([3, 0, 1, 2])
        start = self.cluster.positions[self.rows]
        self.path = np.array([start + t * np.outer([1, 1, -1, 0.5], [0.3, 0.2, -0.4]) for t in np.linspace(0, 1, 81)])

    def test_energy_and_forces_give_the_same_work(self):
        profile = environment_profile(self.cluster, self.rows, self.path, Springs())
        self.assertGreater(abs(profile.work), 1e-3)
        self.assertAlmostEqual(profile.work, profile.force_work, places=5)
        assert_allclose(profile.shells[-1][4:], self.cluster.positions[4:])

    def test_relaxed_shell_follows_and_forces_still_match(self):
        relax = np.array([4, 5, 6])
        settled = environment_profile(self.cluster, self.rows, self.path[-1:], Springs(), relax=relax, fmax=1e-6,
                                      steps=3000).shells[0]
        profile = environment_profile(self.cluster, self.rows, self.path[::-1], Springs(), relax=relax, fmax=1e-6,
                                      steps=3000, shell=settled)
        self.assertTrue(all(profile.converged))
        self.assertAlmostEqual(profile.work, profile.force_work, places=5)      # envelope theorem
        assert_allclose(profile.shells[-1][7], self.cluster.positions[7])
        self.assertGreater(np.abs(profile.shells[-1][4:7] - profile.shells[0][4:7]).max(), 1e-3)
        fixed = environment_profile(self.cluster, self.rows, self.path[::-1], Springs(), shell=profile.shells[0])
        self.assertGreaterEqual(profile.work, fixed.work - 1e-9)                # relaxing can only help

    def test_a_shell_that_jumps_shows_as_a_mismatch(self):
        profile = environment_profile(self.cluster, self.rows, self.path, Springs(), relax=[4, 5, 6], fmax=1e-6,
                                      steps=3000)
        self.assertGreater(np.abs(np.diff(profile.shells, axis=0)).max(), 1.0)
        self.assertGreater(abs(profile.work - profile.force_work), 5e-3)

    def test_pair_rows_cannot_relax(self):
        with self.assertRaises(ValueError):
            environment_profile(self.cluster, self.rows, self.path, Springs(), relax=[0, 5])

    def test_placement_superposes_on_the_cavity(self):
        from scipy.spatial.transform import Rotation
        cavity, masses = self.path[0], np.array([12.0, 1.0, 1.0, 16.0])
        moved = cavity @ Rotation.random(random_state=0).as_matrix().T + 4.0
        assert_allclose(place_in_cavity([moved], cavity, masses)[0], cavity, atol=1e-9)


@unittest.skipUnless(HAS_CMCC, "cmcc-reactions / Psience not importable")
class GeneralizedForceTests(unittest.TestCase):
    def test_does_not_depend_on_position_or_orientation(self):
        from scipy.spatial.transform import Rotation
        from MartiniFuncs.reactions.environment_work import pair_generalized_force
        from MartiniFuncs.reactions.force_modified import PairInput, pair_internal_coordinates
        ts, r = reference_structure("transition_state"), reference_structure("reactant_complex")
        specs = pair_internal_coordinates(ts, role_labels=("ANT", "MA"))
        forces = np.random.default_rng(3).normal(scale=0.3, size=(len(r), 3))
        turn = Rotation.random(random_state=1).as_matrix().T
        moved = r.copy()
        moved.positions = r.positions @ turn + 5.0
        a, b = (pair_generalized_force(PairInput(x, f, np.arange(len(r)), 0.0), ts, specs, role_labels=("ANT", "MA"))
                for x, f in ((r, forces), (moved, forces @ turn)))
        assert_allclose(a, b, atol=1e-9)

    def test_equals_the_force_the_optimization_fits(self):
        from MartiniFuncs.reactions.environment_work import pair_generalized_force
        from MartiniFuncs.reactions.force_modified import (InternalForce, PairInput, fragment_shear_projector,
                                                           pair_internal_coordinates)
        ts, r = reference_structure("transition_state"), reference_structure("reactant_complex")
        specs = pair_internal_coordinates(ts, role_labels=("ANT", "MA"))
        roles = np.asarray(ts.arrays["pair_role"]).astype(str)
        forces = np.random.default_rng(3).normal(scale=0.3, size=(len(r), 3))
        P = fragment_shear_projector(r.positions, r.get_masses(), *(np.flatnonzero(roles == k) for k in ("ANT", "MA")))
        expected = InternalForce.from_cartesian(specs, r.positions, (P @ forces.ravel()).reshape(-1, 3)).generalized
        assert_allclose(pair_generalized_force(PairInput(r, forces, np.arange(len(r)), 0.0), ts, specs,
                                               role_labels=("ANT", "MA")), expected, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
