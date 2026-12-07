"""MartiniFuncs.reactions: reference mapping, pair input, charge/spin proxy and cmcc force bookkeeping.

ASE's EMT calculator stands in for UMA. The cmcc tests need cmcc-reactions
(the external/cmcc-reactions submodule, installed or on PYTHONPATH) with
Psience/McUtils; they are skipped otherwise.
"""
import importlib.util
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT

from MartiniFuncs.chemistry.anthracene_ma.build import reference_structure
from MartiniFuncs.reactions.force_modified import ChargeSpinProxy, pair_input
from MartiniFuncs.reactions.mapping import map_reference

HAS_CMCC = importlib.util.find_spec("cmcc_reactions") is not None and importlib.util.find_spec("Psience") is not None


def exported(atoms, forces, permutation):
    """A decomposed export of atoms (pair_role kept) in shuffled row order, with environment_forces."""
    out = Atoms(np.asarray(atoms.get_chemical_symbols())[permutation].tolist(), positions=atoms.positions[permutation])
    out.new_array("pair_role", np.asarray(atoms.arrays["pair_role"])[permutation])
    out.new_array("environment_forces", forces[permutation])
    return out


class Recorder(Calculator):
    """Records atoms.info of each call; zero energy and forces."""
    implemented_properties = ["energy", "forces"]
    seen = []

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        Recorder.seen.append(dict(atoms.info))
        self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}


class MappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ts = reference_structure("transition_state")
        cls.complex = reference_structure("reactant_complex")
        cls.labels = ("ANT", "MA")

    def test_reference_onto_shuffled_pair(self):
        permutation = np.random.default_rng(5).permutation(len(self.complex))
        pair = exported(self.complex, np.zeros((len(self.complex), 3)), permutation)
        order, rmsd = map_reference(pair, self.ts, role_labels=self.labels)
        assert_array_equal(permutation[order], np.arange(len(self.complex)))
        self.assertLess(rmsd, 0.5)

    def test_symmetry_choice_is_the_best_superposition(self):
        # The TS onto itself: of the symmetry-equivalent matchings the identity fits exactly.
        order, rmsd = map_reference(self.ts, self.ts, role_labels=self.labels)
        self.assertLess(rmsd, 1e-6)
        assert_array_equal(order, np.arange(len(self.ts)))

    def test_mismatched_members_are_rejected(self):
        wrong = self.complex.copy()
        roles = np.asarray(wrong.arrays["pair_role"]).copy()
        roles[np.flatnonzero(roles == "ANT")[0]] = "MA"
        wrong.arrays["pair_role"] = roles
        with self.assertRaisesRegex(ValueError, "atoms in the pair"):
            map_reference(wrong, self.ts, role_labels=self.labels)

    def test_pair_input_reorders_symbols_positions_and_forces(self):
        permutation = np.random.default_rng(11).permutation(len(self.complex))
        forces = np.random.default_rng(2).normal(size=(len(self.complex), 3))
        pair = pair_input(exported(self.complex, forces, permutation), self.ts, role_labels=self.labels)
        self.assertEqual(pair.atoms.get_chemical_symbols(), self.ts.get_chemical_symbols())
        assert_allclose(pair.atoms.positions, self.complex.positions)
        assert_allclose(pair.external_forces, forces)
        assert_array_equal(permutation[pair.rows], np.arange(len(self.complex)))

    def test_pair_input_needs_the_decomposition(self):
        structure = self.complex.copy()
        with self.assertRaisesRegex(ValueError, "environment_forces"):
            pair_input(structure, self.ts, role_labels=self.labels)


class ProxyTests(unittest.TestCase):
    def test_charge_and_spin_always_reach_the_calculator(self):
        Recorder.seen = []
        atoms = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
        atoms.calc = ChargeSpinProxy(Recorder(), charge=-1, spin=2)
        atoms.get_forces()
        self.assertEqual((Recorder.seen[-1]["charge"], Recorder.seen[-1]["spin"]), (-1, 2))
        self.assertNotIn("charge", atoms.info)          # the caller's atoms are not modified


@unittest.skipUnless(HAS_CMCC, "cmcc-reactions / Psience not importable")
class CmccForceTests(unittest.TestCase):
    """At the starting geometry cmcc applies F_ext with its net force and torque removed."""

    @classmethod
    def setUpClass(cls):
        from cmcc_reactions.optimal_directions import ForceOptimizer, cartesian_transrot_projector
        from MartiniFuncs.reactions.force_modified import (_units, cmcc_evaluator, force_in_ts_frame,
                                                           psience_molecule)
        cls.projector = staticmethod(cartesian_transrot_projector)
        cls.ts = reference_structure("transition_state")
        complex_ = reference_structure("reactant_complex")
        forces = np.random.default_rng(4).normal(scale=0.1, size=(len(complex_), 3))   # net force and torque
        cls.pair = pair_input(exported(complex_, forces, np.arange(len(complex_))), cls.ts, role_labels=("ANT", "MA"))
        evaluator = cmcc_evaluator(cls.ts.get_chemical_symbols(), EMT())
        cls.bohr, hartree = _units()
        cls.per_bohr = hartree / cls.bohr
        cls.optimizer = ForceOptimizer(psience_molecule(cls.pair.atoms, evaluator), psience_molecule(cls.ts, evaluator),
                                       reembed=True, precompute_modes=False,
                                       transition_state_hessian=np.eye(3 * len(cls.ts)))
        cls.force_ts = force_in_ts_frame(cls.optimizer, cls.pair.atoms.positions, cls.pair.external_forces)

    def applied_at_start(self, remove_transrot):
        magnitude = np.linalg.norm(self.force_ts)
        function, _ = self.optimizer.mode_force_function(
            0, magnitude=magnitude * self.per_bohr, displacements=(self.force_ts / magnitude).reshape(1, -1),
            mass_weight=False, reembed_displacements=True, remove_transrot=remove_transrot, remove_orientation=False)
        coords = np.asarray(self.optimizer.rs.coords)
        return -np.asarray(function(coords.ravel(), np.zeros(coords.size))).reshape(-1, 3) / self.per_bohr, coords

    def test_ts_frame_force_is_f_ext_at_the_start(self):
        applied, coords = self.applied_at_start(False)
        # cmcc's reactant is the MD pair rotated; rotate F_ext the same way and compare.
        from MartiniFuncs.structure.alignment import kabsch_rotation
        md = self.pair.atoms.positions
        rotation = kabsch_rotation(md - md.mean(0), coords / self.bohr - (coords / self.bohr).mean(0))
        assert_allclose(applied, self.pair.external_forces @ rotation, atol=1e-10)

    def test_net_force_and_torque_removed_and_nothing_else(self):
        applied, coords = self.applied_at_start(True)
        raw, _ = self.applied_at_start(False)
        masses = np.asarray(self.optimizer.ts.masses, dtype=float)
        expected = (self.projector(coords / self.bohr, masses) @ raw.ravel()).reshape(-1, 3)
        assert_allclose(applied, expected, atol=1e-10)
        x = coords / self.bohr
        com = masses @ x / masses.sum()
        assert_allclose(applied.sum(axis=0), 0, atol=1e-10)
        assert_allclose(np.cross(x - com, applied).sum(axis=0), 0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
