"""MartiniFuncs.reactions.frozen_shell: choosing the solvation shell around an MD pair."""
import importlib.util
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from MartiniFuncs.chemistry.anthracene_ma.build import reference_structure
from MartiniFuncs.reactions.frozen_shell import BONDI_RADII, select_shell, shell_contact_margins

HAS_CMCC = importlib.util.find_spec("cmcc_reactions") is not None and importlib.util.find_spec("Psience") is not None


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


class Harmonic(Calculator):
    """E = 1/2 sum_k K_k |x_k - x0_k|^2 per atom (isotropic springs to fixed points)."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, centres, springs):
        super().__init__()
        self.centres, self.springs = np.asarray(centres, float), np.asarray(springs, float)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        d = self.atoms.positions - self.centres
        self.results = {"energy": 0.5 * float((self.springs[:, None] * d ** 2).sum()),
                        "forces": -self.springs[:, None] * d}


class FreeAtomFrequencyTests(unittest.TestCase):
    def test_isotropic_springs_give_their_frequencies(self):
        from ase import units
        from MartiniFuncs.reactions.frozen_shell import free_atom_frequencies
        x = np.array([[0.0, 0, 0], [3.0, 0, 0], [0, 3.0, 0]])
        atoms = Atoms("CHO", positions=x)
        springs = np.array([2.0, 5.0, 9.0])                               # eV/A^2
        freqs, modes = free_atom_frequencies(atoms, Harmonic(x, springs), [0, 1], step=1e-3)
        m = atoms.get_masses()[:2]
        expected = np.sqrt(springs[:2] / m) * np.sqrt(units._e / units._amu) * 1e10 / (2 * np.pi * units._c * 100)
        assert_allclose(np.sort(freqs), np.sort(np.repeat(expected, 3)), rtol=1e-6)
        self.assertEqual(len(modes), 6)
        for mode in modes:
            assert_allclose(mode[2], 0.0)                                 # the frozen atom never moves
            self.assertAlmostEqual(np.linalg.norm(mode, axis=1).max(), 1.0)


@unittest.skipUnless(HAS_CMCC, "cmcc-reactions / Psience not importable")
class FrozenShellReactionTests(unittest.TestCase):
    """Mechanics of the per-pair workflow on a harmonic stand-in model (every atom tied to its start).

    The model has no saddle, so the saddle search does not converge here; only the bookkeeping is tested.
    """

    @classmethod
    def setUpClass(cls):
        from MartiniFuncs.reactions.frozen_shell import frozen_shell_reaction
        cls.cluster = select_shell(cluster_with_shell([(0.0, 0.0, 6.5)]), mode="cutoff", radius=8.0,
                                   role_labels=("ANT", "MA"))
        model = Harmonic(cls.cluster.positions, np.full(len(cls.cluster), 1.0))
        cls.lines = []
        cls.result = frozen_shell_reaction(cls.cluster, model, reference_structure("transition_state"),
                                           role_labels=("ANT", "MA"), fmax=0.05, steps=30, scan_end=2.4,
                                           scan_step=0.3, scan_fmax=0.05, scan_steps=300, scan_drop=1e9,
                                           check_ts=True, progress=cls.lines.append)

    def test_shell_never_moves(self):
        shell = slice(33, None)
        self.assertEqual(self.cluster.info["n_shell_molecules"], 1)
        for atoms in (self.result.reactant, self.result.transition_state):
            assert_array_equal(atoms.positions[shell], self.cluster.positions[shell])

    def test_scan_realizes_its_targets_and_steps_down(self):
        scan = self.result.scan
        self.assertGreaterEqual(len(scan), 2)
        for point in scan[1:]:
            assert_allclose(point["distances"], point["targets"], atol=1e-5)
        targets = np.array([p["targets"] for p in scan])
        self.assertTrue(np.all(np.diff(targets, axis=0) <= 1e-12))       # no bond is ever stretched
        self.assertTrue(np.all(np.diff(targets.max(axis=1)) < 0))         # the longer one always shortens

    def test_result_fields_are_consistent(self):
        r = self.result
        self.assertEqual(len(r.forming), 2)
        self.assertTrue(all(i < 33 and j < 33 for i, j in r.forming))
        self.assertAlmostEqual(r.barrier, r.energy_transition_state - r.energy_reactant)
        self.assertEqual(r.ts_check.hessian_method, "finite_diff_free_atoms")
        self.assertEqual(len(r.ts_check.frequencies), 99)
        self.assertTrue(any(line.startswith("reactant") for line in self.lines))
        self.assertTrue(any(line.startswith("TS check") for line in self.lines))
        energies = [p["energy"] for p in self.result.scan]
        self.assertTrue(all(b > a for a, b in zip(energies, energies[1:])))   # pulling against the springs costs energy
        self.assertTrue(any("scan maximum at the last point" in line for line in self.lines))

    def test_nothing_to_scan_is_an_error(self):
        from MartiniFuncs.reactions.frozen_shell import frozen_shell_reaction
        model = Harmonic(self.cluster.positions, np.full(len(self.cluster), 1.0))
        with self.assertRaises(ValueError):
            frozen_shell_reaction(self.cluster, model, reference_structure("transition_state"),
                                  role_labels=("ANT", "MA"), scan_end=10.0, progress=None)


class InnerLayerTests(unittest.TestCase):
    def test_inner_margin_marks_the_contact_layer(self):
        cluster = cluster_with_shell([(0.0, 0.0, 6.5), (0.0, 0.0, -11.0)])
        _, margins = shell_contact_margins(cluster, role_labels=("ANT", "MA"))
        cut = float(np.mean(margins))                                     # between the two molecules' margins
        out = select_shell(cluster, mode="cutoff", radius=20.0, role_labels=("ANT", "MA"), inner_margin=cut)
        layer = np.asarray(out.arrays["shell_layer"]).astype(str)
        assert_array_equal(layer[:33], "pair")
        self.assertEqual(sorted(set(layer[33:])), ["inner", "outer"])
        self.assertEqual(out.info["n_inner_molecules"], 1)
        self.assertEqual(out.info["inner_margin"], cut)
        inner = np.flatnonzero(layer == "inner")
        outer = np.flatnonzero(layer == "outer")
        self.assertLess(min_contact(out, np.arange(33), inner), min_contact(out, np.arange(33), outer))

    def test_without_inner_margin_there_is_no_layer_array(self):
        out = select_shell(cluster_with_shell([(0.0, 0.0, 6.5)]), mode="cutoff", radius=8.0,
                           role_labels=("ANT", "MA"))
        self.assertNotIn("shell_layer", out.arrays)


@unittest.skipUnless(HAS_CMCC, "cmcc-reactions / Psience not importable")
class RelaxedInnerLayerTests(unittest.TestCase):
    """The inner layer relaxes (its springs pull it off its MD position) while the outer layer stays frozen."""

    @classmethod
    def setUpClass(cls):
        from MartiniFuncs.reactions.frozen_shell import frozen_shell_reaction
        cluster = cluster_with_shell([(0.0, 0.0, 6.5), (0.0, 0.0, -11.0)])
        _, margins = shell_contact_margins(cluster, role_labels=("ANT", "MA"))
        cls.cluster = select_shell(cluster, mode="cutoff", radius=20.0, role_labels=("ANT", "MA"),
                                   inner_margin=float(np.mean(margins)))
        layer = np.asarray(cls.cluster.arrays["shell_layer"]).astype(str)
        cls.inner, cls.outer = np.flatnonzero(layer == "inner"), np.flatnonzero(layer == "outer")
        centres = cls.cluster.positions.copy()
        centres[cls.inner] += [0.3, 0.0, 0.0]                             # the inner layer wants to move
        centres[cls.outer] += [0.3, 0.0, 0.0]                             # so would the outer, but it is frozen
        model = Harmonic(centres, np.full(len(cls.cluster), 1.0))
        cls.lines = []
        cls.result = frozen_shell_reaction(cls.cluster, model, reference_structure("transition_state"),
                                           role_labels=("ANT", "MA"), fmax=0.05, steps=5, scan_end=2.4,
                                           scan_step=0.3, scan_fmax=0.05, scan_steps=300, scan_drop=1e9,
                                           check_ts=False, progress=cls.lines.append)

    def test_outer_frozen_inner_relaxed(self):
        for atoms in (self.result.reactant, self.result.transition_state):
            assert_array_equal(atoms.positions[self.outer], self.cluster.positions[self.outer])
        moved = self.result.reactant.positions[self.inner] - self.cluster.positions[self.inner]
        assert_allclose(moved, np.tile([0.3, 0.0, 0.0], (len(self.inner), 1)), atol=0.05)

    def test_info_records_the_free_atoms_and_method(self):
        self.assertEqual(self.result.info["n_flexible_atoms"], len(self.inner))
        self.assertEqual(self.result.info["saddle_method"], "prfo")
        self.assertIn("hessian_evaluations", self.result.info["saddle"])
        self.assertTrue(any(line.startswith(f"free atoms: pair 33 + inner shell {len(self.inner)}")
                            for line in self.lines))

    def test_relax_inner_false_freezes_every_shell_atom(self):
        from MartiniFuncs.reactions.frozen_shell import frozen_shell_reaction
        model = Harmonic(self.cluster.positions + 0.1, np.full(len(self.cluster), 1.0))
        result = frozen_shell_reaction(self.cluster, model, reference_structure("transition_state"),
                                       role_labels=("ANT", "MA"), fmax=0.05, steps=2, scan_end=2.4,
                                       scan_step=0.6, scan_fmax=0.05, scan_steps=300, scan_drop=1e9,
                                       check_ts=False, relax_inner=False, progress=None)
        shell = np.concatenate([self.inner, self.outer])
        assert_array_equal(result.reactant.positions[shell], self.cluster.positions[shell])
        self.assertEqual(result.info["n_flexible_atoms"], 0)


class SaddleStartTests(unittest.TestCase):
    """The two failure modes of the first layered run: a shell jump early in the scan, and none in range."""

    @staticmethod
    def scan(rows):
        return [dict(distances=list(d), energy=e) for d, e in rows]

    def test_an_early_higher_point_outside_the_range_is_ignored(self):
        from MartiniFuncs.reactions.frozen_shell import saddle_starts
        scan = self.scan([((3.6, 3.6), 0.0), ((2.9, 2.9), 1.5), ((2.4, 2.4), 0.8), ((2.3, 2.3), 1.0),
                          ((2.2, 2.2), 0.9), ((1.9, 1.9), 0.2)])
        self.assertEqual(saddle_starts(scan, count=2), [3, 4])            # highest in range, then nearest the gas TS
        self.assertEqual(saddle_starts(scan, count=9), [3, 4, 2, 5])
        self.assertEqual(saddle_starts(scan[:2], count=2), [1])           # nothing in range: the overall maximum


class DoubleWell(Harmonic):
    """Harmonic, plus a quartic double well in the x distance of one atom pair (saddle at separation d0)."""

    def __init__(self, centres, springs, pair, d0, width, height):
        super().__init__(centres, springs)
        self.pair, self.d0, self.width, self.height = pair, d0, width, height

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        i, j = self.pair
        x = self.atoms.positions
        s = (x[i, 0] - x[j, 0] - self.d0) / self.width
        self.results["energy"] += self.height * (s ** 2 - 1) ** 2
        g = 4 * self.height * s * (s ** 2 - 1) / self.width
        self.results["forces"][i, 0] -= g
        self.results["forces"][j, 0] += g


class FrozenTsCheckTests(unittest.TestCase):
    """Two atoms with a saddle at separation 2.2 A, minima at 2.2 -+ 0.8 A, and one relaxing shell atom."""

    def setUp(self):
        x = np.array([[2.2, 0, 0], [0, 0, 0], [0, 6.0, 0], [0, 9.0, 0]], float)
        self.ts = Atoms("CCHH", positions=x)
        self.ts.new_array("shell_layer", np.array(["pair", "pair", "inner", "outer"]))
        self.model = DoubleWell(x, [0.01, 0.01, 1.0, 1.0], (0, 1), 2.2, 0.8, 0.5)

    def test_the_forming_range_and_convergence_decide_validity(self):
        from MartiniFuncs.reactions.frozen_shell import check_frozen_ts
        def valid(**options):
            return check_frozen_ts(self.ts, self.model, ((0, 1),), [0, 1], **options)[0].valid
        self.assertTrue(valid())
        self.assertFalse(valid(forming_range=(1.7, 2.1)))
        self.assertFalse(valid(converged=False))

    @unittest.skipUnless(HAS_CMCC, "cmcc-reactions / Psience not importable")
    def test_matched_reactant_opens_the_bond_and_keeps_the_outer_shell(self):
        from MartiniFuncs.reactions.frozen_shell import check_frozen_ts, matched_reactant
        _, mode = check_frozen_ts(self.ts, self.model, ((0, 1),), [0, 1])
        for sign in (1, -1):                                              # the mode's sign is arbitrary
            out = matched_reactant(self.ts, self.model, ((0, 1),), [0, 1], sign * mode, fmax=1e-3)
            self.assertTrue(out.is_reactant)
            self.assertAlmostEqual(out.distances[0], 3.0, delta=0.02)
            self.assertAlmostEqual(out.shell_rms, 0.0, delta=1e-6)
            assert_array_equal(out.atoms.positions[3], self.ts.positions[3])


class ShiftingShell(DoubleWell):
    """DoubleWell plus a relaxing atom (row 2) with two sites in y, the second lower by `gain` (eV)."""

    def __init__(self, *args, y0, gap, barrier, gain):
        super().__init__(*args)
        self.y0, self.gap, self.barrier, self.gain = y0, gap, barrier, gain

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        if len(atoms) != len(self.centres):                               # a part on its own: not modelled
            Calculator.calculate(self, atoms, properties, system_changes)
            self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}
            return
        super().calculate(atoms, properties, system_changes)
        s = (self.atoms.positions[2, 1] - self.y0) / self.gap * 2 - 1     # -1 at the first site, +1 at the second
        self.results["energy"] += self.barrier * (s ** 2 - 1) ** 2 - self.gain * (s + 1) / 2
        self.results["forces"][2, 1] -= (4 * self.barrier * s * (s ** 2 - 1) - self.gain / 2) * 2 / self.gap


class PartEnergies(Calculator):
    """1 eV per atom plus 0.1 eV per pair of atoms."""
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        n = len(self.atoms)
        self.results = {"energy": n + 0.1 * n * (n - 1) / 2, "forces": np.zeros((n, 3))}


class ShellPartsTests(unittest.TestCase):
    def test_parts_add_up(self):
        from MartiniFuncs.reactions.frozen_shell import shell_energy_parts
        atoms = Atoms("CCHHH", positions=np.arange(15.0).reshape(5, 3))
        parts = shell_energy_parts(atoms, PartEnergies(), [0, 3])
        self.assertAlmostEqual(parts["pair"], 2.1)
        self.assertAlmostEqual(parts["shell"], 3.3)
        self.assertAlmostEqual(parts["total"], 6.0)
        self.assertAlmostEqual(parts["interaction"], 0.6)                 # the 2 x 3 cross pairs

    def test_pair_in_shell_takes_each_part_from_its_source(self):
        from MartiniFuncs.reactions.frozen_shell import pair_in_shell
        a = Atoms("CCHH", positions=np.arange(12.0).reshape(4, 3))
        a.new_array("shell_layer", np.array(["pair", "pair", "inner", "outer"]))
        b = a.copy()
        b.positions[:3] += 1.0
        out = pair_in_shell(a, b, np.array([0, 1]))
        assert_array_equal(out.positions[:2], a.positions[:2])
        assert_array_equal(out.positions[2:], b.positions[2:])
        b.positions[3] += 1.0                                             # a different frozen atom
        with self.assertRaises(ValueError):
            pair_in_shell(a, b, np.array([0, 1]))


@unittest.skipUnless(HAS_CMCC, "cmcc-reactions / Psience not importable")
class TwoWayShellTests(unittest.TestCase):
    """The DoubleWell pair (barrier 0.5 eV, plus soft springs) next to a shell atom with two sites 2 A apart."""

    def run_check(self, reactant_site):
        from MartiniFuncs.reactions.frozen_shell import two_way_shell_check
        x = np.array([[2.2, 0, 0], [0, 0, 0], [0, 6.0, 0], [0, 12.0, 0]], float)
        ts = Atoms("CCHH", positions=x)
        ts.new_array("shell_layer", np.array(["pair", "pair", "inner", "outer"]))
        springs = [0.01, 0.01, 0.0, 1.0]
        model = ShiftingShell(x, springs, (0, 1), 2.2, 0.8, 0.5, y0=6.0, gap=2.0, barrier=0.5, gain=0.3)
        reactant = ts.copy()
        reactant.positions[:2, 0] += [0.4, -0.4]
        reactant.positions[2, 1] = 6.0 + 2.0 * reactant_site
        return two_way_shell_check(ts, reactant, reactant, model, ((0, 1),), np.array([0, 1]), fmax=1e-3,
                                   progress=None)

    def test_a_settled_shell_is_taken_out_of_the_barrier(self):
        out = self.run_check(reactant_site=1)                             # only the reactant is in the lower site
        first = out.own_barriers()["ts_first"]
        self.assertAlmostEqual(first, 0.5 + 0.3, delta=0.02)              # the site's 0.3 eV is in the first barrier
        self.assertAlmostEqual(out.barrier, 0.5, delta=0.02)
        self.assertAlmostEqual(out.lowest("ts").energy - out.states[0].energy, -0.3, delta=0.02)
        self.assertTrue(all(s.usable for s in out.states))
        for s in out.states:
            assert_array_equal(s.atoms.positions[3], out.states[0].atoms.positions[3])

    def test_the_same_shell_changes_nothing(self):
        out = self.run_check(reactant_site=0)
        self.assertEqual(out.rounds, 1)
        self.assertAlmostEqual(out.barrier, out.own_barriers()["ts_first"], delta=0.02)
        self.assertAlmostEqual(out.barrier, 0.5, delta=0.02)


if __name__ == "__main__":
    unittest.main()
