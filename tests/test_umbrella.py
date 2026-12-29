"""Umbrella sampling: targets, windows, PLUMED/LAMMPS inputs, and WHAM/MBAR against known free energies."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose

from MartiniFuncs.sampling import reweighting as rw
from MartiniFuncs.sampling import umbrella as us

T = 400.0
KT = us.KB_EV_PER_K * T


def exact_samples(free, grid, windows, n, rng):
    """Samples from exp(-beta (F + w_k)) on a fine grid (1D: grid (m,); 2D: grid (m, m, 2)), jittered within cells."""
    flat = grid.reshape(-1, grid.shape[-1]) if grid.ndim > 1 else grid[:, None]
    step = (grid[1] - grid[0]) if grid.ndim == 1 else grid[1, 0, 0] - grid[0, 0, 0]
    out = []
    for w in windows:
        energy = free.reshape(-1) + w.bias(flat if w.cv == "pair" else flat[:, 0])
        p = np.exp(-(energy - energy.min()) / KT)
        rows = rng.choice(len(flat), size=n, p=p / p.sum())
        x = flat[rows] + rng.uniform(-step / 2, step / 2, size=(n, flat.shape[1]))
        out.append(x[:, 0] if w.cv == "mean" else x)
    return out


def double_well(x):
    # Reactant well near 3.2, barrier near 2.3 (~0.6 eV), product well near 1.6 (lower).
    return 0.6 * np.exp(-((x - 2.3) / 0.25) ** 2) - 0.3 * np.exp(-((x - 1.6) / 0.15) ** 2) \
        + 2.0 * np.clip(x - 3.4, 0, None) ** 2 + 2.0 * np.clip(1.4 - x, 0, None) ** 2


class WindowAndInputTests(unittest.TestCase):
    def test_collected_frame(self):
        # frames: 0 {(0,1)}, 1 {}, 2 {(2,1)}, 3 {}, 4 {(0,1),(2,1)}, 5 {(0,1)}
        candidates = {"offsets": np.array([0, 1, 1, 2, 2, 4, 5]),
                      "molecules": np.array([[0, 1], [2, 1], [0, 1], [2, 1], [0, 1]])}
        self.assertEqual(us.collected_frame(candidates, 0, 1, 2), 0)        # tie between 0 and 4: earlier
        self.assertEqual(us.collected_frame(candidates, 0, 1, 3), 4)
        self.assertEqual(us.collected_frame(candidates, 0, 1, 2, within=(1, 5)), 4)
        self.assertEqual(us.collected_frame(candidates, 2, 1, 5), 4)
        with self.assertRaises(ValueError):
            us.collected_frame(candidates, 0, 1, 2, within=(1, 3))


    def test_kappa_and_window_grids(self):
        k = us.kappa_for_spacing(0.1, T)
        self.assertAlmostEqual(np.sqrt(KT / k), 0.05)
        windows = us.windows_1d(3.4, 1.5, 0.1, temperature_K=T)
        self.assertEqual(len(windows), 20)
        assert_allclose([w.center[0] for w in windows[:3]], [3.4, 3.3, 3.2])
        self.assertAlmostEqual(windows[-1].center[0], 1.5)
        grid = us.windows_2d(1.5, 3.5, 0.5, temperature_K=T)
        self.assertEqual(len(grid), 25)
        trimmed = us.windows_2d(1.5, 3.5, 0.5, temperature_K=T, max_imbalance=0.5)
        self.assertEqual(len(trimmed), 13)
        self.assertTrue(all(abs(w.center[0] - w.center[1]) <= 0.5 + 1e-9 for w in trimmed))
        assert_allclose(us.Window("pair", (2.0, 3.0), (10.0, 20.0)).bias([[2.5, 3.0], [2.0, 2.0]]), [1.25, 10.0])
        for bad in (dict(cv="mean", center=(1, 2), kappa=(1,)), dict(cv="sum", center=(1,), kappa=(1,)),
                    dict(cv="mean", center=(1,), kappa=(0,))):
            with self.assertRaises(ValueError):
                us.Window(**bad)

    def test_target_plumed_and_lammps_inputs(self):
        try:
            from MartiniFuncs.chemistry.cpd_n4t.build import build_pair, rdkit_templates
        except ImportError:
            raise unittest.SkipTest("RDKit is not installed")
        cpd, n4t = rdkit_templates()
        atoms, geometry = build_pair(cpd, n4t, distance=3.0, ring_dihedral=180, plane_angle=10)
        atoms.set_cell(np.eye(3) * 40.0)
        atoms.pbc = True
        atoms.positions += 20.0
        ids = atoms.arrays["global_index"]
        target = us.target_from_atoms(atoms, ids[:11], ids[11:], pair_model="cpd_n4t", source_frame=7,
                                      timestep=1400, time_ps=0.7)
        expected = tuple((int(a) + 1, int(b) + 1) for a, b in geometry.forming_bonds)   # LAMMPS IDs = global + 1
        self.assertEqual(target.forming_bonds, expected)
        assert_allclose(target.forming_distances, geometry.forming_distances, atol=1e-9)
        self.assertEqual(target.approach_type, "endo")
        self.assertAlmostEqual(abs(target.ring_dihedral), 180.0, places=6)
        bridge, termini, alkene, nitrogen = target.ring_dihedral_atoms
        self.assertEqual(atoms[bridge - 1].symbol, "C")
        self.assertEqual(atoms[nitrogen - 1].symbol, "N")
        self.assertEqual(set(termini), {b[0] for b in expected})
        self.assertEqual(set(alkene), {b[1] for b in expected})

        window = us.Window("mean", (2.4,), (13.8,))
        text = us.plumed_input(target, window)
        self.assertIn("UNITS LENGTH=A ENERGY=eV TIME=ps", text)
        self.assertIn(f"d1: DISTANCE ATOMS={expected[0][0]},{expected[0][1]}", text)
        self.assertIn(f"phi: TORSION ATOMS={bridge},termini,alkene,{nitrogen}", text)
        self.assertIn("restraint: RESTRAINT ARG=xi AT=2.4 KAPPA=13.8", text)
        self.assertIn("PRINT ARG=xi,d1,d2,phi,restraint.bias STRIDE=10 FILE=COLVAR", text)
        pair_text = us.plumed_input(target, us.Window("pair", (2.0, 2.5), (10.0, 10.0)))
        self.assertIn("RESTRAINT ARG=d1,d2 AT=2,2.5 KAPPA=10,10", pair_text)
        pull = us.Pull("mean", (3.0,), (1.6,), 20000, (13.8,))
        pull_text = us.plumed_input(target, pull)
        self.assertIn("MOVINGRESTRAINT ARG=xi STEP0=0 AT0=3 KAPPA0=13.8 STEP1=20000 AT1=1.6 KAPPA1=13.8", pull_text)
        self.assertIn("pull.bias,pull.work", pull_text)
        with self.assertRaises(ValueError):
            us.plumed_input(target, "not a restraint")

        with self.assertRaisesRegex(ValueError, "frame_file"):
            us.lammps_pull_input(target, restart_file="eq.restart", steps=100, write_every=10,
                                 temperature_K=T, pressure_bar=25000)
        framed = us.UmbrellaTarget(**{**target.__dict__, "frame_file": "/x/frame_1400.lammpstrj"})
        lmp = us.lammps_pull_input(framed, restart_file="eq.restart", steps=20000, write_every=500,
                                   temperature_K=T, pressure_bar=25000)
        self.assertIn("read_dump       /x/frame_1400.lammpstrj 1400 x y z vx vy vz ix iy iz box yes replace yes", lmp)
        self.assertIn("fix             umbrella all plumed plumedfile plumed_pull.dat outfile plumed_pull.log", lmp)
        self.assertIn("iso ${my_pressure} ${my_pressure} ${p_damp}", lmp)
        self.assertTrue(lmp.rstrip().splitlines()[-1].startswith("run"))
        self.assertIn('"write_data ${snapshot_dir}/pull_${snap_step}.data"', lmp)

        # A pull can also start from a data file of the target's own frame (no frame_file needed).
        from_data = us.lammps_pull_input(target, data_file="start.data", steps=20000, write_every=500,
                                         temperature_K=T, pressure_bar=25000, dump_every=100)
        self.assertIn("read_data       start.data", from_data)
        self.assertNotIn("read_restart", from_data)
        self.assertNotIn("read_dump", from_data)
        self.assertIn("dump            frames all custom 100 pull.lammpstrj id type element x y z", from_data)
        self.assertNotIn("pull.lammpstrj", lmp)
        self.assertTrue(from_data.rstrip().splitlines()[-1].startswith("run"))
        window_text = us.lammps_window_input(data_file="s.data", steps=10, temperature_K=T, pressure_bar=1)
        for text in (lmp, from_data, window_text):      # LAMMPS stops if fix npt is defined before fix plumed
            self.assertLess(text.index("umbrella all plumed"), text.index("integrate_npt all npt"))
        for starts in ({}, dict(restart_file="a", data_file="b")):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                us.lammps_pull_input(framed, steps=10, write_every=1, temperature_K=T, pressure_bar=1, **starts)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "target.json"
            framed.to_json(path)
            self.assertEqual(us.UmbrellaTarget.from_json(path), framed)
            colvar = {"time": np.arange(0, 10.5, 0.5), "xi": np.linspace(3.0, 1.6, 21),
                      "d1": np.linspace(3.0, 1.6, 21), "d2": np.linspace(3.0, 1.6, 21)}
            windows = us.windows_1d(3.0, 1.6, 0.35, temperature_K=T)
            starts = us.assign_window_starts(colvar, windows, snapshot_steps=range(0, 20001, 1000),
                                             timestep_ps=0.0005)
            self.assertEqual([s["step"] for s in starts], [0, 5000, 10000, 15000, 20000])
            summary = us.write_window_inputs(framed, windows, starts, Path(tmp) / "snapshots", Path(tmp) / "windows",
                                             steps=40000, temperature_K=T, pressure_bar=25000)
            self.assertEqual(len(summary), 5)
            window_input = (Path(tmp) / "windows/window_002/in.window").read_text()
            self.assertIn("pull_10000.data", window_input)
            self.assertTrue(window_input.rstrip().splitlines()[-1].startswith("run"))
            self.assertIn("AT=2.3", (Path(tmp) / "windows/window_002/plumed.dat").read_text())
            again, read_back, _ = us.read_windows(Path(tmp) / "windows/windows.json")
            self.assertEqual(again, framed)
            self.assertEqual(read_back, windows)


class ReweightingTests(unittest.TestCase):
    def test_read_colvar_uses_last_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "COLVAR"
            path.write_text("#! FIELDS time xi\n0 9\n#! FIELDS time xi d1 d2\n#! SET min_phi -pi\n"
                            "0.0 3.0 2.9 3.1\n0.5 2.9 2.8 3.0\n")
            colvar = rw.read_colvar(path)
            self.assertEqual(sorted(colvar), ["d1", "d2", "time", "xi"])
            assert_allclose(colvar["d2"], [3.1, 3.0])
            window = us.Window("pair", (3.0, 3.0), (1.0, 1.0))
            assert_allclose(rw.window_samples(colvar, window, discard_ps=0.25), [[2.8, 3.0]])

    def test_wham_recovers_a_known_1d_profile_and_barrier(self):
        rng = np.random.default_rng(7)
        grid = np.linspace(1.3, 3.6, 2301)
        free = double_well(grid)
        windows = us.windows_1d(3.5, 1.4, 0.1, temperature_K=T)
        samples = exact_samples(free, grid, windows, 4000, rng)
        edges = np.linspace(1.35, 3.55, 45)
        fit = rw.wham(samples, windows, T, edges)
        centers = fit["centers"]
        # What a histogram estimates: the free energy averaged over each bin (Boltzmann-weighted).
        fine = np.linspace(edges[0], edges[-1], 200 * (len(edges) - 1) + 1)
        truth = np.array([-KT * np.log(np.mean(np.exp(-double_well(fine[(fine >= a) & (fine < b)]) / KT)))
                          for a, b in zip(edges[:-1], edges[1:])])
        truth -= truth.min()
        _, profile = rw.free_energy_profile(fit["samples"], fit["log_weights"], edges, T)
        for estimate, tolerance in ((fit["free_energy_eV"], 0.02), (profile, 0.01)):   # binned, then per-sample
            ok = np.isfinite(estimate)
            self.assertGreater(ok.mean(), 0.95)
            error = (estimate - truth)[ok]
            self.assertLess(np.max(np.abs(error - error.mean())), tolerance)
        estimate = profile
        found = rw.barrier_1d(centers, estimate, reactant_range=(2.8, 3.5), product_range=(1.4, 1.9))
        exact = rw.barrier_1d(centers, truth, reactant_range=(2.8, 3.5), product_range=(1.4, 1.9))
        self.assertAlmostEqual(found["barrier_eV"], exact["barrier_eV"], delta=0.02)
        self.assertAlmostEqual(found["transition_state"], exact["transition_state"], delta=0.06)
        self.assertLess(found["reaction_eV"], 0)
        self.assertGreater(rw.tst_rate(0.5, T), rw.tst_rate(0.6, T))

    def test_wham_2d_and_projection_onto_the_mean_distance(self):
        rng = np.random.default_rng(11)
        axis = np.linspace(1.4, 3.6, 221)
        d1, d2 = np.meshgrid(axis, axis, indexing="ij")
        # Asynchronous saddle: the cheaper route forms one bond before the other.
        free = double_well(0.5 * (d1 + d2)) + 0.3 * np.exp(-((d1 - d2) / 0.4) ** 2) * np.exp(-((0.5 * (d1 + d2) - 2.3) / 0.3) ** 2)
        grid = np.stack([d1, d2], axis=-1)
        windows = us.windows_2d(1.5, 3.5, 0.25, temperature_K=T)
        samples = exact_samples(free, grid, windows, 800, rng)
        edges = (np.linspace(1.45, 3.55, 22), np.linspace(1.45, 3.55, 22))
        fit = rw.wham(samples, windows, T, edges)
        estimate = fit["free_energy_eV"]
        c1, c2 = fit["centers"]
        g1, g2 = np.meshgrid(c1, c2, indexing="ij")
        truth = double_well(0.5 * (g1 + g2)) + 0.3 * np.exp(-((g1 - g2) / 0.4) ** 2) * np.exp(-((0.5 * (g1 + g2) - 2.3) / 0.3) ** 2)
        truth -= truth.min()
        low = np.isfinite(estimate) & (truth < 0.5)
        diff = (estimate - truth)[low]
        self.assertLess(np.max(np.abs(diff - diff.mean())), 0.05)
        # The same weights give the profile along xi, a coordinate that was not restrained.
        xi = fit["samples"].mean(axis=1)
        centers, profile = rw.free_energy_profile(xi, fit["log_weights"], np.linspace(1.5, 3.5, 21), T)
        self.assertTrue(np.isfinite(profile).all())

    def test_mbar_matches_wham(self):
        rng = np.random.default_rng(3)
        grid = np.linspace(1.3, 3.6, 2301)
        windows = us.windows_1d(3.5, 1.4, 0.15, temperature_K=T)
        samples = exact_samples(double_well(grid), grid, windows, 1500, rng)
        edges = np.linspace(1.35, 3.55, 30)
        w = rw.wham(samples, windows, T, edges)
        _, fw = rw.free_energy_profile(w["samples"], w["log_weights"], edges, T)
        fits = {"scipy": rw.mbar(samples, windows, T, solver="scipy")}
        try:
            import pymbar  # noqa: F401
            fits["pymbar"] = rw.mbar(samples, windows, T, solver="pymbar")
            assert_allclose(fits["scipy"]["f"], fits["pymbar"]["f"], atol=1e-4)
        except ImportError:
            with self.assertRaises(ImportError):
                rw.mbar(samples, windows, T, solver="pymbar")
        for m in fits.values():
            assert_allclose(m["f"], w["f"], atol=0.15)
            _, fm = rw.free_energy_profile(m["samples"], m["log_weights"], edges, T)
            ok = np.isfinite(fw) & np.isfinite(fm)
            self.assertLess(np.max(np.abs(fw[ok] - fm[ok])), 0.01)

    def test_mixed_windows_recover_the_cost_of_asymmetry(self):
        """xi-only windows plus asymmetry ("skew") windows, combined by MBAR from (d1, d2) samples."""
        rng = np.random.default_rng(12)
        axis = np.linspace(1.3, 3.7, 481)
        d1, d2 = np.meshgrid(axis, axis, indexing="ij")
        free = lambda xi, dl: double_well(xi) + 0.25 * dl ** 2 + 0.05 * dl
        surface = free((d1 + d2) / 2, d1 - d2)
        flat = np.column_stack([d1.ravel(), d2.ravel()])
        windows = [us.Window("mean", (c,), (20.0,)) for c in np.arange(3.3, 1.55, -0.1)]
        windows += [us.Window("skew", (2.3, c), (20.0, 1.5)) for c in (-0.9, -0.6, 0.6, 0.9)]
        samples = []
        for w in windows:
            e = surface.ravel() + w.bias(flat)
            p = np.exp(-(e - e.min()) / KT)
            samples.append(flat[rng.choice(len(flat), 1500, p=p / p.sum())] + rng.uniform(-0.0025, 0.0025, (1500, 2)))
        fit = rw.mbar(samples, windows, T, solver="scipy")
        xi, dl = fit["samples"].mean(axis=1), fit["samples"][:, 0] - fit["samples"][:, 1]
        near = np.abs(xi - 2.3) < 0.05
        centers, cost = rw.free_energy_profile(dl[near], fit["log_weights"][near], np.linspace(-1.05, 1.05, 15), T)
        truth = 0.25 * centers ** 2 + 0.05 * centers
        error = cost - truth
        self.assertLess(np.max(np.abs(error - error.mean())), 0.02)
        with self.assertRaisesRegex(ValueError, "distances=True"):
            rw.mbar([samples[0].mean(axis=1)] + samples[1:], windows, T, solver="scipy")

    def test_asymmetry_window_bias_and_inputs(self):
        w = us.Window("skew", (2.2, 0.6), (50.0, 1.5))
        assert_allclose(w.bias([[2.5, 1.9], [2.4, 2.0]]), [0.0, 0.5 * 1.5 * 0.2 ** 2], atol=1e-12)
        assert_allclose(us.Window("mean", (2.0,), (10.0,)).bias([[2.5, 1.9]]), us.Window("mean", (2.0,), (10.0,)).bias([2.2]))
        target = us.UmbrellaTarget("anthracene_ma", 0, 1, 0, 0, 0.0, ((1, 2), (3, 4)), (3.0, 3.0))
        text = us.plumed_input(target, w, steer_from=(2.2, 0.05), steer_steps=4000)
        self.assertIn("dl: COMBINE ARG=d1,d2 COEFFICIENTS=1,-1 PERIODIC=NO", text)
        self.assertIn("restraint: MOVINGRESTRAINT ARG=xi,dl STEP0=0 AT0=2.2,0.05 KAPPA0=50,1.5 STEP1=4000 AT1=2.2,0.6 "
                      "KAPPA1=50,1.5", text)
        self.assertIn("restraint.bias", text)
        self.assertIn("RESTRAINT ARG=xi,dl AT=2.2,0.6 KAPPA=50,1.5", us.plumed_input(target, w))
        with self.assertRaisesRegex(ValueError, "both"):
            us.plumed_input(target, w, steer_from=(2.2, 0.05))
        lmp = us.lammps_window_input(data_file="s.data", steps=100, temperature_K=T, pressure_bar=1, dump_every=50,
                                     elements=("C", "H", "O"), final_data="end.data")
        self.assertIn("dump_modify     frames element C H O sort id", lmp)
        self.assertEqual(lmp.rstrip().splitlines()[-1].split(None, 1), ["run", '${window_steps} every ${window_steps} "write_data end.data"'])
        colvar = {"time": np.array([0.0, 1.0]), "xi": np.array([2.2, 2.2]), "d1": np.array([2.2, 2.5]), "d2": np.array([2.2, 1.9])}
        self.assertEqual(us.assign_window_starts(colvar, [w], [0, 2000], timestep_ps=0.0005)[0]["step"], 2000)
        assert_allclose(rw.window_samples(colvar, us.Window("mean", (2.0,), (1.0,)), distances=True), [[2.2, 2.2], [2.5, 1.9]])

    def test_block_bootstrap_spread_and_validation(self):
        rng = np.random.default_rng(5)
        grid = np.linspace(1.3, 3.6, 2301)
        windows = us.windows_1d(3.5, 1.4, 0.15, temperature_K=T)
        samples = exact_samples(double_well(grid), grid, windows, 600, rng)
        edges = np.linspace(1.35, 3.55, 30)
        centers, profiles = rw.block_bootstrap(samples, windows, T, edges, blocks=6, resamples=8)
        self.assertEqual(profiles.shape, (8, len(centers)))
        spread = np.nanstd(profiles, axis=0)
        self.assertTrue(np.nanmax(spread) > 0)
        self.assertLess(np.nanmedian(spread), 0.05)
        with self.assertRaises(ValueError):
            rw.wham(samples[:-1], windows, T, edges)
        with self.assertRaises(ValueError):
            rw.wham(samples, windows, T, np.linspace(5, 6, 4))     # no samples inside the edges


if __name__ == "__main__":
    unittest.main()
