"""Which reaction screen covered a cache: topology events (current) or the deprecated product-size screen."""
import unittest
import warnings

from MartiniFuncs.workflows.postprocess import cached_reaction_screen


def cache(*, topology=None, legacy=None, events=(), frames=100, bond_scale=1.3):
    configuration = {"on_topology_change": topology, "bond_scale": bond_scale,
                     "reaction_atom_counts": None if legacy is None else list(legacy)}
    result = {"frames_read": frames, "topology_events": list(events) if topology else None,
              "reaction_screen": None if legacy is None else
              {"reactant_atom_counts": list(legacy), "bond_scale": bond_scale, "frames_checked": frames}}
    return result, {"configuration": configuration}


class ReactionScreenTests(unittest.TestCase):
    def check(self, result, manifest, counts=(11, 23), bond_scale=1.3):
        return cached_reaction_screen(result, manifest, reaction_atom_counts=counts, bond_scale=bond_scale)

    def test_topology_screen_is_accepted_without_warning(self):
        for mode in ("record", "truncate"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                self.assertEqual(self.check(*cache(topology=mode)), "topology")

    def test_legacy_screen_is_accepted_with_a_deprecation_warning(self):
        with self.assertWarnsRegex(DeprecationWarning, "deprecated"):
            self.assertEqual(self.check(*cache(legacy=(11, 23))), "legacy")

    def test_topology_preferred_when_both_present(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(self.check(*cache(topology="record", legacy=(11, 23))), "topology")

    def test_rejections(self):
        with self.assertRaisesRegex(ValueError, "lacks a reaction screen"):
            self.check(*cache())
        with self.assertRaisesRegex(ValueError, "lacks a reaction screen"):
            self.check(*cache(legacy=(11, 23)), counts=(5, 6))
        result, manifest = cache(legacy=(11, 23))
        result["reaction_screen"]["frames_checked"] = 50            # did not cover every frame read
        with self.assertRaisesRegex(ValueError, "lacks a reaction screen"):
            self.check(result, manifest)
        with self.assertRaisesRegex(ValueError, "bond_scale"):
            self.check(*cache(topology="record", bond_scale=1.2))
        with self.assertRaisesRegex(ValueError, "1 topology"):
            self.check(*cache(topology="record", events=[{"frame": 42}]))


if __name__ == "__main__":
    unittest.main()
