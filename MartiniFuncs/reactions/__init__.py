"""Reactions of MD pairs under their MD environment force, with cmcc-reactions (our fork).

Modules: mapping (map a reference structure such as a TS onto an MD pair's
atoms), force_modified (F_ext of a decomposed pair, the force in the TS
frame, and the reactant/TS re-optimization under it through cmcc's
ForceOptimizer). cmcc-reactions, Psience and McUtils are imported only when
used.
"""
