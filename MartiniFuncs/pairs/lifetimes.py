"""Pair identities and encounter lifetimes from per-frame pair lists (any pair model).

get_pair_lifetime tracks episodes from per-frame pair lists. contact_episodes
does the same from a cache's pair candidates with an enter/leave distance rule,
and environment_cases groups a pair's re-formed contacts by whether its
first-shell surroundings changed (first_shell, shell_overlap).
"""
from dataclasses import dataclass
from itertools import zip_longest
import numpy as np
from MartiniFuncs._checks import integer
from MartiniFuncs.statistics.md import validate_times


def pair_identity(pair):
    """Canonical unordered pair of molecule atom-ID tuples; independent of rows."""
    if len(pair) != 2:
        raise ValueError("A pair must contain two molecule ID collections")
    first, second = (tuple(sorted(group)) for group in pair)
    if (not first or not second or len(set(first)) != len(first)
            or len(set(second)) != len(second) or set(first) & set(second)):
        raise ValueError("Pair molecules need nonempty, distinct, disjoint atom IDs")
    return tuple(sorted((first, second)))


@dataclass(frozen=True)
class PairLifetime:
    pair: tuple
    first_frame: int
    last_frame: int
    first_time_ps: float
    last_time_ps: float
    observed_span_ps: float
    detected_frames: int
    left_censored: bool
    right_censored: bool


def get_pair_lifetime(pairs_by_frame, times_ps, *, max_gap_frames=0, progress=None):
    """Track encounter episodes from per-frame lists of molecule-ID pairs.

    Directly accepts per-frame pair lists from pairs.candidates.select_pairs,
    analyze_run's pairs_by_frame or pairs.assessment.screen_frame.
    Use one fixed selection criterion throughout. Molecule IDs here are atom-ID
    sets, not per-frame candidate numbers. Pair order/atom order is immaterial.

    Default episodes are continuous detections. max_gap_frames bridges that many
    missing samples (intermittent definition). Span = last detection minus first
    detection: a single-sample event has span zero, not a known zero lifetime.
    Entry/exit occur between samples and are not interpolated. Boundary episodes
    are censored with the same gap allowance at both ends: an episode is
    left-censored when its first detection is within max_gap_frames of the first
    supplied frame (it could be bridged to earlier, unseen detections) and
    right-censored when still open at the final frame. Do not average these
    spans as unbiased physical lifetimes.
    The iterable of pair lists is consumed once; trajectory coordinates are not
    retained. Timestamps may be irregular. Returned frame indices are local to
    the supplied trajectory/window. Missing frames are not absent detections.

    observed_span_ps=times_ps[last_frame]-times_ps[first_frame]. Two
    detections at indices i<j remain in one encounter when j-i-1 <=
    max_gap_frames; detected_frames counts observations, not bridged gaps.
    Optional progress reports completed frame counts and the final sorting stage.
    """
    max_gap_frames = integer(max_gap_frames, "max_gap_frames", minimum=0)
    times = np.asarray(times_ps, dtype=float)
    if times.ndim != 1:
        raise ValueError("Timestamps must be one-dimensional")
    validate_times(times, len(times))
    active, result = {}, []

    def finish(key, state, censored):
        start, end, count = state
        result.append(PairLifetime(key, start, end, float(times[start]), float(times[end]),
                                   float(times[end] - times[start]), count, start <= max_gap_frames, censored))

    sentinel = object()
    for index, (pairs, time) in enumerate(zip_longest(pairs_by_frame, times, fillvalue=sentinel)):
        if pairs is sentinel or time is sentinel:
            raise ValueError("One pair list is required for every timestamp")
        current = {pair_identity(pair) for pair in pairs}
        for key in list(active):
            # On a detected frame the gap excludes this frame; on an absent
            # frame it includes it. Close only when the allowed gap is exceeded.
            gap = index - active[key][1] - (1 if key in current else 0)
            if gap > max_gap_frames:
                finish(key, active.pop(key), False)
        for key in sorted(current):
            if key in active:
                active[key][1] = index
                active[key][2] += 1
            else:
                active[key] = [index, index, 1]
        if progress and ((index+1) % max(1, len(times)//20) == 0 or index+1 == len(times)):
            progress(f'Pair lifetimes: {index+1}/{len(times)} frames processed; {len(result)} closed encounters')
    for key, state in active.items():
        finish(key, state, True)
    if progress:
        progress(f'Pair lifetimes: sorting {len(result)} encounters')
    return sorted(result, key=lambda episode: (episode.first_frame, episode.pair))


# ----------------------------------------------------------------------------- contact episodes with hysteresis

@dataclass(frozen=True)
class ContactEpisode:
    """One contact episode of a pair, from the cached candidates.

    first/second are molecule indices (into molecule_atom_ids, the candidate
    convention: first = the pair model's first role). Frame indices are local
    to the supplied times. detected_frames counts frames with the pair within
    the leave distance (bridged gaps excluded).
    """
    first: int
    second: int
    first_frame: int
    last_frame: int
    first_time_ps: float
    last_time_ps: float
    observed_span_ps: float
    detected_frames: int
    left_censored: bool
    right_censored: bool

    @property
    def pair(self):
        return self.first, self.second


def contact_episodes(candidates, times_ps, *, enter, leave=None, max_gap_frames=0, criteria=None, progress=None):
    """Contact episodes from cached pair candidates, with an enter/leave (hysteresis) distance rule.

    candidates is a cache's pair_candidates (offsets, molecules, metrics,
    reactive_radius, model), one frame per entry of times_ps. The distance is
    the screen_distance column. A pair is within reach on a frame where it was
    collected with screen_distance <= leave. Within-reach frames separated by
    at most max_gap_frames missing frames form one run. An episode starts at
    the first frame of a run with screen_distance <= enter and ends at the
    run's last frame; a run that never comes within enter is not a contact.
    leave=None uses leave=enter: a single threshold, the same episodes as
    get_pair_lifetime on select_pairs(PairCriteria(max_screen_distance=enter)).
    A leave larger than enter stops a pair that rattles across one threshold
    from being split into many short episodes.

    leave may not exceed the collected reactive_radius (farther pairs were
    not stored). criteria (the model's PairCriteria), if given, first removes
    rows it rejects, as if those pairs were absent on those frames; its
    max_screen_distance then also limits reach.

    An episode is left-censored when its run starts within max_gap_frames of
    the first frame (contact may have begun before the data), and
    right-censored when its run ends within max_gap_frames of the last frame.
    Returns episodes sorted by (first, second, first_frame).
    """
    from MartiniFuncs.pairs.candidates import candidate_mask, metric_columns

    max_gap_frames = integer(max_gap_frames, "max_gap_frames", minimum=0)
    times = np.asarray(times_ps, dtype=float)
    if times.ndim != 1:
        raise ValueError("Timestamps must be one-dimensional")
    validate_times(times, len(times))
    offsets = np.asarray(candidates["offsets"])
    if len(offsets) != len(times) + 1:
        raise ValueError("candidates must have one frame per timestamp")
    enter = float(enter)
    leave = enter if leave is None else float(leave)
    radius = float(candidates["reactive_radius"])
    if not (np.isfinite(enter) and enter > 0):
        raise ValueError("enter must be finite and positive")
    if not leave >= enter:
        raise ValueError("leave must be at least enter")
    if leave > radius:
        raise ValueError(f"leave must be at most {radius:g} Angstrom, the reactive_radius collected by the analysis")

    distance = np.asarray(candidates["metrics"])[:, metric_columns(candidates).index("screen_distance")]
    molecules = np.asarray(candidates["molecules"])
    keep = (distance <= leave) & candidate_mask(candidates, criteria)
    if np.any(molecules[keep] < 0):
        raise ValueError("Candidates within reach include molecules that are not initial molecules")
    frame = np.repeat(np.arange(len(times)), np.diff(offsets))[keep]
    first, second, distance = molecules[keep, 0].astype(np.int64), molecules[keep, 1].astype(np.int64), distance[keep]
    order = np.lexsort((frame, second, first))
    first, second, frame, distance = first[order], second[order], frame[order], distance[order]
    pair_start = np.flatnonzero(np.r_[True, (first[1:] != first[:-1]) | (second[1:] != second[:-1])])
    pair_stop = np.r_[pair_start[1:], len(frame)]
    last = len(times) - 1
    episodes = []
    for done, (lo, hi) in enumerate(zip(pair_start, pair_stop), 1):
        frames, close = frame[lo:hi], distance[lo:hi] <= enter
        breaks = np.flatnonzero(np.diff(frames) - 1 > max_gap_frames)
        for run_lo, run_hi in zip(np.r_[0, breaks + 1], np.r_[breaks + 1, len(frames)]):
            entered = np.flatnonzero(close[run_lo:run_hi])
            if not len(entered):
                continue
            start, end = run_lo + entered[0], run_hi - 1
            f0, f1 = int(frames[start]), int(frames[end])
            episodes.append(ContactEpisode(
                int(first[lo]), int(second[lo]), f0, f1, float(times[f0]), float(times[f1]),
                float(times[f1] - times[f0]), int(end - start + 1),
                bool(frames[run_lo] <= max_gap_frames), bool(frames[end] >= last - max_gap_frames)))
        if progress and (done % max(1, len(pair_start) // 10) == 0 or done == len(pair_start)):
            progress(f"Contact episodes: {done}/{len(pair_start)} pairs, {len(episodes)} episodes")
    return episodes


def first_shell(com, cell, members, radius):
    """Indices of molecules (other than members) whose COM lies within radius of any member's COM.

    com is one frame's molecular COMs (molecules, 3), e.g. analyze_run's
    wrapped_com_angstrom[frame]; distances use the minimum image in cell (row
    vectors), valid while radius is below half the smallest cell plane spacing.
    A common choice of radius is the first minimum of the COM-COM g(r).
    """
    from MartiniFuncs.structure.periodic import cell_plane_spacings, minimum_image

    com = np.asarray(com, dtype=float)
    members = [int(m) for m in np.atleast_1d(members)]
    if not (np.isfinite(radius) and radius > 0):
        raise ValueError("radius must be finite and positive")
    if radius >= cell_plane_spacings(cell).min() / 2:
        raise ValueError("radius must be below half the smallest cell plane spacing")
    separation = np.linalg.norm(minimum_image(com[None, :, :] - com[members][:, None, :], cell), axis=-1)
    near = (separation < radius).any(axis=0)
    near[members] = False
    return frozenset(np.flatnonzero(near).tolist())


def shell_overlap(shell_a, shell_b):
    """Jaccard overlap |A & B| / |A | B| of two shells (1 = same molecules; two empty shells give 1)."""
    a, b = set(shell_a), set(shell_b)
    return 1.0 if not (a or b) else len(a & b) / len(a | b)


@dataclass(frozen=True)
class EnvironmentCase:
    """Consecutive episodes of one pair whose first-shell environment did not change in between.

    contact_ps sums the episodes' observed spans. shell is the first shell at
    the first episode's start frame; overlap_with_previous is the overlap
    between the previous case's last shell and this case's first shell (None
    for the pair's first case).
    """
    first: int
    second: int
    episodes: tuple
    contact_ps: float
    shell: frozenset
    overlap_with_previous: float | None


def environment_cases(episodes, com_by_frame, cells, *, radius, min_overlap=0.5):
    """Group each pair's consecutive episodes into cases of unchanged surroundings.

    When a pair's contact re-forms, the first shell at the end of the previous
    episode is compared with the first shell at the start of the next one
    (shell_overlap of first_shell). An overlap below min_overlap starts a new
    case; otherwise the episodes belong to the same case. com_by_frame and
    cells are indexed by the episodes' frame indices (e.g. a cache's
    wrapped_com_angstrom and cell_angstrom). Cases are ordered by pair, then time.
    """
    if not 0 <= min_overlap <= 1:
        raise ValueError("min_overlap must lie in [0, 1]")
    by_pair = {}
    for episode in sorted(episodes, key=lambda e: (e.first, e.second, e.first_frame)):
        by_pair.setdefault(episode.pair, []).append(episode)

    def shell_at(frame, pair):
        return first_shell(com_by_frame[frame], cells[frame], pair, radius)

    cases = []
    for pair, group in by_pair.items():
        current, start_shell, overlap = [group[0]], shell_at(group[0].first_frame, pair), None
        for previous, episode in zip(group[:-1], group[1:]):
            before, after = shell_at(previous.last_frame, pair), shell_at(episode.first_frame, pair)
            value = shell_overlap(before, after)
            if value < min_overlap:
                cases.append(EnvironmentCase(*pair, tuple(current), sum(e.observed_span_ps for e in current),
                                             start_shell, overlap))
                current, start_shell, overlap = [], after, value
            current.append(episode)
        cases.append(EnvironmentCase(*pair, tuple(current), sum(e.observed_span_ps for e in current),
                                     start_shell, overlap))
    return cases
