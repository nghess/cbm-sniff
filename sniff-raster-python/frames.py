"""Frames, epochs and units shared by the sniff-raster scripts (was spatial_info.py until Dec 16, 2026).

- `session_units`: a session's units from cbmcore.load_units (good and mua, units flagged as a common signal left out;
  bad sessions give none), with the last spike of the sorting, before which the scripts take sniffs.
- `SearchFrames`: whether stretches of time lie wholly in cbmcore's search epoch (sniff_locking, theta_locking,
  sniff_raster, sniff_lfp, mt_classifier, ob_screening).
- `frame_epochs`: cbmcore's epoch of every events.csv row, in row order (position_locking).

Place maps (occupancy, rate maps, Skaggs SI, nearest frames, the arena grid) come from cbmcore.place.PlaceMaps and
cbmcore.arena (Dec 16, 2026); this module's copies of them (`Session`, `skaggs_si`, `bin_index`, `nearest_frame`,
`make_bin_edges`) were removed that day, and every script loads units through cbmcore.load_units instead of
cluster_info.tsv.

Spatial information and SSI per unit are no longer scored here: every project reads cbm-ssi's master tables
(E:/<experiment>/<region>-stats/<mouse>/<session>/ssi.csv and ssi_retrieval.csv) with cbmcore.stats. The script that
wrote output/sniff/spatial_info_{search,retrieval}.csv was retired on Dec 16, 2026 (the user's decision: one script per
task); it is in git history.
"""
import os

import numpy as np
import pandas as pd

from cbmcore import epochs, label_epochs, load_units, paths

DATA_ROOT = 'E:/cbm-odor/'  # events/<mouse>/<session>/events.csv, <region>-ks/<mouse>/<session>/
TIMESTAMP_COLUMN = 'timestamp_ms'
# epochs, from cbmcore
EPOCH_COLUMNS = list(epochs.COLUMNS)
MAX_FRAME_GAP_MS = 100  # a stretch of time must start and end this close to a frame
EPOCH_OUTPUTS = {'search': epochs.SEARCH, 'retrieval': epochs.RETRIEVAL}


def frame_epochs(ev):
    """cbmcore's epoch of every row of ev, in ev's row order (label_epochs needs Bonsai time order)."""
    ordered = ev.sort_values('bonsai_ts', kind='stable')
    return pd.Series(label_epochs(ordered), index=ordered.index).loc[ev.index].to_numpy()


class SearchFrames:
    """One session's frames, to test whether stretches of time lie wholly in the search epoch."""

    def __init__(self, mouse, session, data_root=DATA_ROOT):
        ev = pd.read_csv(os.path.join(data_root, 'events', str(mouse), session, 'events.csv'),
                         usecols=[TIMESTAMP_COLUMN, *EPOCH_COLUMNS])
        ev['epoch'] = frame_epochs(ev)
        ev = ev.dropna(subset=[TIMESTAMP_COLUMN]).sort_values(TIMESTAMP_COLUMN, kind='stable')
        self.t = ev[TIMESTAMP_COLUMN].to_numpy(float)
        self.n_other = np.r_[0, np.cumsum(ev['epoch'].to_numpy() != epochs.SEARCH)]  # non-search frames before each frame

    def _nearest(self, x):
        i = np.clip(np.searchsorted(self.t, x), 1, len(self.t) - 1)
        return np.where(np.abs(x - self.t[i - 1]) <= np.abs(self.t[i] - x), i - 1, i)

    def mask(self, start_ms, end_ms):
        """Bool per stretch: the frames nearest its start and end, and every frame between them, are search, and both
        ends are within MAX_FRAME_GAP_MS of a frame."""
        start_ms, end_ms = np.asarray(start_ms, float), np.asarray(end_ms, float)
        if start_ms.size == 0:
            return np.zeros(0, bool)
        a, b = self._nearest(start_ms), self._nearest(end_ms)
        near = (np.abs(self.t[a] - start_ms) <= MAX_FRAME_GAP_MS) & (np.abs(self.t[b] - end_ms) <= MAX_FRAME_GAP_MS)
        return near & (self.n_other[b + 1] == self.n_other[a])


def has_units(mouse, session, region, experiment='cbm-odor'):
    """The session has a sorting of the region and is not a bad session (cbmcore.paths.BAD_SESSIONS)."""
    sess = paths.Session(experiment, str(mouse), session)
    return not sess.is_bad and sess.has_units(region)


def session_units(mouse, session, region, experiment='cbm-odor'):
    """(units, spike_ms, last_ms) of one session and region, or None for a bad session (cbmcore.paths.BAD_SESSIONS) or
    one without a sorting. units and spike_ms are cbmcore.load_units's: good and mua units (phy's labels, no
    cluster_info.tsv needed), less the units flagged as a common signal, with spike times in ms. last_ms is the last
    spike of the whole sorting (any cluster): the scripts take only sniffs before it, as sniff_raster.m did (MATLAB's
    uint64 division rounds)."""
    if not has_units(mouse, session, region, experiment):
        return None
    sess = paths.Session(experiment, str(mouse), session)
    units, spike_ms = load_units(sess, region)
    last_ms = (int(np.load(sess.ks_dir(region) / 'spike_times.npy', mmap_mode='r').ravel()[-1]) + 15) // 30
    return units, spike_ms, last_ms
