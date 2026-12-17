"""Frames, epochs and the arena grid shared by the sniff-raster scripts (was spatial_info.py until Dec 16, 2026).

- `SearchFrames`: whether stretches of time lie wholly in cbmcore's search epoch (sniff_locking, theta_locking,
  sniff_raster, sniff_lfp, mt_classifier, ob_screening).
- `frame_epochs`: cbmcore's epoch of every events.csv row, in row order (position_locking, flip_state_plots).
- `Session`: one session's tracked nose positions on cluster-viewer's grid (129 px bins over the full 888 x 1968 px frame,
  frames with at least MIN_OCCUPANCY_S), with each epoch's occupancy; `nearest_frame`, `bin_index`, `skaggs_si`
  (sniff_rate_map, flip_state_plots).

Spatial information and SSI per unit are no longer scored here: every project reads cbm-ssi's master tables
(E:/<experiment>/<region>-stats/<mouse>/<session>/ssi.csv and ssi_retrieval.csv) with cbmcore.stats. The script that
wrote output/sniff/spatial_info_{search,retrieval}.csv was retired on Dec 16, 2026 (the user's decision: one script per
task); it is in git history.
"""
import os

import numpy as np
import pandas as pd

from cbmcore import epochs, label_epochs

DATA_ROOT = 'E:/cbm-odor/'  # events/<mouse>/<session>/events.csv, <region>-ks/<mouse>/<session>/
REGIONS = ['ob', 'hc']
SEED = 0
# settings from cluster_viewer/config.py
FS_KHZ = 30.0  # kilosort sample rate (samples/ms)
POSITION_POINT = 'nose'
TIMESTAMP_COLUMN = 'timestamp_ms'
ARENA_X_RANGE_PX = (0, 888)
ARENA_Y_RANGE_PX = (0, 1968)
BIN_SIZE_PX = 129
MIN_OCCUPANCY_S = 0.1
MIN_SPIKES = 250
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


def make_bin_edges(x_range, y_range, bin_size_px):
    """Spatial bin edges tiling the fixed arena extent exactly."""
    def edges_for(lo, hi):
        return np.linspace(lo, hi, max(1, round((hi - lo) / bin_size_px)) + 1)

    return edges_for(*x_range), edges_for(*y_range)


def bin_index(x, y, x_edges, y_edges):
    """Flat bin index of each position (as np.histogram2d bins it), -1 outside the arena."""
    nx, ny = len(x_edges) - 1, len(y_edges) - 1
    ix = np.searchsorted(x_edges, x, side='right') - 1
    iy = np.searchsorted(y_edges, y, side='right') - 1
    ix[x == x_edges[-1]] = nx - 1  # last bin is closed on the right
    iy[y == y_edges[-1]] = ny - 1
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    return np.where(ok, ix * ny + iy, -1)


def nearest_frame(spike_times, frame_ms):
    """Index of the nearest tracked frame for each spike time (ties go right, as in the viewer)."""
    idx = np.clip(np.searchsorted(frame_ms, spike_times), 1, len(frame_ms) - 1)
    left = np.abs(spike_times - frame_ms[idx - 1])
    right = np.abs(spike_times - frame_ms[idx])
    return np.where(left < right, idx - 1, idx)


def skaggs_si(rate_flat, p_i):
    """Skaggs spatial information (bits/spike) of a flattened rate map (NaN = excluded bin)."""
    valid = ~np.isnan(rate_flat)
    denom = p_i[valid].sum()
    if denom == 0:
        return 0.0
    r_mean = np.sum(rate_flat[valid] * p_i[valid]) / denom
    if r_mean == 0:
        return 0.0
    active = valid & (rate_flat > 0)
    ratio = rate_flat[active] / r_mean
    return float(np.sum(p_i[active] * ratio * np.log2(ratio)))


class Session:
    """Position tracking and the shared spatial binning for one session."""

    def __init__(self, events_path):
        x_col, y_col = f'{POSITION_POINT}_x', f'{POSITION_POINT}_y'
        ev = pd.read_csv(events_path, usecols=lambda c: c in {TIMESTAMP_COLUMN, x_col, y_col, *EPOCH_COLUMNS})
        ev = ev.sort_values(TIMESTAMP_COLUMN)
        # epochs come from the full event stream, before untracked frames are dropped
        ev['epoch'] = frame_epochs(ev)
        ev = ev.dropna(subset=[TIMESTAMP_COLUMN, x_col, y_col])
        self.frame_ms = ev[TIMESTAMP_COLUMN].to_numpy(float)
        self.frame_epoch = ev['epoch'].to_numpy()
        x, y = ev[x_col].to_numpy(float), ev[y_col].to_numpy(float)
        x_edges, y_edges = make_bin_edges(ARENA_X_RANGE_PX, ARENA_Y_RANGE_PX, BIN_SIZE_PX)
        self.n_bins = (len(x_edges) - 1) * (len(y_edges) - 1)
        self.frame_bin = bin_index(x, y, x_edges, y_edges)  # -1 for frames outside the arena

        self.frame_s = np.median(np.diff(self.frame_ms[:100])) / 1000.0
        self.occ, self.p_i, self.visited = self.occupancy(self.frame_bin)

        self.epoch_frames, self.epoch_occ = {}, {}
        for name, e in EPOCH_OUTPUTS.items():
            frames = np.flatnonzero(self.frame_epoch == e)
            self.epoch_frames[name] = frames
            self.epoch_occ[name] = self.occupancy(self.frame_bin[frames])

    def occupancy(self, frame_bin):
        """Occupancy (s), p_i and visited mask of a set of frames' spatial bins."""
        occ = np.bincount(frame_bin[frame_bin >= 0], minlength=self.n_bins) * self.frame_s
        p_i = occ / occ.sum() if occ.sum() > 0 else occ
        return occ, p_i, occ >= MIN_OCCUPANCY_S

    def rate_map(self, spike_times):
        """Flat firing-rate map (spikes/sec) of spikes aligned to their nearest frame; NaN in unvisited bins."""
        b = self.frame_bin[nearest_frame(spike_times, self.frame_ms)]
        counts = np.bincount(b[b >= 0], minlength=self.n_bins)
        rate = np.full(self.n_bins, np.nan)
        rate[self.visited] = counts[self.visited] / self.occ[self.visited]
        return rate
