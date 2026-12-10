"""Score how sniff-locked each cluster is.

For every unit that phy curation did not label noise, in every session with saved sniffs
(sniff_params.mat from the MATLAB detection, else sniff_params.npy from the Python port, the only
one for cbm-vision), this computes:

  - temporal information (Skaggs et al. 1993) between spiking and time since inhalation:
        I = sum_i p_i * (r_i / r) * log2(r_i / r)          [bits/spike]
    and I * r [bits/s], where r_i is the firing rate in latency bin i, p_i the fraction of
    time spent in bin i, and r the mean rate. Latencies use the same window and envelope as
    the sniff rasters and sniff fields: 0-WINDOW_MS after each inhalation, never past the next
    inhalation. Occupancy accounts for short sniffs not reaching long latencies.
  - shuffle correction: in each shuffle, all spikes of a sniff are rotated by the same random
    offset, wrapping within that sniff's envelope. This keeps every sniff's duration, spike count
    and inter-spike intervals (refractoriness, bursts) and removes only the timing relative to
    inhalation. Keeping per-sniff spike counts also removes any apparent locking that comes from
    firing more during fast sniffing. info_corrected = I - mean(I_shuffle),
    info_z = (I - mean) / sd, info_p = fraction of shuffles >= I (floor 1/(n_shuffle+1)).
  - peak latency: time of the peak of the sniff field's max projection across rows (the trace
    above the sniff field plot), from a port of matlab/sniff_fielder16.m.

Only sniffs wholly in the search epoch are scored (spatial_info.SearchFrames).

Sniff and spike times are handled exactly as in matlab/sniff_raster.m, so latencies match the
rasters (and their times are on the spike clock, as make_sniff_params.py).

Outputs:
  - the pooled table, one row per unit (cbm-odor: E:/cbm-odor/output/sniff/sniff_locking.csv, by default
    when --stats is not given);
  - with --stats (Dec 9, 2026), the per-unit table E:/<experiment>/<region>-stats/<mouse>/<session>/
    sniff_locking.csv, keyed by unit_id (the phy cluster id), as cbm-ssi's ssi.csv: unit_id, label
    and the scores below. Bad sessions (EXCLUDE) are left out. Every non-noise unit gets a row,
    flagged common-signal units too: readers drop them (cbmcore.units.dropped_units). Readers check
    n_spikes against the sorting; rerun after re-curating a session.

Columns: n_spikes (whole recording), n_spikes_in_window and n_sniffs (search sniffs scored),
rate_in_window_hz (spikes/sec inside the envelope), info_bits_per_spike, info_bits_per_s,
info_corrected_bits_per_spike, info_corrected_bits_per_s, info_z, info_p,
shuffle_mean_bits_per_spike, shuffle_sd_bits_per_spike, peak_latency_ms, peak_rate_hz.

Usage:
    python sniff_locking.py [--experiment cbm-odor] [--sessions 9000/o2 ...] [--regions ob hc]
                            [--n-shuffle 500] [--bin-ms 5] [--out FILE] [--stats]
"""
import argparse
import glob
import os
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.io
from scipy.ndimage import gaussian_filter

from cbmcore import outputs, paths
from spatial_info import SearchFrames

SNIFF_DIR = 'E:/cbm-odor/output/sniff/'  # <mouse>/<session>/sniff_params.mat
KS_ROOT = 'E:/cbm-odor/'  # phy-curated spikes in <region>-ks/<mouse>/<session>/
OUT_FILE = 'E:/cbm-odor/output/sniff/sniff_locking.csv'
STATS_FILE = 'sniff_locking.csv'  # in <region>-stats/<mouse>/<session>/
STATS_ABOUT = ('sniff_locking.csv: temporal information about the time since inhalation (Skaggs bits/spike, '
               'shuffle-corrected, z and p against 500 within-sniff shuffles), search epoch only, '
               'cbm-sniff sniff-raster-python/sniff_locking.py --stats')
EXCLUDE = {('cbm-odor', '9004', 'x3'): 'ephys stopped at 752 s of 2706 s; hc-ks and ob-ks gone',
           ('cbm-odor', '9003', 'x12'): 'ephys recording stopped at 304 s of a 2739 s session (Dec 1, 2026)',
           ('cbm-vision', '9009', 'v4'): 'cluster_notes.txt: mostly bad session',
           ('cbm-vision', '9009', 'v5'): 'cluster_notes.txt: ob/hc CUs megachopped, probably remove',
           ('cbm-vision', '9009', 'v9'): 'cluster_notes.txt: fully bad session'}
REGIONS = ['ob', 'hc']
FS = 1e3
WINDOW_MS = 250  # same as pmax in sniff_raster.m
BIN_MS = 5
N_SHUFFLE = 500
SEED = 0
# sniff field settings from sniff_raster.m
FIELD_BWIDTH = 2
FIELD_FREQ_EDGES = (2, 13)
FIELD_SIGMA = 6


def sniff_file(experiment, mouse, session):
    """The MATLAB detection's sniff_params.mat, else the Python port's sniff_params.npy (the only one for
    cbm-vision); the same columns (0: inhalation onset ms, 2: 0 for a rejected inhalation)."""
    base = os.path.join(str(paths.DATA_ROOT), experiment, paths.OUTPUT)
    mat = os.path.join(base, 'sniff', mouse, session, 'sniff_params.mat')
    return mat if os.path.exists(mat) else os.path.join(base, 'sniff_py', mouse, session, 'sniff_params.npy')


def sniff_sessions(experiment):
    """['<mouse>/<session>'] of every session with saved sniffs (sniff_file)."""
    base = os.path.join(str(paths.DATA_ROOT), experiment, paths.OUTPUT)
    found = set()
    for sub, name in (('sniff', 'sniff_params.mat'), ('sniff_py', 'sniff_params.npy')):
        for f in glob.glob(os.path.join(base, sub, '*', '*', name)):
            found.add('/'.join(os.path.normpath(f).split(os.sep)[-3:-1]))
    return sorted(found)


def load_sniffs(sniff_file):
    """Good inhalation times and the duration to the next inhalation (ms), as in sniff_raster.m."""
    p = scipy.io.loadmat(sniff_file)['sniff_params'] if str(sniff_file).endswith('.mat') else np.load(sniff_file)
    i_locs = p[:, 0].astype(float)
    b_locs = i_locs.copy()
    b_locs[p[:, 2] == 0] = np.nan  # rejected inhalations
    durs = np.diff(b_locs)
    keep = ~np.isnan(durs)
    return i_locs[:-1][keep], durs[keep]


def assign_spikes(spikes, locs, env):
    """Sniff index and latency of each spike that falls inside a sniff's envelope [0, env)."""
    k = np.searchsorted(locs, spikes, side='right') - 1
    ok = k >= 0
    lat = spikes[ok] - locs[k[ok]]
    inside = lat < env[k[ok]]
    return k[ok][inside], lat[inside]


def occupancy(env, edges):
    """Time (ms) spent in each latency bin, summed over sniffs."""
    return np.clip(env[:, None] - edges[None, :-1], 0, np.diff(edges)[None, :]).sum(0)


def skaggs_info(counts, occ):
    """Skaggs information in bits/spike for spike counts (last axis = bins) and occupancy."""
    counts = np.atleast_2d(counts).astype(float)
    total = counts.sum(-1, keepdims=True)
    p = occ / occ.sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = (counts / occ) / (total / occ.sum())  # rate in bin / mean rate
        terms = np.where(rel > 0, p * rel * np.log2(rel), 0.0)
    info = terms.sum(-1)
    info[total[:, 0] == 0] = np.nan
    return info


def shuffled_info(k, lat, env, edges, occ, n_shuffle, rng, chunk=50):
    """Skaggs info with each sniff's spikes rotated by one random offset within that sniff's envelope."""
    nb = len(edges) - 1
    width = edges[1] - edges[0]
    out = []
    spike_env = env[k]
    for start in range(0, n_shuffle, chunk):
        n = min(chunk, n_shuffle - start)
        offset = rng.random((n, env.size)) * env  # one offset per sniff per shuffle
        rot = np.mod(lat + offset[:, k], spike_env)
        b = np.minimum((rot // width).astype(int), nb - 1) + nb * np.arange(n)[:, None]
        counts = np.bincount(b.ravel(), minlength=n * nb).reshape(n, nb)
        out.append(skaggs_info(counts, occ))
    return np.concatenate(out)


def sniff_field(spikes, locs, durs, window=WINDOW_MS, bwidth=FIELD_BWIDTH, ifbin_edges=FIELD_FREQ_EDGES):
    """Port of matlab/sniff_fielder16.m. Returns (snff, time_axis, freq_axis, fredges, tibins)."""
    tibins = np.arange(0, window + bwidth / 2, bwidth)
    fredges = 2 ** np.linspace(np.log2(ifbin_edges[0]), np.log2(ifbin_edges[1]), len(tibins))
    insfs = FS / durs
    insfs = np.where(insfs > fredges[-1], fredges[-1] - 0.1, insfs)
    insfs = np.where(insfs < fredges[0], fredges[0] + 0.1, insfs)
    k, lat = assign_spikes(spikes, locs, durs)  # latencies in [0, dur) of each sniff
    snff = np.zeros((len(fredges) - 1, len(tibins) - 1))
    for i in range(len(fredges) - 1):
        lineup = (insfs > fredges[i]) & (insfs <= fredges[i + 1])
        n = lineup.sum()
        if n > 10:
            hist = np.histogram(lat[lineup[k]], bins=tibins)[0]
            snff[i] = hist / n / bwidth
    snff = np.flipud(FS * snff)
    snff = gaussian_filter(snff, FIELD_SIGMA, mode='reflect', truncate=2.0)
    snff[np.isnan(snff)] = 0
    return snff, snff.max(0), snff.max(1), fredges[:-1], tibins[:-1]


def score_region(args):
    """Score every non-noise unit of one session/region."""
    experiment, mouse, session, region, n_shuffle, bin_ms = args
    root = os.path.join(str(paths.DATA_ROOT), experiment)
    ks_dir = os.path.join(root, f'{region}-ks', mouse, session)
    info_file = os.path.join(ks_dir, 'cluster_info.tsv')
    if not os.path.exists(info_file):
        return []
    all_locs, all_durs = load_sniffs(sniff_file(experiment, mouse, session))
    spike_times = np.load(os.path.join(ks_dir, 'spike_times.npy')).ravel()
    clusters = np.load(os.path.join(ks_dir, 'spike_clusters.npy')).ravel()
    info = pd.read_csv(info_file, sep='\t')
    info['group'] = info['group'].fillna('')
    units = info[info['group'] != 'noise']

    # as in sniff_raster.m: only sniffs before the last spike (MATLAB's uint64 division rounds)
    last = (int(spike_times[-1]) + 15) // 30
    locs, durs = all_locs[all_locs < last], all_durs[all_locs < last]
    in_search = SearchFrames(mouse, session, data_root=root).mask(locs, locs + np.minimum(durs, WINDOW_MS))
    locs, durs = locs[in_search], durs[in_search]
    env = np.minimum(durs, WINDOW_MS)
    edges = np.arange(0, WINDOW_MS + bin_ms / 2, bin_ms)
    occ = occupancy(env, edges)

    rows = []
    for _, u in units.iterrows():
        cl = int(u['cluster_id'])
        spikes = spike_times[clusters == cl].astype(float) / 30
        k, lat = assign_spikes(spikes, locs, env)
        counts = np.bincount(np.minimum((lat // bin_ms).astype(int), len(edges) - 2), minlength=len(edges) - 1)
        rate = 1e3 * counts.sum() / occ.sum()  # spikes/sec within the envelope
        row = dict(mouse=mouse, session=session, region=region, cluster=cl, group=u['group'],
                   n_spikes=spikes.size, n_spikes_in_window=int(counts.sum()), n_sniffs=locs.size,
                   rate_in_window_hz=rate)
        if counts.sum() > 0:
            i_obs = skaggs_info(counts, occ)[0]
            rng = np.random.default_rng([SEED, zlib.crc32(f'{mouse}/{session}/{region}/{cl}'.encode())])
            i_sh = shuffled_info(k, lat, env, edges, occ, n_shuffle, rng)
            sh_mean, sh_sd = i_sh.mean(), i_sh.std(ddof=1)
            row.update(info_bits_per_spike=i_obs, info_bits_per_s=i_obs * rate,
                       info_corrected_bits_per_spike=i_obs - sh_mean, info_corrected_bits_per_s=(i_obs - sh_mean) * rate,
                       info_z=(i_obs - sh_mean) / sh_sd if sh_sd > 0 else np.nan,
                       info_p=(1 + np.sum(i_sh >= i_obs)) / (n_shuffle + 1),
                       shuffle_mean_bits_per_spike=sh_mean, shuffle_sd_bits_per_spike=sh_sd)
        if locs.size and spikes.size:
            _, time_axis, _, _, tibins = sniff_field(spikes, locs, durs)
            row.update(peak_latency_ms=tibins[np.argmax(time_axis)], peak_rate_hz=time_axis.max())
        rows.append(row)
    return rows


def write_stats(experiment, rows):
    """Write one session/region's rows as <region>-stats/<mouse>/<session>/sniff_locking.csv; returns the path."""
    t = pd.DataFrame(rows)
    mouse, session, region = t['mouse'].iloc[0], t['session'].iloc[0], t['region'].iloc[0]
    t = t.drop(columns=['mouse', 'session', 'region']).rename(columns={'cluster': 'unit_id', 'group': 'label'})
    t = t.sort_values('unit_id')
    f = os.path.join(str(paths.DATA_ROOT), experiment, f'{region}-stats', mouse, session, STATS_FILE)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    tmp = f + '.tmp'
    t.to_csv(tmp, index=False)
    os.replace(tmp, f)  # a stopped run never leaves half a table
    return f


def stats_note(experiment, region):
    """Add this table to the <region>-stats/_about.txt note, keeping what it says of the other tables."""
    d = os.path.join(str(paths.DATA_ROOT), experiment, f'{region}-stats')
    os.makedirs(d, exist_ok=True)
    about = outputs.read_note(d).get('About', '') if os.path.exists(os.path.join(d, '_about.txt')) else ''
    if STATS_FILE not in about:
        about = (about.rstrip(')') + '; ' + STATS_ABOUT + ')') if about.endswith(')') else (about + '; ' if about else '') + STATS_ABOUT
    outputs.write_note(d, about=about, made_by=os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--experiment', default='cbm-odor')
    ap.add_argument('--sessions', nargs='*', help='only these <mouse>/<session> or <mouse>-<session> (default: all saved sessions)')
    ap.add_argument('--regions', nargs='*', default=REGIONS, choices=REGIONS)
    ap.add_argument('--n-shuffle', type=int, default=N_SHUFFLE)
    ap.add_argument('--bin-ms', type=float, default=BIN_MS)
    ap.add_argument('--out', default=None, help=f'the pooled table (default {OUT_FILE} for cbm-odor without --stats)')
    ap.add_argument('--stats', action='store_true',
                    help='write <region>-stats/<mouse>/<session>/sniff_locking.csv (bad sessions left out); '
                         'the pooled table only if --out is given')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    out = args.out if args.out or args.stats else (OUT_FILE if args.experiment == 'cbm-odor' else None)
    if out is None and not args.stats:
        ap.error('give --out or --stats')

    sessions = sniff_sessions(args.experiment)
    if args.sessions:
        want = {s.replace('\\', '/').replace('-', '/').strip('/') for s in args.sessions}
        sessions = [s for s in sessions if s in want]
    if args.stats:
        sessions = [s for s in sessions if (args.experiment, *s.split('/')) not in EXCLUDE]
        for r in args.regions:
            stats_note(args.experiment, r)
    jobs = [(args.experiment, *s.split('/'), r, args.n_shuffle, args.bin_ms) for s in sessions for r in args.regions]
    rows = []
    with Pool(args.workers) as pool:
        for res in pool.imap_unordered(score_region, jobs):
            rows += res
            if args.stats and res:
                print(f'{res[0]["mouse"]}-{res[0]["session"]} {res[0]["region"]}: {len(res)} units -> '
                      f'{write_stats(args.experiment, res)}', flush=True)
    df = pd.DataFrame(rows).sort_values(['mouse', 'session', 'region', 'cluster'])
    if out:
        df.to_csv(out, index=False)
    print(f'{len(df)} units from {len(sessions)} sessions' + (f' -> {out}' if out else ''), flush=True)


if __name__ == '__main__':
    main()
