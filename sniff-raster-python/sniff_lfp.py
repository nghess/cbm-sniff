"""A stretch of one session: the sniff signal with its detected peaks and troughs, above the OB and CA1 LFP.

    from sniff_lfp import load_session, clean_windows, figure
    s = load_session('9005', 'x3')
    w = clean_windows(s, dur_s=2)                 # ranked by sniff quality only, never by the LFP
    figure(s, w.start_ms.iloc[0], 2)

Everything is on the 1 ms spike clock (sample i at i ms):
  - sniff: preprocessed/<mouse>/<session>/sniff.npy averaged to 1 kHz, not smoothed, z-scored over the plotted stretch
  - LFP: <region>_lfp.npy in uV, one channel per region (pick_channel), LFP_BAND band-pass (zero-phase); the
    headstage high-pass's phase lead is removed on load (cbmcore.lfp, phase only; decided Dec 7, 2026), so phases line up with spike and sniff times
  - marks: sniff_params.npy of output/sniff_py, kept sniffs only (inhalation onset = thermistor maximum, exhalation
    onset = minimum), ms on the spike clock
Only stretches wholly in the search epoch are offered by clean_windows.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cbmcore import lfp as cbm_lfp, paths
from scipy.signal import butter, sosfiltfilt, welch

sys.path.insert(0, 'D:/code/cbm-qc')          # qc.sniff_quality, qc.text
from qc import sniff_quality as quality       # noqa: E402
from qc.text import SNIFF_RATE, session_label  # noqa: E402

import slides                                 # noqa: E402
from make_hc_lfp import GAIN                  # noqa: E402  (uV per ADC unit)
from spatial_info import SearchFrames         # noqa: E402

EXPERIMENT = 'cbm-odor'
SNIFF_PY = paths.DATA_ROOT / EXPERIMENT / paths.OUTPUT / 'sniff_py'
LFP_BAND = (1, 100)
THETA_BAND, DELTA_BAND = (6, 10), (1, 4)
MIN_CHANNEL_R = 0.8                           # of a region's channel with the region's median
REGION_COLORS = {'ob': '#737373', 'hc': '#8172B3'}      # as cbm-classify and cbm-direction
REGION_NAMES = {'ob': 'OB LFP', 'hc': 'CA1 LFP'}
PEAK_COLOR, TROUGH_COLOR = '#C44E52', '#4C72B0'


def _band(x, lo_hi, order=3):
    return sosfiltfilt(butter(order, lo_hi, 'bandpass', fs=1000, output='sos'), x, axis=-1)


def pick_channel(lfp, region, lo, hi):
    """One channel per region, from the behavior (lo to hi ms). ob: the channel most like the region's median. hc: the one
    with the most theta relative to delta, as cbm-qc's theta_reference. Channels that don't follow the median
    (correlation under MIN_CHANNEL_R) are left out first. Neither looks at the sniffs."""
    seg = np.asarray(lfp[:, lo:hi], dtype=np.float32)
    med = np.median(seg, axis=0)
    r = np.array([np.corrcoef(c, med)[0, 1] if c.std() > 0 else 0.0 for c in seg])
    ok = np.flatnonzero(r >= MIN_CHANNEL_R)
    if len(ok) == 0:
        ok = np.arange(len(r))
    if region == 'ob':
        return int(ok[np.argmax(r[ok])])
    f, p = welch(seg[ok].astype(float), 1000, nperseg=4096, axis=-1)
    power = lambda b: p[:, (f >= b[0]) & (f <= b[1])].mean(1)
    return int(ok[np.argmax(power(THETA_BAND) / power(DELTA_BAND))])


def load_session(mouse, session, channels=None):
    """dict of one session: sniff (1 kHz), lfp {region: uV}, channel {region: int}, peaks and troughs (ms, kept sniffs),
    bad_ms (rejected inhalations), span (behavior, ms), sess. channels: {region: channel} overrides pick_channel."""
    sess = paths.Session(EXPERIMENT, mouse, session)
    x, _ = quality.load_signal(sess)
    lo, hi = quality.behavior_span(sess, len(x))
    p = np.load(SNIFF_PY / mouse / session / 'sniff_params.npy')
    good = p[p[:, 2] > 0]
    out = dict(sess=sess, sniff=x, span=(lo, hi), lfp={}, channel={},
               peaks=good[:, 0].astype(int), troughs=good[:, 2].astype(int),
               bad_ms=p[p[:, 2] <= 0, 0])
    for region in ('ob', 'hc'):
        lfp = np.load(sess.preprocessed_dir / f'{region}_lfp.npy', mmap_mode='r')
        ch = (channels or {}).get(region)
        if ch is None:
            ch = pick_channel(lfp, region, lo, min(hi, lfp.shape[1]))
        out['channel'][region] = ch
        out['lfp'][region] = _band(cbm_lfp.corrected(sess, lfp[ch]) * GAIN, LFP_BAND)
    return out


def clean_windows(s, dur_s=2.0, step_s=0.5, n_min=8, z_max=5):
    """Candidate windows (start_ms, n_sniffs, rate, snr, shape_r, prominence, rate_lo, rate_hi, score), best first. One
    qualifies if it is wholly search epoch, has at least n_min sniffs, holds no rejected, implausible or clipped sniff,
    cbm-sniff's sniffs and quality's agree in number, and neither LFP passes z_max robust SD (a movement artifact; not a
    sniff-LFP criterion). Ranked by sniff quality alone: the mean of the window's ranks in snr (10th percentile of its
    sniffs), shape_r (median) and the mean prominence of its least prominent quarter."""
    sniffs, cand, _ = quality.sniff_table(s['sess'])
    w = int(dur_s * 1000)
    lo, hi = s['span']
    starts = np.arange(lo, hi - w, int(step_s * 1000))
    starts = starts[SearchFrames(s['sess'].mouse, s['sess'].session).mask(starts, starts + w)]
    artifact = {r: np.abs(v) > z_max * 1.4826 * np.median(np.abs(v)) for r, v in s['lfp'].items()}
    on = sniffs['start_ms'].to_numpy()
    cand_ms, cand_p = cand['ms'].to_numpy(), cand['prominence'].to_numpy()
    rows = []
    for a in starts:
        b = a + w
        i, j = np.searchsorted(on, [a, b])
        if j - i < n_min or any(v[a:b].any() for v in artifact.values()) or np.any((s['bad_ms'] >= a) & (s['bad_ms'] <= b)):
            continue
        d = sniffs.iloc[i:j]
        n_kept = int(np.sum((s['peaks'] >= a) & (s['peaks'] < b)))
        if not d['plausible'].all() or abs(n_kept - len(d)) > 0:
            continue
        prom = np.sort(cand_p[(cand_ms >= a) & (cand_ms < b) & (cand_p >= quality.PROM)])
        rows.append(dict(start_ms=int(a), n_sniffs=n_kept, rate=n_kept / dur_s, snr=d['snr'].quantile(0.1),
                         shape_r=d['shape_r'].median(), prominence=prom[:max(1, len(prom) // 4)].mean(),
                         rate_lo=d['rate'].min(), rate_hi=d['rate'].max()))
    t = pd.DataFrame(rows)
    if len(t):
        t['score'] = t[['snr', 'shape_r', 'prominence']].rank(pct=True).mean(axis=1)
        t = t.sort_values('score', ascending=False).reset_index(drop=True)
    return t


def _scale_bar(ax, uv, label, x=1.012):
    """A vertical bar `uv` tall (data units) just outside the right edge, centered on the axis."""
    mid = np.mean(ax.get_ylim())
    tr = ax.get_yaxis_transform()
    ax.plot([x, x], [mid - uv / 2, mid + uv / 2], transform=tr, color=slides.INK, lw=2.5, clip_on=False, solid_capstyle='butt')
    ax.text(x + 0.008, mid, label, transform=tr, ha='left', va='center', fontsize=13)


def _round_bar(ptp):
    """A 1-2-5 number near a third of ptp."""
    v = ptp / 3
    e = 10 ** np.floor(np.log10(v))
    return float(max((m * e for m in (1, 2, 5) if m * e <= v)))


def figure(s, start_ms, dur_s=2.0, name=None, title=None, key_extra='', onset_lines=True):
    """Slide: sniff with its peaks and troughs, OB LFP, CA1 LFP, on one time axis. Saved to output/slides/."""
    a, b = int(start_ms), int(start_ms + dur_s * 1000)
    t = (np.arange(a, b) - a) / 1000
    z = s['sniff'][a:b]
    z = (z - z.mean()) / z.std()
    pk, tr = (m[(m >= a) & (m < b)] - a for m in (s['peaks'], s['troughs']))
    fig, axes = slides.figure(3, 1, sharex=True, hspace=0.1, right=0.9, left=0.08, top=0.84, bottom=0.2,
                              gridspec_kw=dict(height_ratios=[1.2, 1, 1]))
    if onset_lines:
        for ax in axes:
            for p in pk:
                ax.axvline(p / 1000, color=slides.GRID, lw=1.2, zorder=0)
    ax = axes[0]
    ax.plot(t, z, color=slides.INK, lw=1.8)
    gap = 0.07 * np.ptp(z)                                  # marks sit just off the trace, so they don't hide it
    ax.plot(pk / 1000, z[pk] + gap, 'v', ms=10, color=PEAK_COLOR, mec=slides.PAPER, mew=1, label='Peak: inhalation onset',
            clip_on=False, zorder=3)
    ax.plot(tr / 1000, z[tr] - gap, '^', ms=10, color=TROUGH_COLOR, mec=slides.PAPER, mew=1, label='Trough: exhalation onset',
            clip_on=False, zorder=3)
    ax.set_ylabel('Sniff', color=slides.INK, fontweight='bold')
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.legend(loc='lower right', ncol=2, bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2, handletextpad=0.2, columnspacing=1.4)
    for ax, region in zip(axes[1:], ('ob', 'hc')):
        v = s['lfp'][region][a:b]
        ax.plot(t, v, color=REGION_COLORS[region], lw=1.6)
        ax.set_ylabel(REGION_NAMES[region], color=REGION_COLORS[region], fontweight='bold')
        ax.margins(y=0.08)
        bar = _round_bar(np.ptp(v))
        _scale_bar(ax, bar, f'{bar / 1000:g} mV' if bar >= 1000 else f'{bar:g} µV')
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
    for ax in axes:
        ax.yaxis.set_label_coords(-0.02, 0.5)
    for ax in axes[:-1]:
        ax.tick_params(bottom=False)
        ax.spines['bottom'].set_visible(False)
    axes[-1].set(xlim=(0, dur_s), xlabel='Time (s)')
    label = session_label(s['sess'].mouse, s['sess'].session)
    # the rate is of the sniffs in view, as 1 / the median interval between their peaks
    rate = 1000 / np.median(np.diff(pk)) if len(pk) > 2 else np.nan
    name = name or f'sniff_lfp_{label}_{a / 1000:.1f}s'
    key = (f'{label}, {a / 1000:.1f}-{b / 1000:.1f} s, search epoch, about {rate:.1f} {SNIFF_RATE}. Sniff is the thermistor '
           f'(unsmoothed, arbitrary units); marks are cbm-sniff\'s detections. LFP: {LFP_BAND[0]}-{LFP_BAND[1]} Hz, one channel per region (OB ch '
           f'{s["channel"]["ob"]}, CA1 ch {s["channel"]["hc"]}), no referencing. Gray lines are inhalation onsets.{key_extra}')
    slides.finish(fig, title or f'Sniffing and LFP in OB and CA1, {label}', name, key=key)
    return fig
