"""Slide formatting for figures (copied from cbm-direction's cbmdir/slides.py, the latest of the copies that began in
cbm-classify): 16:9 figures in large type, a left-aligned title and a footer key, each saved as a PNG to
cbm-sniff/output/slides/.

    import slides
    slides.use()
    fig, axes = slides.figure(3, 1, sharex=True)
    ...
    slides.finish(fig, 'Slide title', 'file_name', key='What the marks mean.')
"""
from pathlib import Path

import matplotlib.pyplot as plt

INK, MUTED, GRID, PAPER = '#0b0b0b', '#52514e', '#e4e3df', '#ffffff'   # PAPER: pure white, to match the slides
LIGHT = '#bdbcb8'                                     # individual mice / sessions behind a summary line
SLIDE = (13.33, 7.5)                                  # inches: a 16:9 slide
OUT_DIR = Path(__file__).parents[1] / 'output' / 'slides'   # cbm-sniff/output/slides
MARGINS = dict(top=0.83, bottom=0.15, left=0.08, right=0.97)
SNIFF_RATE = 'sniffs/sec'                              # cbm-qc's qc/text.py (the style guide), copied


def session_label(mouse, session):
    """'<mouse>-<session>', e.g. '9005-x3' (cbm-qc's qc/text.py, copied as the style guide asks)."""
    return f'{mouse}-{session}'


STYLE = {
    'figure.facecolor': PAPER, 'axes.facecolor': PAPER, 'savefig.facecolor': PAPER,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED,
    'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK,
    'font.family': 'Arial', 'font.size': 14, 'axes.titlesize': 18, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.labelsize': 15, 'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 14,
    'legend.title_fontsize': 13, 'legend.frameon': False, 'figure.dpi': 80, 'savefig.dpi': 200,
}


def use(folder=None):
    """Apply the slide style to every figure drawn after this, and show figures in notebooks at double
    resolution (at 80 dpi, narrow bars land unevenly on the pixel grid). folder: save the figures to
    cbm-sniff/output/<folder>/ (default output/slides/)."""
    global OUT_DIR
    OUT_DIR = Path(__file__).parents[1] / 'output' / (folder or 'slides')
    plt.rcParams.update(STYLE)
    try:
        from matplotlib_inline.backend_inline import set_matplotlib_formats
        set_matplotlib_formats('retina')
    except Exception:                                  # not in a notebook
        pass


def figure(nrows=1, ncols=1, wspace=0.25, hspace=0.6, squeeze=True, **margins_and_kw):
    """plt.subplots on a slide-sized figure, leaving room at the top and bottom for finish's title and key.
    Margins (top, bottom, left, right; figure fractions) override MARGINS; other keywords go to plt.subplots."""
    margins = {k: margins_and_kw.pop(k) for k in list(margins_and_kw) if k in MARGINS}
    grid = {**MARGINS, **margins, 'wspace': wspace, 'hspace': hspace, **margins_and_kw.pop('gridspec_kw', {})}
    return plt.subplots(nrows, ncols, figsize=SLIDE, squeeze=squeeze, gridspec_kw=grid, **margins_and_kw)


def _wrap(text, width):
    """Break a figure text between words so no line is wider than `width` (pixels)."""
    renderer = text.figure.canvas.get_renderer()
    lines = ['']
    for word in text.get_text().split(' '):
        trial = f'{lines[-1]} {word}' if lines[-1] else word
        text.set_text(trial)
        if lines[-1] and text.get_window_extent(renderer).width > width:
            lines.append(word)
        else:
            lines[-1] = trial
    text.set_text('\n'.join(lines))


def finish(fig, title, name, key=None):
    """Title and footer key, both starting at the left edge of the leftmost panel; then save to
    OUT_DIR/<name>.png and show."""
    left = min(ax.get_position().x0 for ax in fig.axes)
    fig.suptitle(title, x=left, y=0.98, ha='left', va='top', fontsize=24, fontweight='bold')
    if key:
        _wrap(fig.text(left, 0.015, key, ha='left', va='bottom', fontsize=13, color=MUTED), (0.99 - left) * fig.bbox.width)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f'{name}.png')
    plt.show()
