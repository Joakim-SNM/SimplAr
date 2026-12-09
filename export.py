"""Exports: the data tables (.xlsx / .csv) and the figure-export dialog.

Data export
-----------
One place for what the exports have in common, so they cannot drift apart:

* the CONSTANTS block that opens every export (atmospheric argon, decay
  constants, FC age, J, irradiation time ...);
* the time of each analysis, as days since the irradiation;
* the raw-signal table, written as a second sheet of an .xlsx (and appended as
  a section to a .csv);
* TableSink, a drop-in replacement for ``open(path, 'w')`` around a csv.writer
  that writes either a .csv or a multi-sheet .xlsx.

The raw values come from the mass-spec file through the converter, which stores
them in each step's ``raw`` dict and the run time in ``run_dt`` / ``days_irr``.
Files converted before raw signals were stored have blank cells here.

Figure export
-------------
One dialog, used by every tool that draws a figure: pick which panels go in,
how tall each one is, the page size, the text size, where the legend sits,
panel letters, and whatever extra switches the host tool declares (Ca/K vs
K/Ca, isochron layout, ...).  A live preview shows exactly what will be written
to disk, and a legend can be dragged in it to any place, also outside the plot.

A host wires itself in with three things:

    panels   list of Panel(...)        the stackable panels, top to bottom
    options  list of Option(...)       extra switches, rendered as a form
    render   callable(fig, spec)       draws the whole figure into *fig*

`spec` is a plain dict (see DEFAULT_SPEC) carrying the panel list, the page
size, the scaling factors, the legend mode and the host's own option values,
so a host can read it without importing anything from here.  The dialog
knows nothing about geochronology; the drawing stays in the tool.

Presets are stored in figure_export_presets.json in the user's configuration
folder (data_folders.config_path).  Each figure type keeps its own last-used
layout; the named presets are shared within a tool (PRESET_GROUPS), so one
saved for the stack is also offered for a single sample.
"""
import copy
import csv
import datetime
import io
import json
import math
import os
import re
import sys

from PyQt5.QtCore import Qt, QTimer, QEvent, QRectF
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout,
    QInputDialog, QLabel, QLineEdit, QMessageBox, QProgressDialog, QPushButton,
    QScrollArea, QSpinBox, QVBoxLayout, QWidget, QListWidget,
    QStackedWidget, QFrame, QSizePolicy, QStyle,
)
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib
import matplotlib.lines as _mlines
import matplotlib.text as _mtext

from arar_math import (SIMPLAR_VERSION, simplar_citation, cfg_J, cfg_monitor, monitor_age, calibration_notes, route_text,
                       edited_standards_note)
import data_folders as dfold


def _use_figure_font():
    """One typeface in every figure, on screen and exported: Arial (what
    journals ask for), else Helvetica.  DejaVu Sans, matplotlib's own font,
    follows as fallback for any character that one lacks and stands in where
    neither is installed.  Only one of the two goes before DejaVu Sans, and
    only from a .ttf or .otf file: macOS has Helvetica as a .ttc collection,
    and with it in the list a character missing from Arial (⁶ in ³⁶Ar) was
    looked up there and stopped the drawing with "failed to load glyph"."""
    from matplotlib import font_manager
    files = {}
    for f in font_manager.fontManager.ttflist:
        files.setdefault(f.name, []).append(f.fname.lower())
    first = [n for n in ('Arial', 'Helvetica')
             if any(x.endswith(('.ttf', '.otf')) for x in files.get(n, []))][:1]
    matplotlib.rcParams['font.family'] = first + ['DejaVu Sans']


_use_figure_font()

_SUPERSCRIPT_RUN = re.compile('[⁰¹²³⁴⁵⁶⁷⁸⁹]+')
_SUPERSCRIPT_DIGITS = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹', '0123456789')
_SUBSCRIPT_RUN = re.compile('[₀₁₂₃₄₅₆₇₈₉]+')
_SUBSCRIPT_DIGITS = str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789')
# Spaces Arial lacks, as mathtext spaces (width in em)
_MATH_SPACES = {'\u00a0': ' ', '\u2009': r'$\hspace{0.17}$',
                '\u202f': r'$\hspace{0.17}$', '\u200a': r'$\hspace{0.08}$'}
_FONT_CHARS = {}


def _font_chars(family):
    """The characters the figure font has (cached per family)."""
    if family not in _FONT_CHARS:
        from matplotlib import font_manager
        try:
            path = font_manager.findfont(font_manager.FontProperties(family=family),
                                         fallback_to_default=False)
            _FONT_CHARS[family] = set(font_manager.get_font(path).get_charmap())
        except Exception:
            _FONT_CHARS[family] = None
    return _FONT_CHARS[family]


def superscripts_in_figure_font(fig):
    """Arial has ¹ ² ³ but no ⁰ or ⁴–⁹, so in ⁴⁰Ar and ³⁹Ar those digits would
    come from the fallback font.  Each run of superscript digits is set
    instead as a superscript in the regular text font (mathtext
    \\mathregular), so the whole label stays in Arial.

    The label then is mathtext, and mathtext has no fallback font: a
    character Arial lacks comes out as ¤.  So in the same label subscript
    digits (the ₀ of ⁴⁰Ar/³⁶Ar₀) become \\mathregular subscripts and the
    narrow, thin and hair spaces become mathtext spaces.  A label that would
    still hold a character Arial lacks is left as it was: its superscripts
    then come from the fallback font, as on screen."""
    family = matplotlib.rcParams['font.family'][0]
    if family == 'DejaVu Sans':
        return                      # DejaVu Sans has all of them
    have = _font_chars(family)
    for t in fig.findobj(_mtext.Text):
        s = t.get_text()
        if not s or '$' in s or not _SUPERSCRIPT_RUN.search(s):
            continue
        s = _SUPERSCRIPT_RUN.sub(
            lambda m: r'$\mathregular{^{%s}}$' % m.group().translate(_SUPERSCRIPT_DIGITS), s)
        s = _SUBSCRIPT_RUN.sub(
            lambda m: r'$\mathregular{_{%s}}$' % m.group().translate(_SUBSCRIPT_DIGITS), s)
        for ch, rep in _MATH_SPACES.items():
            s = s.replace(ch, rep)
        plain = re.sub(r'\$[^$]*\$', '', s)
        if have is not None and any(ord(c) not in have for c in plain if c not in '\n\t'):
            continue
        t.set_text(s)


# ===========================================================================
# DATA EXPORT
# ===========================================================================

# ---------------------------------------------------------------------------
# step metadata
# ---------------------------------------------------------------------------

def step_meta(step):
    """The export-only fields of one on-disk or in-memory step dict."""
    days = step.get('days_irr')
    try:
        days = None if days is None else float(days)
        if days is not None and not math.isfinite(days):
            days = None
    except (TypeError, ValueError):
        days = None
    raw = step.get('raw')
    return {'run_dt': str(step.get('run_dt') or ''),
            'days_irr': days,
            'raw': dict(raw) if isinstance(raw, dict) else {}}


def fmt_days(meta):
    d = (meta or {}).get('days_irr')
    return '' if d is None else f'{d:.4f}'


def _parse_dt(s):
    try:
        return datetime.datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None


def irradiation_estimate(metas):
    """Median of (run time - days since irradiation) over the steps: the
    irradiation reference time implied by the decay corrections, as ISO text,
    or '' when the steps carry no times."""
    vals = []
    for m in metas:
        dt = _parse_dt((m or {}).get('run_dt'))
        d = (m or {}).get('days_irr')
        if dt is not None and d is not None:
            vals.append(dt - datetime.timedelta(days=d))
    if not vals:
        return ''
    vals.sort()
    # one value per irradiation: cluster estimates that lie within a day
    clusters, cur = [], [vals[0]]
    for v in vals[1:]:
        if (v - cur[-1]).total_seconds() > 86400:
            clusters.append(cur)
            cur = []
        cur.append(v)
    clusters.append(cur)
    return '; '.join(c[len(c) // 2].strftime('%Y-%m-%d %H:%M') for c in clusters)


# ---------------------------------------------------------------------------
# constants block
# ---------------------------------------------------------------------------

def _g(v, sig=8):
    if v is None or v == '':
        return ''
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return ''
    if f == 0:
        return '0'
    return f'{f:.{sig}g}'


def constants_rows(cfg, constants=None, metas=(), atm=None, extra=(), monitor_note=None):
    """Rows [name, value, note] describing every constant behind the numbers.

    cfg        the effective cfg of the data (λ, FC, J, R standard ...)
    constants  the 'constants' block the converter stored from the mass-spec
               file (atmospheric argon, partial decay constants, correction
               factors); may be empty
    metas      step_meta() dicts, for the irradiation time estimate
    atm        atmospheric 40Ar/36Ar used by the tools when the file has none
    extra      more [name, value, note] rows to append
    monitor_note  what the R values are, for a monitor other than the
               calibration's standard, when they are not converted to it (the
               flux tools report the measured R of the monitor)
    """
    c = constants or {}
    rows = []

    def add(name, value, note=''):
        rows.append([name, value, note])

    # the ratio the ages were actually calculated with: the source file's when
    # it has one, else the tools' own
    _air = c.get('air_40_36') if c.get('air_40_36') not in (None, '') else atm
    if _air not in (None, ''):
        add('Atmospheric 40Ar/36Ar', _g(_air, 8), '')
        if c.get('air_40_36') not in (None, '') and c.get('air_40_36_err') not in (None, ''):
            add('  ± (1σ)', _g(c.get('air_40_36_err')), '')
    if c.get('air_40_38') not in (None, ''):
        add('Atmospheric 40Ar/38Ar', _g(c.get('air_40_38')), '')

    rec = cfg.get('route') or {}
    std = rec.get('standard', 'FCs')
    if rec:
        add('Calibration', route_text(cfg), 'monitor → R values → calibration · λ')
    add(f'{std} age (Ma)' if rec else 'FC age (Ma)', _g(cfg.get('stdAgeMa'), 8),
        f'calibration of {std}' if rec else 'Fish Canyon sanidine (FCs) calibration')
    add('  ± (Ma, 1σ)', _g(cfg.get('stdAgeErrMa'), 6),
        'external' if cfg.get('stdAgeErrType') == 'external' else 'internal')
    for _n in calibration_notes(cfg):
        add('  Note', _n, '')
    _ed = edited_standards_note()
    if _ed:
        add('Standards', _ed, '')
    mon, R_m, s_m = cfg_monitor(cfg)
    if rec and (mon != std or rec.get('steps')):
        add('Flux monitor', mon, monitor_note
            or f'R standard values are on {std}: measured R / R({mon}/{std})')
        add(f'  R({mon}/{std})', _g(R_m, 8), 'product of the steps in the Calibration row')
        try:
            add(f'  {mon} age (Ma)', _g(monitor_age(cfg), 8), 'on this calibration')
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
    elif not rec and mon != 'FCs':
        add('Flux monitor', mon, monitor_note
            or 'R standard values are FCs-equivalent: measured R / R(monitor/FCs)')
        add(f'  R({mon}/FCs)', _g(R_m, 8), f'± {_g(s_m, 4)} (1σ)')
        try:
            add(f'  {mon} age (Ma)', _g(monitor_age(cfg), 8), 'on this calibration')
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
    add('40K decay constant λ (1/yr)', _g(cfg.get('lambdaYr'), 8), 'total (ε + β)')
    add('  ± (1/yr, 1σ)', _g(cfg.get('lambdaErrYr'), 6), '')
    # The partial constants come from the source file (the software that made
    # it). List them only when they add up to the total λ the ages here were
    # calculated with; otherwise they are the source software's own values,
    # play no part in these numbers and would contradict the λ row above.
    if c.get('lam_eps') not in (None, '') and c.get('lam_beta') not in (None, ''):
        try:
            _le, _lb = float(c.get('lam_eps')), float(c.get('lam_beta'))
            _lt = float(cfg.get('lambdaYr'))
            _match = abs(_le + _lb - _lt) <= 1e-3 * _lt
        except (TypeError, ValueError):
            _match = False
        if _match:
            add('  λ ε (1/yr)', _g(_le), '')
            add('  λ β- (1/yr)', _g(_lb), '')
    if c.get('k40_abund') not in (None, ''):
        # fraction of K; the mass-spec file gives it in percent (0.01167)
        _k = float(c.get('k40_abund'))
        add('40K abundance (fraction of K)', _g(_k / 100.0 if _k >= 1e-3 else _k), '')
    if c.get('lam_ar37') not in (None, ''):
        add('37Ar decay constant (1/day)', _g(c.get('lam_ar37')), '')
    if c.get('lam_ar39') not in (None, ''):
        add('39Ar decay constant (1/day)', _g(c.get('lam_ar39')), '')
    if c.get('lam_cl36') not in (None, ''):
        add('36Cl decay constant (1/day)', _g(c.get('lam_cl36')), '')

    est = irradiation_estimate(metas)
    if est:
        add('Irradiation reference time', est,
            'Implied by the 37Ar decay correction of each step (one value per '
            'irradiation); the days below are counted from it')
    for key, name in (('ca_39_37', 'Ca: 39Ar/37Ar'), ('ca_38_37', 'Ca: 38Ar/37Ar'),
                      ('ca_36_37', 'Ca: 36Ar/37Ar'), ('k_38_39', 'K: 38Ar/39Ar'),
                      ('k_40_39', 'K: 40Ar/39Ar'), ('k_37_39', 'K: 37Ar/39Ar'),
                      ('p36cl_38cl', '36Cl/38Cl production ratio')):
        if c.get(key) not in (None, ''):
            add('Interference: ' + name, _g(c.get(key)), '')
            if c.get(key + '_err') not in (None, ''):
                add('  ± (1σ)', _g(c.get(key + '_err')), '')
    if c.get('mdf') not in (None, ''):
        add('Mass discrimination (MDF)', _g(c.get('mdf'), 9),
            '± ' + _g(c.get('mdf_err')) if c.get('mdf_err') not in (None, '') else '')
    _labs = labs_of(metas, c)
    if _labs:
        add('Data source', ' + '.join(LAB_NAMES[x] for x in _labs),
            'Each source has its own "Raw signals" sheet with its own columns and units')
    if 'arcalc' in _labs or c.get('signal_unit'):
        _fu = unit_text(c.get('signal_unit'))
        add('Signal unit (ArArCALC)', ARARCALC_UNIT or _fu or 'not stated',
            ('set manually; the file\'s "Sensitivity Unit" reads mol/' + _fu.replace('V', 'volt')
             if ARARCALC_UNIT and _fu and _fu != ARARCALC_UNIT
             else 'as stated by the ArArCALC file ("Sensitivity Unit")'))
    if 'massspec' in _labs:
        add('Signal unit (Mass Spec)', MASSSPEC_UNIT or 'not stated in file',
            'set manually; the Mass Spec file does not state a unit' if MASSSPEC_UNIT
            else 'the Mass Spec file does not state a unit')
    if c.get('sensitivity') not in (None, ''):
        add('Sensitivity (mol per signal unit)', _g(c.get('sensitivity'), 6), '')
    if c.get('__varies__'):
        _nm = {'lam_eps': 'λ ε', 'lam_beta': 'λ β-', 'k40_abund': '40K abundance',
               'lam_ar37': '37Ar decay constant', 'lam_ar39': '39Ar decay constant'}
        add('Not constant within this irradiation',
            ', '.join(_nm.get(k, str(k)) for k in c['__varies__']),
            'these source-file values differ between aliquots and are left out')
    for r in extra:
        rows.append(list(r))
    return rows


def group_label(constants):
    c = constants or {}
    return str(c.get('irradiation') or c.get('irrad_label') or 'Irradiation')


def constants_groups(entries):
    """Collect (cfg, constants, metas) entries by irradiation.

    entries: iterable of (cfg, constants, metas). Entries of one irradiation
    share one column in the constants box; the metas of that irradiation are
    pooled for its irradiation-time estimate. Returns a list of
    (label, cfg, constants, metas), in order of first appearance.
    """
    out, varies = {}, {}
    for cfg, consts, metas in entries:
        key = group_label(consts)
        if key not in out:
            out[key] = [cfg, dict(consts or {}), list(metas)]
            varies[key] = set()
        else:
            out[key][2].extend(metas)
            for k, v in (consts or {}).items():
                if k not in out[key][1]:
                    out[key][1][k] = v
                elif (not _same(out[key][1][k], v) and isinstance(v, (int, float))
                      and not str(k).startswith('file_') and k not in _DESCRIPTIVE):
                    varies[key].add(k)
    for key, bad in varies.items():
        for k in bad:
            out[key][1].pop(k, None)
        if bad:
            out[key][1]['__varies__'] = sorted(bad)
    return [(k, v[0], v[1], v[2]) for k, v in out.items()]


_DESCRIPTIVE = {'mass_spec_system', 'mass_spec_file_version'}


def _same(a, b):
    try:
        a, b = float(a), float(b)
        return abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-300)
    except (TypeError, ValueError):
        return a == b


def constants_matrix(groups, atm=None):
    """Rows [name, value-per-group..., note] for the constants box.

    Rows are matched by name and, for repeated names ("  ± (1σ)"), by
    occurrence, so every group's values stay on the right line.
    """
    cols = []
    for _l, cfg, consts, metas in groups:
        seen, d = {}, {}
        for name, v, note in constants_rows(cfg, consts, metas, atm=atm):
            n = seen.get(name, 0)
            seen[name] = n + 1
            d[(name, n)] = (v, note)
        cols.append(d)
    keys = []
    for d in cols:
        for k in d:
            if k not in keys:
                keys.append(k)
    out = []
    for k in keys:
        note = next((d[k][1] for d in cols if k in d and d[k][1]), '')
        out.append([k[0]] + [d[k][0] if k in d else '' for d in cols] + [note])
    return out


def write_constants(w, cfg=None, constants=None, metas=(), atm=None, extra=(),
                    title='CONSTANTS', groups=None):
    """Write the constants box to a csv writer, followed by a blank row.

    One value column per irradiation: pass *groups* (from constants_groups),
    or a single cfg / constants / metas for the one-irradiation case.
    """
    if groups is None:
        groups = [(group_label(constants), cfg, constants, list(metas))]
    w.writerow([title])
    w.writerow(['Constant'] + [g[0] for g in groups] + ['Note'])
    for r in constants_matrix(groups, atm=atm):
        w.writerow(r)
    for r in extra:
        w.writerow(list(r))
    w.writerow([])


# ---------------------------------------------------------------------------
# raw-signal tables: one sheet per lab, with that lab's own columns
# ---------------------------------------------------------------------------
#
# The two source formats store the signals differently, so they are not mixed
# in one table:
#
#   ArArCALC   the blank-corrected intercept of every isotope with its
#              uncertainty, in the file's unit or ARARCALC_UNIT (37Ar and 39Ar
#              also decay-corrected; MDF is a separate column, not applied);
#   Mass Spec  the baseline/blank-corrected signal of every isotope with its
#              uncertainty, the discrimination factors and the argon moles.
#              The file states no signal unit.
# 37Ar and 39Ar are decay-corrected in both, so the columns can be divided
# directly (40/39, 40/36, ...); the decay factors stay in the sheet.
#
# Every header carries the unit, or says that none is stated.

_ISO = (36, 37, 38, 39, 40)
LAB_NAMES = {'arcalc': 'ArArCALC', 'massspec': 'Mass Spec', '': 'Unknown source'}

_UNIT_TXT = {'volt': 'V', 'volts': 'V', 'v': 'V', 'fa': 'fA', 'pa': 'pA',
             'na': 'nA', 'a': 'A', 'amp': 'A', 'amps': 'A', 'mol': 'mol',
             'count': 'counts', 'counts': 'counts', 'cps': 'cps'}


# Signal units written in the exports.  Empty means "as the source file
# states": the ArArCALC "Sensitivity Unit" (mol/volt -> V), and none for Mass
# Spec, which does not state one.  Set a unit here (e.g. 'fA') to override it
# for a lab whose files are labelled differently from what they hold.
ARARCALC_UNIT = ''
MASSSPEC_UNIT = ''


def unit_text(u):
    """Display form of a unit string taken from a source file ('volt' -> 'V')."""
    if u in (None, ''):
        return ''
    u = str(u).strip()
    return _UNIT_TXT.get(u.lower(), u)


def detect_lab(raw, constants=None):
    """'arcalc' or 'massspec' for one step's raw dict, '' when not known.

    ArArCALC gives the intercept and the blank of each isotope; the Mass Spec
    file gives not-decay-corrected signals, discrimination/IC factors and
    moles. The constants block is the fallback for bare signals."""
    raw = raw or {}
    ks = set(raw)
    if any(k.endswith(('_bkgd', '_bsln')) for k in ks):
        return 'arcalc'
    if any(k.endswith(('_nd', '_disc', '_ic', '_mol')) for k in ks):
        return 'massspec'
    c = constants or {}
    if c.get('signal_unit') or c.get('age_equation'):
        return 'arcalc'
    if c.get('mass_spec_system') not in (None, '') or c.get('mass_spec_file_version') not in (None, ''):
        return 'massspec'
    return ''


def labs_of(metas, constants=None):
    """Distinct lab keys of a list of step_meta() dicts, in order, ignoring ''."""
    out = []
    for m in metas or []:
        lab = detect_lab((m or {}).get('raw'), constants)
        if lab and lab not in out:
            out.append(lab)
    return out


def _v(raw, key):
    x = raw.get(key)
    return None if x in (None, '') else x


def _arc_signal(r, n, err):
    """ArArCALC signal: intercept minus blank (as the file gives them), and for
    37Ar and 39Ar multiplied by the step's decay factor (taken as exact).
    Blank when the decay factor is missing, so a value is never mislabelled."""
    x = _v(r, f'ar{n}_err' if err else f'ar{n}')
    if x is None or n not in (37, 39):
        return x
    try:
        return float(x) * float(_v(r, f'decay{n}'))
    except (TypeError, ValueError):
        return None


def _arcalc_columns(u):
    """(header, getter, note) for the ArArCALC sheet. u: unit text or ''."""
    U = f'[{u}]' if u else '[unit not stated in file]'
    cols = []
    for n in _ISO:
        dc = n in (37, 39)
        cols += [
            (f'{n}Ar {U}', lambda r, n=n: _arc_signal(r, n, False),
             f'{n}Ar: intercept minus blank' + (', multiplied by the %dAr decay factor' % n if dc else
                                                 ' (no decay correction applies)')),
            (f'{n}Ar ±1σ {U}', lambda r, n=n: _arc_signal(r, n, True),
             'Intercept and blank uncertainties combined in quadrature'
             + ('; scaled by the decay factor' if dc else '')),
        ]
    cols += [
        ('37Ar decay factor', lambda r: _v(r, 'decay37'),
         'Factor that corrects 37Ar for decay since irradiation (dimensionless)'),
        ('39Ar decay factor', lambda r: _v(r, 'decay39'),
         'Factor that corrects 39Ar for decay since irradiation (dimensionless)'),
        ('Mass discrimination (MDF)', lambda r: _v(r, 'mdf'),
         'Mass-discrimination factor of the aliquot (dimensionless). Not applied to the signals above: '
         'ArArCALC applies it to its ratios'),
        (f'Sensitivity [mol per {u}]' if u else 'Sensitivity [mol per signal unit]',
         lambda r: _v(r, 'sens'), 'Moles of argon per unit of signal, as stated in the file'),
    ]
    return cols


def _molratio(r):
    """mol per signal unit implied by the file: 40Ar moles / 40Ar signal."""
    try:
        m, s = float(r.get('ar40_mol')), float(r.get('ar40'))
        if math.isfinite(m) and math.isfinite(s) and s != 0 and m / s > 0:
            return m / s
    except (TypeError, ValueError):
        pass
    return None


def _ic_if_used(r, n):
    v = _v(r, f'ar{n}_ic')
    try:
        return None if v is None or float(v) == 1.0 else v
    except (TypeError, ValueError):
        return v


def _massspec_columns(u=''):
    U = f'[{u}]' if u else '[file units]'
    cols = []
    for n in _ISO:
        # the plain ArN_ column of the mass-spec file is already decay-corrected
        # for 37Ar and 39Ar (it equals ArN_notDecayCor x the decay factor)
        dc = n in (37, 39)
        cols += [(f'{n}Ar {U}', lambda r, n=n: _v(r, f'ar{n}'),
                  f'Ar{n}_: {n}Ar after baseline and blank' + (', decay-corrected' if dc else '')),
                 (f'{n}Ar ±1σ {U}', lambda r, n=n: _v(r, f'ar{n}_err'),
                  'its uncertainty')]
    for n in _ISO:
        cols.append((f'{n}Ar mass-discrimination factor', lambda r, n=n: _v(r, f'ar{n}_disc'),
                     f'Ar{n}_Disc (dimensionless)'))
    for n in _ISO:
        cols.append((f'{n}Ar IC factor', lambda r, n=n: _ic_if_used(r, n),
                     f'Ar{n}_ICFactor (dimensionless); left out when every value is 1'))
    cols += [
        ('39Ar [mol]', lambda r: _v(r, 'ar39_mol'), 'Ar39_Moles'),
        ('40Ar [mol]', lambda r: _v(r, 'ar40_mol'), 'Ar40_Moles'),
        (f'mol per {u or "signal unit"} (40Ar mol ÷ 40Ar signal, approx.)', _molratio,
         'Computed here, not read from the file: what one signal unit is worth in moles, as a check on the unit.'),
        ('37Ar decay factor', lambda r: _v(r, 'decay37'), '37_Decay (dimensionless)'),
        ('39Ar decay factor', lambda r: _v(r, 'decay39'), '39_Decay (dimensionless)'),
    ]
    return cols


def _legacy_columns():
    cols = []
    for n in _ISO:
        cols.append((f'{n}Ar signal', lambda r, n=n: _v(r, f'ar{n}'),
                     f'{n}Ar signal, unit not known'))
    cols += [('37Ar decay factor', lambda r: _v(r, 'decay37'), ''),
             ('39Ar decay factor', lambda r: _v(r, 'decay39'), ''),
             ('Mass discrimination (MDF)', lambda r: _v(r, 'mdf'), ''),
             ('Sensitivity [mol per signal unit]', lambda r: _v(r, 'sens'), '')]
    return cols


ID_HEADERS = ['Sample', 'Step', 'RunID', 'Run date/time', 'Days since irradiation']


def raw_tables(items, include_empty=False):
    """The raw-signal sheets, one per lab (and signal unit).

    items: iterable of (sample title, steps, metas[, constants]) where *steps*
    are the step dicts (label, runID ...), *metas* the matching step_meta()
    dicts and *constants* the sample's constants block (used for the unit the
    ArArCALC file states). Returns a list of dicts
    {sheet, lab, unit, header, rows, notes}; a group's columns that nobody has a
    value for are left out, and sources with no raw signals give no sheet."""
    groups = {}
    order = []
    for it in items:
        title, steps, metas = it[0], it[1], it[2]
        consts = it[3] if len(it) > 3 else None
        c = consts or {}
        for s, m in zip(steps, metas):
            raw = (m or {}).get('raw') or {}
            if not raw and not include_empty:
                continue
            lab = detect_lab(raw, c)
            unit = ((ARARCALC_UNIT or unit_text(c.get('signal_unit'))) if lab == 'arcalc'
                    else MASSSPEC_UNIT if lab == 'massspec' else '')
            key = (lab, unit)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append((title, s, m))
    out = []
    for key in order:
        lab, unit = key
        cols = (_arcalc_columns(unit) if lab == 'arcalc'
                else _massspec_columns(MASSSPEC_UNIT) if lab == 'massspec' else _legacy_columns())
        recs = groups[key]
        used = [c for c in cols
                if include_empty or any(c[1](m.get('raw') or {}) is not None for _t, _s, m in recs)]
        header = ID_HEADERS + [c[0] for c in used]
        rows = []
        for title, s, m in recs:
            rid = s.get('runID') or s.get('run_id') or ''
            row = [title, s.get('label', ''), rid, m.get('run_dt', ''), fmt_days(m)]
            for _h, fn, _n in used:
                v = fn(m.get('raw') or {})
                row.append('' if v is None else _g(v, 9))
            rows.append(row)
        out.append({'lab': lab, 'unit': unit, 'header': header, 'rows': rows,
                    'notes': [(c[0], c[2]) for c in used if c[2]]})
    # sheet names: lab; add the unit when one lab has several
    labs_n = {}
    for g in out:
        labs_n[g['lab']] = labs_n.get(g['lab'], 0) + 1
    for g in out:
        nm = 'Raw signals - ' + LAB_NAMES.get(g['lab'], 'Unknown source')
        if labs_n[g['lab']] > 1 and g['unit']:
            nm += f" ({g['unit']})"
        g['sheet'] = re.sub(r'[\[\]:*?/\\]', '_', nm)[:31]
    return out


# ---------------------------------------------------------------------------
# notes sheet
# ---------------------------------------------------------------------------

RESULTS_NOTE = 'The step table, plateau and isochron results of each sample.'


def notes_rows(raws=None, results_note=None):
    """Rows of the Notes sheet. raws: the raw_tables() groups written;
    results_note: what the Results sheet holds (RESULTS_NOTE when not given)."""
    raws = raws or []
    rows = [
        ['ABOUT THIS FILE'],
        ['Sheet "Results"', results_note or RESULTS_NOTE],
        ['Sheet "Constants"', 'Every constant behind the numbers (atmospheric argon, decay constants, '
                              'FC age, interferences, irradiation time, data source and signal unit).'],
        ['Made with', f'SimplAr {SIMPLAR_VERSION}. Cite as: {simplar_citation()}'],
    ]
    for g in raws:
        rows.append([f'Sheet "{g["sheet"]}"',
                     'The measured argon signals of the steps from ' + LAB_NAMES.get(g['lab'], 'an unknown source')
                     + (f' (unit: {g["unit"]})' if g['unit'] else '')
                     + ', exactly as that source stores them. One row per step; "Sample", "Step" and '
                       '"RunID" match the Results sheet.'])
    rows += [
        [],
        ['CONVENTIONS'],
        ['Days since irradiation', 'Time from the irradiation reference time (see Constants) to the '
                                   'analysis, in days. It is derived from the 37Ar decay correction '
                                   'applied by the source software: days = ln(37Ar decay factor) / λ37. '
                                   'The same value follows from the 39Ar decay factor.'],
        ['Run date/time', 'Date and hour of the analysis as written in the source file '
                          '(lab clock; only differences are meaningful here).'],
    ]
    if raws:
        rows += [
            ['Signal units', 'The unit is in every header of the raw sheets: the one the source file '
                             'states, or the one set for that source (see Constants). No unit '
                             'conversion is made.'],
            ['Signals', 'Every signal column in the raw sheets is blank-corrected (baseline and blank '
                        'subtracted). 37Ar and 39Ar are in addition decay-corrected; 36Ar, '
                        '38Ar and 40Ar need no decay correction. Mass Spec: the file\'s own corrected signals, which '
                        'reproduce the ratio columns of the file. ArArCALC: intercept minus blank, with 37Ar and '
                        '39Ar multiplied by their decay factors. Mass discrimination (MDF) and the interference '
                        '(Ca, K, Cl) corrections are not applied to the ArArCALC signals; ArArCALC applies MDF to '
                        'its ratios and adds a 36Ar collector calibration that its export does not contain, so a '
                        'ratio of these signals is not the same as ArArCALC\'s corrected ratio.'],
        ]
    rows += [
        ['FC age, decay constant', 'Used to calculate the ages when the Age source is R mode. Imported ages '
                                   'were calculated by the source software with its own constants.'],
        ['R standard', 'The monitor 40Ar*/39ArK taken from the source file. Where the ArArCALC export '
                       'gives none (0) it is recomputed from the file\'s J, FC age and decay constant as '
                       '(e^(λt) - 1) / J.'],
        ['Uncertainties', 'Errors in the step table are 1σ unless the heading says otherwise.'],
        ['Empty cell', 'The source file did not contain that value.'],
        [],
    ]
    for g in raws:
        rows.append([f'COLUMNS OF "{g["sheet"]}"'.upper()])
        rows.append(['Column', 'Meaning'])
        for head, note in g['notes']:
            rows.append([head, note])
        rows.append([])
    return rows


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------

_NUM = re.compile(r'^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]\d+)?$')
_SECTIONS = ('CONSTANTS', 'STEP DATA', 'PLATEAU RESULTS', 'ISOCHRON RESULTS',
             'FLUX REGRESSION RESULTS', 'COMBINED PLATEAU RESULTS',
             'STACKED ISOCHRON RESULTS', 'GLS + ML COVARIANCE MATRICES',
             'SAMPLE RESULTS', 'POINT DATA', 'COMBINED RESULT', 'RAW SIGNALS',
             'RECALCULATED AGES', 'COMBINED AGE',
             'ABOUT THIS FILE', 'CONVENTIONS', 'COLUMNS OF', 'MIXTURE')


def _cell(v):
    if isinstance(v, str):
        s = v.strip()
        if s and _NUM.match(s) and not (len(s) > 1 and s[0] == '0' and s[1].isdigit()):
            try:
                f = float(s)
                if math.isfinite(f):
                    return f
            except ValueError:
                pass
    return v


def _write_sheet(ws, rows, bold_font, widths_cap=44):
    prev_title = False
    widths = {}
    for r, row in enumerate(rows, start=1):
        is_title = bool(row) and isinstance(row[0], str) and \
            any(row[0].startswith(t) for t in _SECTIONS)
        for c, v in enumerate(row, start=1):
            cell = ws.cell(row=r, column=c, value=_cell(v))
            if isinstance(v, str) and isinstance(cell.value, float) and '.' in v \
                    and 'e' not in v.lower():
                cell.number_format = '0.' + '0' * len(v.strip().split('.')[1])
            if is_title or prev_title:
                cell.font = bold_font
            n = len(str(v)) if v not in (None, '') else 0
            widths[c] = max(widths.get(c, 8), min(n + 2, widths_cap))
        prev_title = is_title
    for c, wd in widths.items():
        ws.column_dimensions[ws.cell(row=1, column=c).column_letter].width = wd


write_sheet = _write_sheet      # for a tool that writes its own workbook


def split_constants(rows):
    """(constants rows, remaining rows): the CONSTANTS block (title row up to
    its closing blank row) is taken out of the results rows."""
    for i, r in enumerate(rows):
        if r and r[0] == 'CONSTANTS':
            j = i
            while j < len(rows) and any(str(c) != '' for c in rows[j]):
                j += 1
            rest = rows[:i] + rows[j + 1:]
            return rows[i:j], rest
    return [], rows


def write_xlsx(path, results_rows, raws=None, notes=None, constants=None):
    """results_rows: rows of the Results sheet; constants: rows of the
    Constants sheet; raws: raw_tables() groups (one sheet each); notes: rows."""
    from openpyxl import Workbook
    from openpyxl.styles import Font
    bold = Font(bold=True)
    wb = Workbook()
    ws = wb.active
    ws.title = 'Results'
    _write_sheet(ws, results_rows, bold)
    if constants:
        wc = wb.create_sheet('Constants')
        _write_sheet(wc, constants, bold)
    for g in raws or []:
        w2 = wb.create_sheet(g['sheet'])
        _write_sheet(w2, [['RAW SIGNALS - ' + LAB_NAMES.get(g['lab'], 'Unknown source').upper()
                           + (f' [{g["unit"]}]' if g['unit'] else '')], g['header']] + g['rows'], bold)
        w2.freeze_panes = 'F3'
    if notes:
        ws3 = wb.create_sheet('Notes')
        _write_sheet(ws3, notes, bold)
    wb.save(path)


class TableSink:
    """Context manager used where the code had ``open(path, 'w', ...)``.

        sink = TableSink(path)
        with sink as f:
            w = csv.writer(f)
            ...
            sink.set_raw_items(items)   # before leaving the block

    A .xlsx path gets a Results sheet (what was written, without the constants
    block), a Constants sheet, one raw-signal sheet per lab and a Notes sheet;
    any other path is a plain .csv, with the constants first and the raw
    tables appended as sections.
    """

    def __init__(self, path, results_note=None):
        self.path = path
        self.results_note = results_note
        self.is_xlsx = str(path).lower().endswith('.xlsx')
        self.raws = []
        self.raw_missing = False
        self._f = None

    def set_raw_items(self, items):
        # Files saved before the raw signals were stored have nothing to show:
        # leave the sheets out rather than export tables of empty cells.
        self.raws = raw_tables(items)
        self.raw_missing = not self.raws

    def __enter__(self):
        if self.is_xlsx:
            self._f = io.StringIO(newline='')
        else:
            self._f = open(self.path, 'w', newline='', encoding='utf-8-sig')
        return self._f

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is not None:
                return False
            if self.is_xlsx:
                self._f.seek(0)
                rows = list(csv.reader(self._f))
                consts, rows = split_constants(rows)
                _notes = notes_rows(self.raws, self.results_note)
                if self.raw_missing:
                    _notes.append(['No raw-signal sheet',
                                   'The loaded data carry no raw signals: typed or pasted values, '
                                   'or files converted before raw signals were stored in them.'])
                write_xlsx(self.path, rows, self.raws, _notes, consts)
            elif self.raws:
                w = csv.writer(self._f)
                for g in self.raws:
                    w.writerow([])
                    w.writerow(['RAW SIGNALS - ' + LAB_NAMES.get(g['lab'], 'Unknown source').upper()
                                + (f' [{g["unit"]}]' if g['unit'] else '')])
                    w.writerow(g['header'])
                    for r in g['rows']:
                        w.writerow(r)
        finally:
            self._f.close()
        return False


def save_filter():
    return 'Excel workbook (*.xlsx);;CSV (*.csv);;All files (*)'


def ensure_ext(path, selected_filter=''):
    """Add .xlsx / .csv when the dialog returned a name without one."""
    if os.path.splitext(path)[1]:
        return path
    return path + ('.csv' if 'csv' in (selected_filter or '').lower() else '.xlsx')


FLUX_HEADERS = ['J', '±1σ J', 'R standard', '±1σ R standard']


def flux_cells(cfg, j_val=None, j_err=None, show_r=None, r_val=None, r_err=None):
    """[J, ±1σ J, R standard, ±1σ R standard] for one step / sample row.

    j_val / j_err (1σ, absolute) come from the step when it has them, else
    from the cfg: the J its ages are computed with (arar_math.cfg_J, so in
    R-standard mode the J of the R standard at the current calibration, never
    a stored jVal that went stale), else the stored jVal.  R standard is left
    blank in ratio_J mode, where it is unused.
    """
    def _num(v):
        try:
            v = float(v)
            return v if math.isfinite(v) and v > 0 else None
        except (TypeError, ValueError):
            return None
    j = _num(j_val)
    je = _num(j_err)
    if j is None:
        jc, rel = cfg_J(cfg)
        if jc:
            j = jc
            if je is None and rel > 0:
                je = jc * rel
        elif cfg.get('ageFluxMode') != 'ratio_R_FCs':    # R_unk/R_FCs uses no J
            j = _num(cfg.get('jVal'))
    if je is None and j is not None and _num(cfg.get('jErrPct')):
        je = j * float(cfg['jErrPct']) / 100.0
    r = e = None
    if show_r is None:
        show_r = cfg.get('ageFluxMode') != 'ratio_J'
    if _num(r_val) is not None:
        # R given explicitly (the matched disk-flux hole's monitor ratio)
        r, e = _num(r_val), _num(r_err)
    elif show_r:
        r = _num(cfg.get('rStd'))
        pct = _num(cfg.get('rStdErrPct'))
        if r is not None and pct is not None:
            e = pct if cfg.get('rStdErrMode', 'pct') != 'pct' else r * pct / 100.0
    return [_g(j, 8), _g(je, 6), _g(r, 8), _g(e, 6)]


# ===========================================================================
# FIGURE EXPORT
# ===========================================================================


CM = 1.0 / 2.54          # cm → inch
CM_PER_IN = 2.54

LETTER_MODES = [
    ('off',  'None'),
    ('tl',   'Inside, top left'),
    ('tr',   'Inside, top right'),
    ('out',  'Outside, top left'),
]

# Figure designs.  Choosing one in the dialog sets the host's switches that
# declare a value for it (Option(styles=...)), and the dialog draws letters and
# legend boxes in its manner; everything stays adjustable afterwards.
STYLES = [
    ('simplar', 'SimplAr'),
    ('clean',   'Clean (open symbols, no shading)'),
]

# The colour chooser's custom colours: the old default palette, then Okabe &
# Ito's colour-blind-safe colours (Qt fills the custom grid column by column)
CHOOSER_COLOURS = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e',
                   '#17becf', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22',
                   '#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9']


# names shown with the colours in the colour buttons' right-click menu
COLOUR_NAMES = {
    '#0072B2': 'blue', '#D55E00': 'vermillion', '#009E73': 'bluish green',
    '#CC79A7': 'reddish purple', '#E69F00': 'orange', '#56B4E9': 'sky blue',
    '#1f77b4': 'blue', '#d62728': 'red', '#2ca02c': 'green', '#9467bd': 'purple',
    '#ff7f0e': 'orange', '#17becf': 'cyan', '#8c564b': 'brown', '#e377c2': 'pink',
    '#7f7f7f': 'grey', '#bcbd22': 'olive',
}


def choose_colour(parent, current, title='Colour', custom=None):
    """The colour chooser; the chosen colour as '#rrggbb', or None when
    cancelled.  On macOS it is the system's colour panel, whose magnifier
    takes a colour from anywhere on the screen (Qt's own 'Pick Screen Color'
    only sees inside its own window there).  Elsewhere it is Qt's chooser,
    with *custom* (default CHOOSER_COLOURS) as its custom colours."""
    from PyQt5.QtWidgets import QColorDialog
    if sys.platform == 'darwin':
        c = QColorDialog.getColor(QColor(current or '#000000'), parent, title)
    else:
        for k, col in enumerate(custom or CHOOSER_COLOURS):
            QColorDialog.setCustomColor((k % 8) * 2 + k // 8, QColor(col))
        c = QColorDialog.getColor(QColor(current or '#000000'), parent, title,
                                  QColorDialog.DontUseNativeDialog)
    return c.name() if c.isValid() else None


def colour_menu(widget, pos, pick, current='', auto=None):
    """Right-click menu of a colour button: the Okabe & Ito and SimplAr
    colours by their exact codes, a typed code, and Automatic when *auto*
    is given.  pick(colour) receives the choice as '#rrggbb'."""
    from PyQt5.QtGui import QIcon
    from PyQt5.QtWidgets import QMenu

    def swatch(c):
        pm = QPixmap(14, 14)
        pm.fill(QColor(c))
        return QIcon(pm)

    m = QMenu(widget)
    for head, cols in (('Okabe & Ito (colour-blind safe)', CHOOSER_COLOURS[10:]),
                       ('SimplAr colours', CHOOSER_COLOURS[:10])):
        m.addAction(head).setEnabled(False)
        for c in cols:
            a = m.addAction(swatch(c), f'{c.upper()}   {COLOUR_NAMES.get(c, "")}')
            a.triggered.connect(lambda _on=False, c=c: pick(QColor(c).name()))
        m.addSeparator()

    def typed():
        t, ok = QInputDialog.getText(widget, 'Colour code',
                                     'Colour code, e.g. #0072B2:', text=current or '')
        if ok and QColor(t.strip()).isValid():
            pick(QColor(t.strip()).name())
    m.addAction('Type a colour code…', typed)
    if auto is not None:
        m.addAction('Automatic', auto)
    m.exec_(widget.mapToGlobal(pos))


class ColourButton(QPushButton):
    """An Option of kind 'colour'.  A click opens the colour chooser (on
    macOS the system's colour panel); right-click for exact colours, a typed
    code, or Automatic (value '' = the colour the figure would get anyway)."""
    from PyQt5.QtCore import pyqtSignal as _sig
    changed = _sig()

    def __init__(self, title='Colour'):
        super().__init__()
        self._title, self._v = title, ''
        self.clicked.connect(self._choose)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.setToolTip('Click to choose a colour (on a Mac, the magnifier in the\n'
                        'colour panel takes one from anywhere on the screen).\n'
                        'Right-click: the Okabe & Ito and SimplAr colours, a typed\n'
                        'code such as #0072B2, or Automatic.')
        self._show()

    def _menu(self, pos):
        colour_menu(self, pos, self._take, self._v, auto=self._auto)

    def _take(self, c):
        self.set_value(c)
        self.changed.emit()

    def _auto(self):
        self.set_value('')
        self.changed.emit()

    def value(self):
        return self._v

    def set_value(self, v):
        self._v = v or ''
        self._show()

    def _show(self):
        if self._v:
            self.setText(self._v)
            dark = QColor(self._v).lightness() < 140
            self.setStyleSheet(f'QPushButton {{ background:{self._v}; color:'
                               f'{"white" if dark else "black"}; }}')
        else:
            self.setText('Automatic')
            self.setStyleSheet('')

    def _choose(self):
        c = choose_colour(self, self._v, self._title)
        if c:
            self.set_value(c)
            self.changed.emit()


def open_dialog(host, dlg, after=None):
    """Show an export dialog without blocking the tool's windows, as the
    sample colour chooser of the Age distribution window is used: a blocking
    dialog kept Qt's 'Pick Screen Color' from reading the other windows.  One
    dialog per tool at a time; *after* runs when it is closed."""
    old = getattr(host, '_export_dialog', None)
    try:
        if old is not None and old is not dlg and old.isVisible():
            old.close()
    except RuntimeError:                    # already deleted by Qt
        pass
    dlg.setAttribute(Qt.WA_DeleteOnClose)
    if after is not None:
        dlg.finished.connect(lambda _r: after())
    host._export_dialog = dlg
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg


LEGEND_MODES = [
    ('auto',     'As drawn'),
    ('inside',   'Inside, upper right'),
    ('inside-ul', 'Inside, upper left'),
    ('inside-lr', 'Inside, lower right'),
    ('inside-ll', 'Inside, lower left'),
    ('outside',  'Outside, right'),
    ('above',    'Above the plot'),
    ('below',    'Below the plot'),
    ('below-full', 'Below the plot, full width'),
    ('off',      'No legend'),
]

DEFAULT_SPEC = dict(
    width_cm=17.0,
    height_cm=19.0,
    dpi=1200,           # the highest the dialog offers
    dpi_v=2,            # marks specs saved since 1200 dpi became the default
    fmt='pdf',
    font_scale=1.0,
    line_scale=1.0,
    marker_scale=1.0,
    legend='auto',
    legend_cols=1,
    legend_scale=1.0,   # legend text size, on top of font_scale
    legend_xy={},       # legends dragged in the preview: {axes index: [x, y]},
    p2_legend_xy={},    # their upper-left corner in axes fractions, per page
    transparent=False,
    letters='off',      # panel letters A, B, ... (LETTER_MODES)
    style='simplar',    # the figure's design (STYLES); the switches it sets stay adjustable
    p2_width_cm=None,   # second page (e.g. the isochron): its own size,
    p2_height_cm=None,  # None = same as page 1
    p2_font_scale=None,     # ... and its own text / line / marker scaling
    p2_line_scale=None,     # and legend; None = same as page 1
    p2_marker_scale=None,
    p2_legend=None,
    p2_legend_cols=None,
    p2_legend_scale=None,
    panels=[],          # [{'id': str, 'on': bool, 'weight': float}, ...]
    options={},         # host-declared switches, by option id
)


# The export dialog's sections, in the order of its side list, and the
# section each group of options goes in (by the group's name, Option.group).
# Groups not listed go under 'Data & look'; the options of a second page
# (Option.page 1) have a section of their own.
SECTIONS = [
    ('page',   'Page & text'),
    ('panels', 'Panels'),
    ('look',   'Data & look'),
    ('legend', 'Legend'),
    ('names',  'Title & names'),
    ('axes',   'Axes'),
    ('iso',    'Isochron'),
    ('page2',  'Page 2'),
]
GROUP_SECTION = {
    'Text size': 'page', 'Samples and output': 'page', 'Output': 'page',
    'Panel options': 'panels', 'Spacing': 'panels', 'Categories': 'panels',
    'Samples': 'panels',
    'Legend contents': 'legend',
    'Title and names': 'names',
    'Axis ranges': 'axes', 'Inverse isochron axes': 'axes',
    'Normal isochron axes': 'axes',
    'Isochron': 'iso', 'Isochron window in the age panel': 'iso',
}


class Panel:
    """One stackable panel offered to the user.

    id      key the host recognises in spec['panels']
    label   shown in the dialog
    on      default state
    weight  default height weight (relative, like gridspec height_ratios)
    fixed   True = always included, the checkbox is disabled
    """

    def __init__(self, id, label, on=True, weight=1.0, fixed=False):
        self.id, self.label, self.on, self.weight, self.fixed = \
            id, label, on, weight, fixed


class Option:
    """One host-declared switch.

    kind 'bool'   -> checkbox,      default True/False
    kind 'choice' -> combo box,     values = [(value, label), ...]
    kind 'float'  -> spin box,      lo/hi/step
    kind 'int'    -> whole-number spin box, lo/hi; placeholder is shown in
                     place of the lowest value (e.g. 0 = 'All')
    kind 'text'   -> line edit,     free text (titles, axis limits, names)
    kind 'colour' -> colour button, '#rrggbb' or '' for automatic
    group: the box it appears in ('What is drawn' by default); groups are
    shown in the order the options declare them, each in the section of the
    dialog that GROUP_SECTION gives it ('Data & look' when not listed).
    depends: (option_id, value) — the row is only enabled when that option has
    that value (or, for a bool, is ticked).
    page: 0 = shown on the page-1 tab, 1 = on the page-2 tab (only used when
    the host supplies a second figure).
    follows: (option_id, {value: field value, ...}) — while that option has
    one of those values, the field shows the matching value: when the dialog
    opens, when a preset is applied and when that option is switched.  Any
    other value of that option (e.g. 'typed below') leaves the field as it is,
    so its text can be edited first and then put to use; a quick switch back
    and forth does not lose what was typed.  Used for the name fields, which
    show the main-window or the experiment names until 'typed' is chosen.
    ident: what the field belongs to (e.g. a sample's experiment name), for
    fields that come one per sample/aliquot.  Presets and the last-used
    settings store values against it, so a name goes back to the same sample
    even when the samples are in another order or some are not shown.
    """

    def __init__(self, id, label, kind='bool', default=None, values=None,
                 lo=0.0, hi=100.0, step=1.0, depends=None, tip='',
                 group='What is drawn', placeholder='', width=0, wide=False, page=0,
                 follows=None, ident=None, styles=None):
        self.id, self.label, self.kind = id, label, kind
        self.styles = styles or {}      # {style: value}; other styles use the default
        self.page = page
        self.follows = follows
        self.ident = ident
        self.values = values or []
        self.lo, self.hi, self.step = lo, hi, step
        self.depends, self.tip = depends, tip
        self.group, self.placeholder, self.width = group, placeholder, width
        self.wide = wide
        if default is None:
            default = self.values[0][0] if self.values else (
                '' if kind == 'text' else False)
        self.default = default


# --------------------------------------------------------------------------
# Preset storage
# --------------------------------------------------------------------------

def _preset_path():
    return dfold.config_path('figure_export_presets.json')


def _load_store():
    try:
        with open(_preset_path(), encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


def _save_store(store):
    """Write the store through a temporary file, so a crash mid-write cannot
    leave a half-written file (which would read back as empty)."""
    path = _preset_path()
    tmp = path + '.tmp'
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(store, f, indent=1)
        os.replace(tmp, path)
        return True
    except Exception:
        return False


def _update_store(change):
    """Read the file afresh, apply change(store) and write it back, so a
    preset saved meanwhile by another tool or dialog is not overwritten by the
    copy this dialog read when it opened.  Returns (store, ok)."""
    store = _load_store()
    change(store)
    return store, _save_store(store)


# Figure types whose presets are shared: a preset saved for one of them is
# offered in all, and applies the settings they have in common (page size,
# text, legend, panels ...).  The first key holds the shared list.
PRESET_GROUPS = (
    ('plateau', 'plateau_stack', 'plateau_all_samples', 'plateau_isochron'),
    ('ageprob', 'ageprob_mixture'),
    ('flux_monitors', 'flux_monitors_all'),
)
KIND_LABELS = {'plateau': 'single', 'plateau_stack': 'stack',
               'plateau_all_samples': 'all samples', 'plateau_isochron': 'isochron',
               'ageprob': 'distribution', 'ageprob_mixture': 'mixture',
               'flux_monitors': 'figure', 'flux_monitors_all': 'all categories'}


def _preset_group(host_key):
    for g in PRESET_GROUPS:
        if host_key in g:
            return g
    return (host_key,)


def _gather_presets(store, group):
    """Move the presets of every key in *group* into the first one, tagging
    each with the figure type it was saved from.  Returns True if anything
    moved."""
    shared = store.setdefault(group[0], {}).setdefault('presets', {})
    moved = False
    for key in group:
        for name, pres in list(store.get(key, {}).get('presets', {}).items()):
            pres.setdefault('kind', key)
            if key == group[0]:
                continue
            new, k = name, 1
            while new in shared:
                k += 1
                new = f"{name} ({KIND_LABELS.get(key, key)}{'' if k == 2 else f' {k}'})"
            shared[new] = pres
            del store[key]['presets'][name]
            moved = True
        if key != group[0] and key in store and not store[key].get('presets'):
            store[key].pop('presets', None)
    return moved


def default_spec(panels, options):
    """A fresh spec for a host's panel/option declaration."""
    spec = copy.deepcopy(DEFAULT_SPEC)
    spec['panels'] = [dict(id=p.id, on=p.on, weight=p.weight) for p in panels]
    spec['options'] = {o.id: o.default for o in options}
    return spec


def _merge(spec, panels, options):
    """Bring a stored spec up to date with the host's current declaration."""
    base = default_spec(panels, options)
    out = copy.deepcopy(base)
    for k, v in (spec or {}).items():
        if k in ('panels', 'options'):
            continue
        if k in out:
            out[k] = v
    if spec and 'dpi_v' not in spec and spec.get('dpi') == 300:
        out['dpi'] = DEFAULT_SPEC['dpi']   # the old default, not a choice
    stored = {p.get('id'): p for p in (spec or {}).get('panels', [])}
    for p in out['panels']:
        s = stored.get(p['id'])
        if s:
            p['on'] = bool(s.get('on', p['on']))
            p['weight'] = float(s.get('weight', p['weight']))
    order = [p.get('id') for p in (spec or {}).get('panels', [])]
    out['panels'].sort(key=lambda p: order.index(p['id'])
                       if p['id'] in order else 99)
    stored = (spec or {}).get('options', {})
    for k, v in stored.items():
        if k in out['options']:
            out['options'][k] = v
    # settings saved before the names choice replaced the tickbox
    if ('names_from' in out['options'] and 'names_from' not in stored
            and 'names_from_window' in stored):
        out['options']['names_from'] = ('window' if stored['names_from_window']
                                        else 'typed')
    # per-sample fields go back to the sample they were saved for, not to
    # whichever sample now has the same position
    # (keyed by field and sample: a sample's panel and its typed name share
    # the sample, so by sample alone one overwrote the other)
    idents = (spec or {}).get('idents') or {}
    if idents:
        field = lambda k: re.sub(r'_\d+$', '', k)
        by_ident = {(field(k), idents[k]): stored[k] for k in idents if k in stored}
        for o in options:
            if getattr(o, 'ident', None) is not None:
                out['options'][o.id] = by_ident.get((field(o.id), o.ident), o.default)
    for o in options:
        fl = getattr(o, 'follows', None)
        if fl and out['options'].get(fl[0]) in fl[1]:
            out['options'][o.id] = fl[1][out['options'][fl[0]]]
    for p in out['panels']:
        decl = next((d for d in panels if d.id == p['id']), None)
        if decl is not None and decl.fixed:
            p['on'] = True
    return out


# --------------------------------------------------------------------------
# Helpers a host can use inside its render(fig, spec)
# --------------------------------------------------------------------------

def active_panels(spec):
    """[(id, weight), ...] for the panels that are switched on, in order."""
    return [(p['id'], float(p['weight'])) for p in spec.get('panels', [])
            if p.get('on')]


def scale_text(fig, font_scale=1.0, line_scale=1.0, marker_scale=1.0):
    """Multiply every text size, line width and marker size already drawn.

    Applied after the figure is drawn, so a host does not have to thread a
    font size through its drawing code.
    """
    if font_scale != 1.0:
        for t in fig.findobj(_mtext.Text):
            try:
                t.set_fontsize(t.get_fontsize() * font_scale)
            except Exception:
                pass
    if line_scale != 1.0 or marker_scale != 1.0:
        for ln in fig.findobj(_mlines.Line2D):
            try:
                if line_scale != 1.0:
                    ln.set_linewidth(ln.get_linewidth() * line_scale)
                if marker_scale != 1.0 and ln.get_marker() not in (None, 'None', ''):
                    ln.set_markersize(ln.get_markersize() * marker_scale)
            except Exception:
                pass
    if line_scale != 1.0:
        for ax in fig.axes:
            for sp in ax.spines.values():
                sp.set_linewidth(sp.get_linewidth() * line_scale)
            ax.tick_params(width=0.8 * line_scale, length=3.5 * line_scale)
    fit_texts(fig)


def fit_texts(fig, min_scale=0.55):
    """Keep every label that sits inside a panel inside that panel.

    Large text (Big text, Text x) can make a plateau label or a statistics
    box wider than the panel it is drawn in, and it would be cut off at the frame.
    A label is reduced in size to fit its panel; only one that would need to go
    below about 3/4 of its size is first split in two at its triple-space gap,
    then reduced (to no less than *min_scale* of its size); one
    that merely crosses an edge is moved back inside.
    """
    from matplotlib.text import Annotation
    renderer = getattr(fig.canvas, 'get_renderer', None)
    if renderer is None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        renderer = FigureCanvasAgg(fig).get_renderer
    renderer = renderer()
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        box = ax.get_window_extent(renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        pad_x, pad_y = 0.012 * box.width, 0.012 * box.height
        for t in list(ax.texts):
            if not t.get_visible() or not t.get_text().strip():
                continue
            try:
                bb = t.get_window_extent(renderer)
                if bb.width < 0.08 * box.width and bb.height < 0.3 * box.height:
                    continue                       # a small step label etc.
                if (bb.width * 0.75 > box.width - 2 * pad_x
                        and '   ' in t.get_text()
                        and '\n' not in t.get_text()):
                    t.set_text(t.get_text().replace('   ', '\n', 1))
                    bb = t.get_window_extent(renderer)
                k = min((box.width - 2 * pad_x) / max(bb.width, 1.0),
                        (box.height - 2 * pad_y) / max(bb.height, 1.0))
                if k < 1.0:
                    size0 = t.get_fontsize()
                    t.set_fontsize(max(size0 * k * 0.98, size0 * min_scale))
                    bb = t.get_window_extent(renderer)
                dx = dy = 0.0
                if bb.x0 < box.x0 + pad_x:
                    dx = box.x0 + pad_x - bb.x0
                elif bb.x1 > box.x1 - pad_x:
                    dx = box.x1 - pad_x - bb.x1
                if bb.y0 < box.y0 + pad_y:
                    dy = box.y0 + pad_y - bb.y0
                elif bb.y1 > box.y1 - pad_y:
                    dy = box.y1 - pad_y - bb.y1
                if (dx or dy) and not isinstance(t, Annotation):
                    tr = t.get_transform()
                    px, py = tr.transform(t.get_position())
                    t.set_position(tr.inverted().transform((px + dx, py + dy)))
            except Exception:
                pass


_LEGEND_LOC = {
    'inside':    dict(loc='upper right'),
    'inside-ul': dict(loc='upper left'),
    'inside-lr': dict(loc='lower right'),
    'inside-ll': dict(loc='lower left'),
    'outside':   dict(loc='upper left', bbox_to_anchor=(1.01, 1.0)),
    'above':     dict(loc='lower left', bbox_to_anchor=(0.0, 1.01)),
    'below':     dict(loc='upper left', bbox_to_anchor=(0.0, -0.08)),
    # as wide as the plot, the columns spread over it (settle_legends sets the box)
    'below-full': dict(loc='upper left', bbox_to_anchor=(0.0, -0.08, 1.0, 0.0), mode='expand',
                       borderaxespad=0.0),
}


def place_legend(ax, spec, **kw):
    """Re-place (or remove) the legend of *ax* according to the spec.

    Call it after the host has drawn its own legend; 'As drawn' leaves it
    alone.  Extra keyword arguments are passed to ax.legend().
    """
    mode = spec.get('legend', 'auto')
    if mode == 'auto':
        return ax.get_legend()
    leg = ax.get_legend()
    zorder = leg.get_zorder() if leg is not None else 20
    handles, labels = ax.get_legend_handles_labels()
    if leg is not None and not handles:
        # a legend built from proxy handles: read them back off the legend
        # (the attribute was renamed in matplotlib 3.9)
        handles = list(getattr(leg, 'legend_handles', None)
                       or getattr(leg, 'legendHandles', []))
        labels = [t.get_text() for t in leg.get_texts()]
    if mode == 'off':
        if leg is not None:
            leg.remove()
        return None
    if not handles:
        return None
    span = bool(kw.pop('span', False))
    keep_cols = bool(kw.pop('keep_cols', False))
    opts = dict(_LEGEND_LOC.get(mode, {'loc': 'upper right'}))
    opts['ncol'] = max(1, int(spec.get('legend_cols', 1)))
    if span and mode in ('below', 'above'):
        # one legend shared by several axes: centred under/over all of them
        opts['loc'] = 'upper center' if mode == 'below' else 'lower center'
        if int(spec.get('legend_cols', 1)) <= 1:
            if keep_cols and leg is not None:
                have = int(getattr(leg, '_ncols', getattr(leg, '_ncol', 1)) or 1)
                # a legend under the whole page has the width for more columns
                opts['ncol'] = max(have, min(3, -(-len(handles) // 8)))
            else:
                opts['ncol'] = max(1, min(4, -(-len(handles) // 5)))
    if leg is not None:
        prop = leg.get_texts()[0].get_fontproperties() if leg.get_texts() else None
        if prop is not None:
            opts.setdefault('prop', prop)
        opts.setdefault('framealpha', leg.get_frame().get_alpha() or 0.9)
        ttl = leg.get_title()
        if ttl.get_text():
            opts.setdefault('title', ttl.get_text())
            opts.setdefault('title_fontsize', ttl.get_fontsize())
            opts.setdefault('title_fontproperties', ttl.get_fontproperties())
            opts.pop('title_fontsize')      # the font properties carry the size
            if hasattr(leg, 'get_alignment'):
                opts.setdefault('alignment', leg.get_alignment())
        leg.remove()
    opts.update(kw)
    new = ax.legend(handles=handles, labels=labels, **opts)
    new.set_zorder(max(zorder, 20))      # above every data artist
    new._figexp_mode = mode              # settle_legends() finishes the placement
    new._figexp_span = span
    return new


def merge_legends(axes, target, last=None):
    """Move the legends of *axes* into one on *target*, keeping each entry
    once: one legend for a stack of panels.  last(label) True puts that entry
    after the others."""
    handles, labels, first = [], [], None
    for a in axes:
        lg = a.get_legend()
        if lg is None:
            continue
        first = first or lg
        hs = list(getattr(lg, 'legend_handles', None)
                  or getattr(lg, 'legendHandles', []))
        for h, t in zip(hs, lg.get_texts()):
            if t.get_text() not in labels:
                handles.append(h)
                labels.append(t.get_text())
    if first is None:
        return
    if last is not None:
        order = sorted(range(len(labels)), key=lambda i: bool(last(labels[i])))
        handles = [handles[i] for i in order]
        labels = [labels[i] for i in order]
    kw = {}
    if first.get_texts():
        kw['prop'] = first.get_texts()[0].get_fontproperties()
    if first.get_title().get_text():
        kw['title'] = first.get_title().get_text()
        kw['title_fontsize'] = first.get_title().get_fontsize()
    for a in axes:
        if a.get_legend() is not None:
            a.get_legend().remove()
    target.legend(handles=handles, labels=labels, **kw)


def pad_names(names, size, gap=2.0, prop=None):
    """Pad *names* so that whatever follows them starts at the same x in
    the normal (proportional) legend font.

    Lets a legend list ages in one column without switching to a typewriter
    font: each name is measured at *size* points and topped up with spaces
    and hair spaces (U+200A, a tenth of an em) to the widest name plus *gap*
    spaces.  Digits are equal-width in the default font, so the numbers line
    up too.  Text scaled later (scale_text) keeps the alignment."""
    from matplotlib.textpath import TextToPath
    from matplotlib.font_manager import FontProperties
    fp = (prop.copy() if prop is not None else FontProperties())
    fp.set_size(size)
    t2p = TextToPath()

    def width(t):
        return t2p.get_text_width_height_descent(t, fp, ismath=False)[0] if t else 0.0
    sp, hs = width(' '), width('\u200a')
    ws = [width(n) for n in names]
    target = max(ws, default=0.0) + gap * sp
    out = []
    for n, w in zip(names, ws):
        d = max(target - w, 0.0)
        k = int(d // sp) if sp > 0 else 0
        h = int(round((d - k * sp) / hs)) if hs > 0 else 0
        out.append(n + ' ' * k + '\u200a' * h)
    return out


def _legends(fig):
    """(axes index, axes, legend) of every axes legend in the figure."""
    return [(i, ax, ax.get_legend()) for i, ax in enumerate(fig.axes)
            if ax.get_legend() is not None]


def panel_axes(fig):
    """The panels of the figure, top to bottom and left to right: visible axes
    with their frame drawn, leaving out twins (same place as a panel), insets
    (inside a panel) and colour bars."""
    boxes = []
    for ax in fig.axes:
        if not ax.get_visible() or not ax.axison:
            continue
        b = ax.get_position()
        if b.width < 0.06 or b.height < 0.04:
            continue
        boxes.append((ax, b))
    out = []
    for i, (ax, b) in enumerate(boxes):
        for j, (_o, ob) in enumerate(boxes):
            if j != i and (ob.x0 <= b.x0 + 1e-6 and b.x1 <= ob.x1 + 1e-6
                           and ob.y0 <= b.y0 + 1e-6 and b.y1 <= ob.y1 + 1e-6) and (
                    ob.width * ob.height > b.width * b.height + 1e-9 or j < i):
                break                       # an inset, or a twin of an earlier panel
        else:
            out.append((ax, b))
    out.sort(key=lambda ab: (-round(ab[1].y1 / 0.03), ab[1].x0))
    return [ax for ax, _ in out]


def add_letters(fig, spec, page=0):
    """Panel letters A, B, ... where the spec puts them (only with two or
    more panels)."""
    mode = spec.get('letters', 'off')
    panels = panel_axes(fig) if mode in ('tl', 'tr', 'out') else []
    if len(panels) < 2:
        return
    size = 13 * float(page_spec(spec, page).get('font_scale') or 1.0)
    boxed = spec.get('style') == 'clean'
    if boxed:
        size *= 11 / 13
    for j, ax in enumerate(panels):
        kw = dict(fontsize=size, fontweight='bold', zorder=25, clip_on=False)
        if boxed:
            kw.update(color='white', bbox=dict(boxstyle='square,pad=0.18', fc='black', ec='none'))
        if mode == 'out':
            ax.annotate(chr(65 + j), xy=(0, 1), xycoords='axes fraction',
                        xytext=(-4, 3), textcoords='offset points',
                        ha='right', va='bottom', **kw)
        else:
            x, ha = (0.015, 'left') if mode == 'tl' else (0.985, 'right')
            ax.text(x, 0.97, chr(65 + j), transform=ax.transAxes, ha=ha, va='top', **kw)


def uniform_axes(fig, line_scale=1.0):
    """One frame and tick style in every exported figure: each visible side
    framed in black at one line width, ticks pointing inward on all framed
    sides, at one length.  A side a host has hidden stays hidden; an axes
    that shares its place with a twin keeps its colours and tick sides.
    The frame and ticks are drawn over the data, so a curve or error bar
    that reaches the frame does not cover it."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.spines import Spine
    lw = 0.8 * line_scale
    boxes = [tuple(ax.get_position().bounds) for ax in fig.axes]
    for ax in fig.axes:
        if (not ax.get_visible() or not ax.axison or ax.name != 'rectilinear'
                or getattr(ax, '_colorbar', None) is not None):
            continue
        twin = boxes.count(tuple(ax.get_position().bounds)) > 1
        kw = dict(direction='in')
        for side, sp in ax.spines.items():
            if sp.get_visible():
                sp.set_linewidth(lw)
                if not twin:
                    sp.set_edgecolor('black')
        if not twin:
            kw.update(top=ax.spines['top'].get_visible(),
                      right=ax.spines['right'].get_visible())
        ax.tick_params(which='major', length=3.5 * line_scale, width=lw, **kw)
        ax.tick_params(which='minor', length=2.0 * line_scale, width=0.6 * line_scale, **kw)
        top = max([2.5] + [a.get_zorder() + 0.1 for a in ax.get_children()
                           if isinstance(a, (Line2D, Collection, Patch))
                           and not isinstance(a, Spine) and a is not ax.patch])
        for sp in ax.spines.values():
            sp.set_zorder(top)
        ax.xaxis.set_zorder(top)
        ax.yaxis.set_zorder(top)
        # The axis carries the grid lines, so text and legends in the panel
        # go above it: no grid line or tick runs through a statistics box,
        # a label or a legend.
        for t in ax.texts:
            if t.get_zorder() <= top:
                t.set_zorder(top + 0.1)
        lg = ax.get_legend()
        if lg is not None and lg.get_zorder() <= top:
            lg.set_zorder(top + 0.2)


# Axis labels and titles in one proportion to the tick labels in every
# exported figure (the plateau tool's 8 / 9 / 10 pt)
LABEL_PER_TICK, TITLE_PER_TICK = 9 / 8, 10 / 8


def uniform_text(fig):
    """One text hierarchy in every exported figure: each panel's axis labels
    9/8 and its title 10/8 the size of its tick labels, and every tick label
    of an axis at one size (a tick matplotlib adds while drawing, such as a
    100 % tick at the top, kept its unscaled size)."""
    found = []
    for ax in fig.axes:
        if (not ax.get_visible() or not ax.axison or ax.name != 'rectilinear'
                or getattr(ax, '_colorbar', None) is not None):
            continue
        sizes = [t.label1.get_fontsize() for axis in (ax.xaxis, ax.yaxis)
                 for t in axis.get_major_ticks()]
        if not sizes:
            continue
        tick = max(set(sizes), key=sizes.count)
        found.append(tick)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_tick_params(which='both', labelsize=tick)
            if axis.label.get_text():
                axis.label.set_fontsize(tick * LABEL_PER_TICK)
        for t in (ax.title, ax._left_title, ax._right_title):
            if t.get_text():
                t.set_fontsize(tick * TITLE_PER_TICK)
    if found:
        tick = max(set(found), key=found.count)
        for name, k in (('_suptitle', TITLE_PER_TICK), ('_supxlabel', LABEL_PER_TICK),
                        ('_supylabel', LABEL_PER_TICK)):
            t = getattr(fig, name, None)
            if t is not None and t.get_text():
                t.set_fontsize(tick * k)


def finish_figure(fig, spec, page=0):
    """What the dialog adds to every figure a host has drawn: one frame and
    tick style (uniform_axes), one text hierarchy (uniform_text), the panel
    letters, the legend text size and the legends dragged in the preview,
    then settle_legends().  Runs once per figure, just before it is drawn
    for the preview or saved."""
    if not getattr(fig, '_figexp_done', False):
        fig._figexp_done = True
        uniform_axes(fig, float(page_spec(spec, page).get('line_scale') or 1.0))
        uniform_text(fig)
        superscripts_in_figure_font(fig)
        add_letters(fig, spec, page)
        f = float(page_spec(spec, page).get('legend_scale') or 1.0)
        xy = spec.get('p2_legend_xy' if page == 1 else 'legend_xy') or {}
        square = spec.get('style') == 'clean'
        lw = 0.6 * float(page_spec(spec, page).get('line_scale') or 1.0)
        for i, ax, lg in _legends(fig):
            if square and lg.get_frame_on():
                fr = lg.get_frame()
                fr.set_boxstyle('square', pad=0)
                fr.set_edgecolor('black'); fr.set_facecolor('white')
                fr.set_alpha(1.0); fr.set_linewidth(lw)
            if f != 1.0:
                for t in [*lg.get_texts(), lg.get_title()]:
                    t.set_fontsize(t.get_fontsize() * f)
                # padding, spacing and handle length are in units of this
                lg._fontsize = lg._fontsize * f
            p = xy.get(str(i))
            if p is not None:
                try:
                    lg.set_loc('upper left')
                except AttributeError:          # matplotlib < 3.8
                    lg._loc = 2
                lg.set_bbox_to_anchor((float(p[0]), float(p[1])), transform=ax.transAxes)
                lg.borderaxespad = 0            # the corner exactly where it was dropped
                lg._figexp_mode = 'moved'       # settle_legends leaves it there
    settle_legends(fig)


def settle_legends(fig):
    """Put legends placed above / below / right of the plot clear of every
    title, axis label and tick label in the figure.

    Those only have their final size once the host has drawn and scaled the
    text, so this runs just before the figure is drawn for the preview or
    saved; a fixed offset ran into the x-axis title as soon as the text grew.
    """
    legs = [(ax, ax.get_legend()) for ax in fig.axes]
    legs = [(ax, lg) for ax, lg in legs
            if lg is not None and getattr(lg, '_figexp_mode', None)
            in ('below', 'below-full', 'above', 'outside')]
    if not legs:
        return
    renderer = getattr(fig.canvas, 'get_renderer', None)
    if renderer is None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        renderer = FigureCanvasAgg(fig).get_renderer
    renderer = renderer()
    # extent of everything except these legends, in display units
    for _, lg in legs:
        lg.set_in_layout(False)
    try:
        boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
    finally:
        for _, lg in legs:
            lg.set_in_layout(True)
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return
    x1 = max(b.x1 for b in boxes)
    y0 = min(b.y0 for b in boxes)
    y1 = max(b.y1 for b in boxes)
    pad = 3.0 * fig.dpi / 72.0
    to_fig = fig.transFigure.inverted()
    for ax, lg in legs:
        pos = ax.get_window_extent(renderer)
        mode = lg._figexp_mode
        if mode == 'below-full':
            # from the left to the right edge of the plot (of all the plots
            # when the legend is shared by them)
            wins = ([a.get_window_extent(renderer) for a in fig.axes if a.get_visible()]
                    if getattr(lg, '_figexp_span', False) else [pos])
            (fx0, fy), (fx1, _) = to_fig.transform(
                [(min(b.x0 for b in wins), y0 - pad), (max(b.x1 for b in wins), y0 - pad)])
            lg.set_bbox_to_anchor((fx0, fy, fx1 - fx0, 0.0), transform=fig.transFigure)
            continue
        if getattr(lg, '_figexp_span', False) and mode in ('below', 'above'):
            wins = [a.get_window_extent(renderer) for a in fig.axes if a.get_visible()]
            cx = 0.5 * (min(b.x0 for b in wins) + max(b.x1 for b in wins))
            xy = (cx, (y0 - pad) if mode == 'below' else (y1 + pad))
        elif mode == 'below':
            xy = (pos.x0, y0 - pad)
        elif mode == 'above':
            xy = (pos.x0, y1 + pad)
        else:
            xy = (x1 + pad, pos.y1)
        lg.set_bbox_to_anchor(tuple(to_fig.transform(xy)), transform=fig.transFigure)


def page_size_cm(spec, page=0):
    """(width, height) in cm of page 1 (page=0) or page 2 (page=1)."""
    w = spec.get('width_cm', 17.0)
    h = spec.get('height_cm', 19.0)
    if page == 1:
        w = spec.get('p2_width_cm') or w
        h = spec.get('p2_height_cm') or h
    return float(w), float(h)


def figsize(spec, page=0):
    """(width, height) in inches for that page's size."""
    w, h = page_size_cm(spec, page)
    return max(2.0, w) * CM, max(2.0, h) * CM


def opt_float(spec, key):
    """A numeric export option (an axis limit, say), or None when blank."""
    try:
        txt = str(spec['options'].get(key, '')).strip().replace(',', '.')
        return float(txt) if txt else None
    except (TypeError, ValueError):
        return None


def fixed_frame(fig, spec, has_title=False):
    """Place the plot frame from the page size, text size and title only.

    tight_layout() fits the frame around whatever surrounds it, so a longer
    legend (below or beside the plot) or wider tick labels shrink the diagram.
    These margins (points, grown with the text size) depend on the settings
    alone, so two figures with the same settings get frames of exactly the
    same size.  The export then fits the canvas so the file is exactly the
    page size (fit_to_page), which grows or shrinks the plot a little."""
    fs = float(spec.get('font_scale', 1.0) or 1.0)
    w_pt, h_pt = (float(v) * 72.0 for v in fig.get_size_inches())
    left, bottom = 20.0 + 26.0 * fs, 19.0 + 21.0 * fs
    right = 10.0 + 7.0 * fs
    top = (16.0 + 10.0 * fs) if has_title else (8.0 + 6.0 * fs)
    l, r = left / w_pt, 1.0 - right / w_pt
    b, t = bottom / h_pt, 1.0 - top / h_pt
    if r - l < 0.2 or t - b < 0.2:          # a tiny page: keep some plot
        l, r, b, t = 0.15, 0.97, 0.15, 0.92
    fig.subplots_adjust(left=l, right=r, bottom=b, top=t)


# settings page 2 can override; None in the spec means "same as page 1"
_P2_KEYS = ('font_scale', 'line_scale', 'marker_scale', 'legend', 'legend_cols',
            'legend_scale')


def page_spec(spec, page):
    """The spec as the renderer of *page* sees it: for page 2, its own text /
    line / marker scaling and legend replace page 1's where they are set."""
    if page != 1:
        return spec
    out = dict(spec)
    for k in _P2_KEYS:
        v = spec.get('p2_' + k)
        if v is not None:
            out[k] = v
    return out


# PDF/EPS text as embedded TrueType rather than Type 3, so the text stays
# text (selectable, editable) when a figure is opened in Illustrator,
# Inkscape or Affinity to be placed in a multi-panel layout.
EDITABLE_TEXT = {'pdf.fonttype': 42, 'ps.fonttype': 42}


PAD_IN = 0.05     # white margin round the drawing in the file, inches


def fit_to_page(fig, spec, page=0):
    """Make the file exactly the Width × Height set in the dialog.

    The host lays the figure out on a canvas of that size, but tick labels,
    axis titles and legends outside the plot reach past the plot frame by a
    fixed number of points, so cropping to the drawing gave a file of
    another size.  Here the canvas is resized (text keeps its size; the plot
    frame grows or shrinks) until the drawing plus PAD_IN all round is the
    page, placing legends outside the plot again at each size.

    Returns (box, fits): the box to save (inches, for bbox_inches) and
    whether it is the page.  When the text and legends alone need more room
    than the page, that side of the box is the drawing itself, so nothing
    is cut off; the box is stored on the figure for the preview."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.transforms import Bbox
    want_w, want_h = (v * CM for v in page_size_cm(spec, page))
    smallest = 2.0 * CM                       # as figsize()
    if not isinstance(fig.canvas, FigureCanvasAgg):
        FigureCanvasAgg(fig)
    tol = 0.0005                              # inches (about 0.01 mm)

    def measure():
        tb = fig.get_tightbbox(fig.canvas.get_renderer())
        return tb, tb.width + 2 * PAD_IN, tb.height + 2 * PAD_IN
    tb, fw, fh = measure()
    prev = None
    for _ in range(12):
        ew, eh = want_w - fw, want_h - fh
        if abs(ew) < tol and abs(eh) < tol:
            break
        w, h = fig.get_size_inches()
        # file size per canvas size (below 1: the frame is part of the
        # canvas); secant from the step before, 1 on the first step
        kw = kh = 1.0
        if prev is not None:
            pw, ph, pfw, pfh = prev
            if abs(w - pw) > 1e-6:
                kw = min(1.5, max(0.2, (fw - pfw) / (w - pw)))
            if abs(h - ph) > 1e-6:
                kh = min(1.5, max(0.2, (fh - pfh) / (h - ph)))
        prev = (w, h, fw, fh)
        nw, nh = max(smallest, w + ew / kw), max(smallest, h + eh / kh)
        if abs(nw - w) < 1e-6 and abs(nh - h) < 1e-6:
            break                             # already the smallest canvas
        fig.set_size_inches(nw, nh, forward=False)
        settle_legends(fig)
        tb, fw, fh = measure()
    fit_w, fit_h = fw <= want_w + 0.002, fh <= want_h + 0.002
    bw, bh = (want_w if fit_w else fw), (want_h if fit_h else fh)
    box = Bbox.from_bounds(tb.x0 - (bw - tb.width) / 2,
                           tb.y0 - (bh - tb.height) / 2, bw, bh)
    fig._figexp_box = box
    return box, (fit_w and fit_h)


def labels_overlap(fig):
    """True when axis titles, panel titles or legends run into each other:
    the page is then too small for the text, as the preview note says."""
    r = fig.canvas.get_renderer()
    boxes = []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for t in (ax.xaxis.label, ax.yaxis.label, ax.title):
            if t.get_visible() and t.get_text().strip():
                boxes.append(t.get_window_extent(r))
        lg = ax.get_legend()
        if lg is not None and lg.get_visible():
            boxes.append(lg.get_window_extent(r))
    st = getattr(fig, '_suptitle', None)
    if st is not None and st.get_visible() and st.get_text().strip():
        boxes.append(st.get_window_extent(r))
    slack = fig.dpi / 72.0                    # touching by under a point is fine
    for i, a in enumerate(boxes):
        for b in boxes[:i]:
            if (min(a.x1, b.x1) - max(a.x0, b.x0) > slack
                    and min(a.y1, b.y1) - max(a.y0, b.y0) > slack):
                return True
    return False


def _whole_pixels(box, dpi):
    """*box* rounded to whole pixels: matplotlib truncates the pixel size,
    which made a PNG or TIFF up to a pixel narrower than the size set."""
    from matplotlib.transforms import Bbox
    w = (round(box.width * dpi) + 0.5) / dpi
    h = (round(box.height * dpi) + 0.5) / dpi
    return Bbox.from_bounds(box.x0 - (w - box.width) / 2,
                            box.y0 - (h - box.height) / 2, w, h)


def save_figure(fig, path, spec, page=0):
    """Write *fig* at exactly the page size, with the spec's dpi /
    transparency.  Returns False when the drawing did not fit the page."""
    finish_figure(fig, spec, page)
    box, fits = fit_to_page(fig, spec, page)
    dpi = int(spec.get('dpi', 1200))
    if os.path.splitext(path)[1].lower() in ('.png', '.tif', '.tiff', '.jpg', '.jpeg'):
        box = _whole_pixels(box, dpi)
    with matplotlib.rc_context(EDITABLE_TEXT):
        fig.savefig(path, dpi=dpi,
                    facecolor='none' if spec.get('transparent') else 'white',
                    edgecolor='none', transparent=bool(spec.get('transparent')),
                    bbox_inches=box)
    return fits


def write_pages(path, spec, items, progress, one_pdf):
    """The figures of a batch export ('Export all ...'), one per item: the
    pages of one PDF (*path* is the file) or one file each in the folder
    *path*, named after the item.

    items     (name, draw) pairs; draw() returns (figure, spec of that page),
              or None when the item has nothing to draw
    progress  progress(i, n, label) of the export dialog; True = cancelled
    Returns (files written, pages in the PDF, names with nothing drawn)."""
    from matplotlib.backends.backend_pdf import PdfPages
    fmt = spec.get('fmt', 'pdf')
    written, used, skipped, pages = [], set(), [], 0
    pdf = None
    try:
        with matplotlib.rc_context(EDITABLE_TEXT):
            if one_pdf:
                pdf = PdfPages(path)
            for i, (name, draw) in enumerate(items):
                if progress(i, len(items), f'{name}   ({i + 1} of {len(items)})'):
                    break
                got = draw()
                if got is None:
                    skipped.append(name)
                    continue
                fig, s2 = got
                if pdf is not None:
                    finish_figure(fig, s2)
                    box, _fits = fit_to_page(fig, s2)
                    tr = bool(s2.get('transparent'))
                    pdf.savefig(fig, dpi=int(s2.get('dpi', 1200)),
                                facecolor='none' if tr else 'white', transparent=tr,
                                bbox_inches=box)
                    pages += 1
                else:
                    base = re.sub(r'[^\w.+-]+', '_', str(name)).strip('_') or f'page_{i + 1}'
                    stem, k = base, 1
                    while stem in used:
                        k += 1
                        stem = f'{base}_{k}'
                    used.add(stem)
                    fp = os.path.join(path, f'{stem}.{fmt}')
                    save_figure(fig, fp, s2)
                    written.append(fp)
            progress(len(items), len(items), '')
    finally:
        if pdf is not None:
            # the fonts are written when the file is closed, so the
            # editable-text setting must still be on then
            with matplotlib.rc_context(EDITABLE_TEXT):
                pdf.close()
    return written, pages, skipped


# --------------------------------------------------------------------------
# The dialog
# --------------------------------------------------------------------------

def _on_checkerboard(img, n=8):
    """A transparent preview image on a grey checkerboard, so the transparent
    parts show."""
    out = QImage(img.size(), QImage.Format_ARGB32)
    out.fill(QColor('#ffffff'))
    p = QPainter(out)
    for y in range(0, img.height(), n):
        for x in range((y // n) % 2 * n, img.width(), 2 * n):
            p.fillRect(x, y, n, n, QColor('#dddddd'))
    p.drawImage(0, 0, img)
    p.end()
    return out


class FigureExportDialog(QDialog):
    """Layout + preview + save, shared by all the tools.

    host_key       key under which presets are stored ('plateau', 'ageprob', ...)
    panels         list of Panel
    options        list of Option
    render         callable(fig, spec); draws the figure
    default_name   suggested file name, without extension
    extra_render   optional callable(fig, spec) for a second figure (e.g. the
                   isochron on its own).  With the option named by extra_flag
                   on, it is written as <name>_<extra_suffix>.<ext>; with the
                   option named by extra_page_flag on it becomes page 2 of the
                   same PDF (PDF only).
    batch          optional callable(spec, path, progress) that writes many
                   figures in one go (e.g. every sample).  With it the dialog's
                   button becomes 'Export all…' and *render* only drives the
                   preview.  *path* is a PDF file when the option named by
                   batch_pdf_flag is on and the format is PDF, otherwise a
                   folder.  progress(i, n, label) updates the progress bar and
                   returns True when the user pressed Cancel.  Returns the
                   list of files written.
    defaults       spec values (page size, text scale ...) used instead of
                   DEFAULT_SPEC the first time, and on Reset.
    """

    FORMATS = [('pdf', 'PDF (vector)'), ('png', 'PNG'), ('svg', 'SVG (vector)'),
               ('eps', 'EPS (vector)'), ('tif', 'TIFF')]

    def __init__(self, parent, host_key, panels, options, render,
                 default_name='figure', extra_render=None, extra_flag=None,
                 extra_suffix='extra', extra_page_flag=None,
                 extra_label='Second figure', snapshot=None,
                 batch=None, batch_pdf_flag=None, defaults=None, title=None):
        super().__init__(parent)
        self.setWindowTitle(title or 'Export figure')
        self.setMinimumSize(1000, 640)
        self._key = host_key
        self._panels_decl = list(panels)
        self._options_decl = list(options)
        self._render = render
        self._extra_render = extra_render
        self._extra_flag = extra_flag
        self._extra_page_flag = extra_page_flag
        self._extra_suffix = extra_suffix
        self._extra_label = extra_label
        self._batch = batch
        self._batch_pdf_flag = batch_pdf_flag
        self._defaults = dict(defaults or {})
        # snapshot(spec) -> {option: value}: what blank 'auto' fields (axis
        # ranges) currently come out as, so a saved preset reproduces the
        # figure exactly instead of following whatever is on screen later
        self._snapshot = snapshot
        self._page = 0
        self._name = default_name or 'figure'
        self._store = _load_store()
        self._group = _preset_group(host_key)
        self._pkey = self._group[0]
        if _gather_presets(self._store, self._group):
            self._store, _ = _update_store(
                lambda st: _gather_presets(st, self._group))
        self._building = True

        host = self._store.get(host_key, {})
        self.spec = _merge(host.get('last'), panels, options)
        if host.get('last') is None:
            self.spec.update(self._defaults)

        self._build_ui()
        self._spec_to_ui()
        self._building = False
        # open as large as the controls and the preview need, within the
        # screen (Qt would open a window at most 2/3 of the screen wide)
        scr = QApplication.primaryScreen()
        if scr is not None:
            g, h = scr.availableGeometry(), self.sizeHint()
            self.resize(min(max(h.width(), 1150), g.width() - 40),
                        min(max(h.height(), 760), g.height() - 60))

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._refresh_preview)
        self._queue()

    # ── construction ─────────────────────────────────────────────────────
    def _build_ui(self):
        root = QHBoxLayout(self)
        self._opt_widgets = {}

        # left: presets, design and search on top; below, the settings in
        # sections chosen from the list on the side
        left = QWidget()
        col = QVBoxLayout(left)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(self._top_bar())
        boxes = self._section_boxes()
        self.nav = QListWidget()
        self.stack = QStackedWidget()
        self._sections, self._nav_keys = {}, []
        width = 0
        for key, title in SECTIONS:
            if not boxes.get(key):
                continue
            if key == 'page2':
                title = f'Page 2: {self._extra_label}'
            page = QWidget()
            lay = QVBoxLayout(page)
            lay.setContentsMargins(4, 0, 4, 4)
            for b in boxes[key]:
                lay.addWidget(b)
                for e in (b._entries or []):
                    e['text'] += ' ' + title.lower()
                if b._entries is None:
                    b._text += ' ' + title.lower()
            lay.addStretch(1)
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setFrameShape(QFrame.NoFrame)
            sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            sc.setWidget(page)
            width = max(width, page.sizeHint().width())
            self.stack.addWidget(sc)
            self.nav.addItem(title)
            self._sections[key] = (title, boxes[key])
            self._nav_keys.append(key)
        # room for the match count shown while searching
        self.nav.setFixedWidth(max(110, self.nav.sizeHintForColumn(0) + 30))
        self.nav.currentRowChanged.connect(self._on_section)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.nav)
        body.addWidget(self.stack, 1)
        col.addLayout(body, 1)
        # wide enough that nothing is cut off horizontally, whatever labels
        # the host declares
        bar = self.style().pixelMetric(QStyle.PM_ScrollBarExtent)
        self.stack.setFixedWidth(min(760, width + 30 + bar))
        root.addWidget(left)

        # right: preview and buttons.  The preview is a rendered image rather
        # than a live canvas, so the page proportions are exact.
        right = QVBoxLayout()
        # page switcher: only meaningful when the host supplies a second figure
        if self._extra_render is not None:
            prow = QHBoxLayout()
            prow.addWidget(QLabel('Preview:'))
            self.page_sel = QComboBox()
            self.page_sel.addItem('Page 1', 0)
            self.page_sel.addItem(f'Page 2 — {self._extra_label}', 1)
            self.page_sel.currentIndexChanged.connect(self._on_page_sel)
            prow.addWidget(self.page_sel)
            prow.addStretch(1)
            right.addLayout(prow)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(460, 460)
        # the rendered image must not size the label (it would squeeze the
        # settings when the window cannot widen)
        self.preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.preview.setStyleSheet('background:#f4f4f4; border:1px solid #ddd;')
        self.preview.setToolTip('Drag a legend to move it, also outside the plot.\n'
                                'Choose a Legend placement to put it back.')
        self.preview.setMouseTracking(True)
        self.preview.installEventFilter(self)
        self._pv, self._drag = None, None
        right.addWidget(self.preview, 1)

        self.note = QLabel('')
        self.note.setStyleSheet('color:#888; font-size:11px;')
        self.note.setWordWrap(True)         # a long note must not widen the window
        right.addWidget(self.note)

        bb = QDialogButtonBox()
        self.b_export = bb.addButton(
            'Export all…' if self._batch is not None else 'Save figure…',
            QDialogButtonBox.AcceptRole)
        b_reset = bb.addButton('Reset', QDialogButtonBox.ResetRole)
        bb.addButton('Close', QDialogButtonBox.RejectRole)
        self.b_export.clicked.connect(self._export)
        b_reset.clicked.connect(self._reset)
        bb.rejected.connect(self.reject)
        right.addWidget(bb)
        root.addLayout(right, 1)
        self.nav.setCurrentRow(0)

    def _top_bar(self):
        """Preset, design and the search field, above the sections."""
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(0, 0, 0, 4)
        g.setHorizontalSpacing(6)
        g.setVerticalSpacing(4)

        pres = QHBoxLayout()
        self.preset_sel = QComboBox()
        self.preset_sel.setMinimumWidth(180)
        pres.addWidget(self.preset_sel, 1)
        b_load = QPushButton('Load')
        b_save = QPushButton('Save as…')
        b_del = QPushButton('Delete')
        b_imp = QPushButton('Import…')
        b_imp.setToolTip('Add the presets in a file (presets shared by someone, or '
                         'copied from another computer) to the presets here')
        for b in (b_load, b_save, b_del, b_imp):
            pres.addWidget(b)
        b_imp.clicked.connect(self._import_presets)
        b_load.clicked.connect(self._load_preset)
        b_load.setToolTip('Apply the chosen preset again, e.g. after changing '
                          'settings')
        self.preset_sel.activated.connect(lambda _i: self._load_preset())
        b_save.clicked.connect(self._save_preset)
        b_del.clicked.connect(self._delete_preset)
        g.addWidget(QLabel('Preset:'), 0, 0)
        g.addLayout(pres, 0, 1)
        self._refresh_presets()

        row = QHBoxLayout()
        self.cb_style = QComboBox()
        for v, lbl in STYLES:
            self.cb_style.addItem(lbl, v)
        self.cb_style.setToolTip('A design to start from. It sets the switches that belong\n'
                                 'to it (shading, symbols, error-bar caps, ...) and the look\n'
                                 'of the panel letters and legend boxes; change anything\n'
                                 'afterwards as usual. Saved with presets.')
        self.cb_style.currentIndexChanged.connect(self._on_style)
        row.addWidget(self.cb_style)
        row.addSpacing(14)
        row.addWidget(QLabel('Find:'))
        self.find = QLineEdit()
        self.find.setPlaceholderText('a setting, e.g. legend, colour, title, σ')
        self.find.setClearButtonEnabled(True)
        self.find.setToolTip('Shows only the settings whose name or explanation has '
                             'these words;\nthe list on the left counts them per section.')
        self.find.textChanged.connect(self._filter)
        row.addWidget(self.find, 1)
        g.addWidget(QLabel('Style:'), 1, 0)
        g.addLayout(row, 1, 1)
        return w

    def _section_boxes(self):
        """{section key: [box, ...]}: the dialog's own controls and the host's
        option groups, each group in the section GROUP_SECTION gives it."""
        out = {k: [] for k, _t in SECTIONS}
        self._make_page_boxes()
        out['page'] += [self._page_box, self._scale_box]
        self._panels_box = self._panels_group()
        if len(self._panels_decl) > 1:     # one fixed panel: nothing to set
            out['panels'].append(self._panels_box)
        out['legend'].append(self._legend_box)
        two = self._extra_render is not None
        for page in ((0, 1) if two else (None,)):
            decl = [o for o in self._options_decl
                    if page is None or getattr(o, 'page', 0) == page]
            order = []
            for o in decl:
                if o.group not in order:
                    order.append(o.group)
            for name in order:
                key = 'page2' if page == 1 else GROUP_SECTION.get(name, 'look')
                out[key].append(self._option_box(
                    name, [o for o in decl if o.group == name]))
        # the panel letters head the host's panel options, or have a box
        box = next((b for b in out['panels'] if b._entries is not None
                    and b.title() == 'Panel options'), None)
        e = dict(self._letters_entry, shown=True)
        e['text'] += ' panel options'
        if box is None:
            out['panels'].append(self._grid_box(QGroupBox('Panel options'), [e]))
        else:
            box._entries.insert(0, e)
            self._pack(box)
        return out

    def _make_page_boxes(self):
        """Page size and file, text / line / symbol scaling, legend placement
        and panel letters: the controls every figure has."""
        self.sp_w = QDoubleSpinBox(); self.sp_w.setRange(3.0, 60.0)
        self.sp_w.setSuffix(' cm'); self.sp_w.setDecimals(1)
        self.sp_h = QDoubleSpinBox(); self.sp_h.setRange(3.0, 60.0)
        self.sp_h.setSuffix(' cm'); self.sp_h.setDecimals(1)
        self.sp_dpi = QSpinBox(); self.sp_dpi.setRange(72, 1200)
        self.sp_dpi.setSingleStep(50)
        self.sp_dpi.setToolTip('Dots per inch of PNG and TIFF files, and of anything '
                               'drawn as an image inside a vector file.')
        self.cb_fmt = QComboBox()
        for v, lbl in self.FORMATS:
            self.cb_fmt.addItem(lbl, v)
        self.chk_transparent = QCheckBox('Transparent background')
        self.sp_font = QDoubleSpinBox(); self.sp_font.setRange(0.4, 4.0)
        self.sp_font.setSingleStep(0.05); self.sp_font.setDecimals(2)
        self.sp_font.setToolTip('Multiplies every text size in the figure. '
                                '1.0 = the size used on screen.')
        self.sp_line = QDoubleSpinBox(); self.sp_line.setRange(0.3, 5.0)
        self.sp_line.setSingleStep(0.1); self.sp_line.setDecimals(2)
        self.sp_line.setToolTip('Multiplies every line width, the axes frame included.')
        self.sp_mark = QDoubleSpinBox(); self.sp_mark.setRange(0.3, 5.0)
        self.sp_mark.setSingleStep(0.1); self.sp_mark.setDecimals(2)
        self.sp_mark.setToolTip('Multiplies the size of the symbols (points, markers).')
        self.cb_leg = QComboBox()
        for v, lbl in LEGEND_MODES:
            self.cb_leg.addItem(lbl, v)
        self.cb_leg.setToolTip('Where the legend goes. A legend dragged in the preview '
                               'stays where it was put until a placement is chosen here.')
        self.cb_let = QComboBox()
        for v, lbl in LETTER_MODES:
            self.cb_let.addItem(lbl, v)
        self.cb_let.setToolTip('A, B, C, ... on the panels, top to bottom and left to right.')
        self.sp_legcol = QSpinBox(); self.sp_legcol.setRange(1, 6)
        self.sp_legsz = QDoubleSpinBox(); self.sp_legsz.setRange(0.3, 3.0)
        self.sp_legsz.setSingleStep(0.05); self.sp_legsz.setDecimals(2)
        self.sp_legsz.setToolTip('Multiplies the legend text only, on top of Text size ×.')
        for _w in (self.sp_w, self.sp_h, self.sp_dpi, self.sp_font,
                   self.sp_line, self.sp_mark, self.sp_legcol, self.sp_legsz):
            _w.setFixedWidth(96)

        def entry(label, w, words=''):
            lbl = QLabel(label + ':') if label else None
            return dict(w=w, lbl=lbl, wide=False,
                        text=' '.join((label, w.toolTip(), words)).lower())

        self._page_box = self._grid_box(QGroupBox('Page size and file'), [
            entry('Width', self.sp_w, 'page size cm'),
            entry('Height', self.sp_h, 'page size cm'),
            entry('Format', self.cb_fmt, 'pdf png svg eps tiff vector file'),
            entry('Resolution', self.sp_dpi, 'dpi'),
            dict(w=self.chk_transparent, lbl=None, wide=False,
                 text='transparent background file'),
        ])
        self._scale_box = self._grid_box(QGroupBox('Text, lines and symbols'), [
            entry('Text size ×', self.sp_font, 'font fonts scale'),
            entry('Line width ×', self.sp_line, 'lines thickness scale'),
            entry('Symbol size ×', self.sp_mark, 'markers points scale'),
        ])
        self._legend_box = self._grid_box(QGroupBox('Placement and size'), [
            dict(w=self.cb_leg, lbl=QLabel('Legend placement:'), wide=True,
                 text='legend placement position where ' + self.cb_leg.toolTip().lower()),
            entry('Legend columns', self.sp_legcol, 'legend'),
            entry('Legend text size ×', self.sp_legsz, 'legend font'),
        ])
        self._letters_entry = entry('Panel letters', self.cb_let, 'labels a b c abc')

        for w in (self.sp_w, self.sp_h, self.sp_font, self.sp_line,
                  self.sp_mark, self.sp_legcol, self.sp_legsz, self.sp_dpi):
            w.valueChanged.connect(self._ui_to_spec)
        self.cb_fmt.currentIndexChanged.connect(self._ui_to_spec)
        self.cb_leg.currentIndexChanged.connect(self._ui_to_spec)
        self.cb_let.currentIndexChanged.connect(self._ui_to_spec)
        self.chk_transparent.stateChanged.connect(self._ui_to_spec)
        self._page_group_title()

    def _panels_group(self):
        g = QGroupBox('Panels shown (top to bottom)')
        lay = QVBoxLayout(g)
        self._panel_rows = {}
        self._rows_box = QVBoxLayout()
        self._rows_box.setSpacing(2)
        lay.addLayout(self._rows_box)
        hint = QLabel('Height is relative: a panel with 2 is twice as tall '
                      'as one with 1.')
        hint.setWordWrap(True)
        hint.setStyleSheet('color:#888; font-size:11px;')
        lay.addWidget(hint)
        self._rebuild_panel_rows()
        g._entries = None                   # searched as a whole
        g._text = ' '.join(['panels top bottom order height', hint.text()]
                           + [d.label for d in self._panels_decl]).lower()
        return g

    def _rebuild_panel_rows(self):
        while self._rows_box.count():
            it = self._rows_box.takeAt(0)
            w = it.widget()
            if w:
                w.setParent(None)
        self._panel_rows = {}
        for i, p in enumerate(self.spec['panels']):
            decl = next((d for d in self._panels_decl if d.id == p['id']), None)
            if decl is None:
                continue
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(4)
            chk = QCheckBox(decl.label)
            chk.setChecked(bool(p['on']))
            chk.setEnabled(not decl.fixed)
            chk.stateChanged.connect(self._ui_to_spec)
            h.addWidget(chk, 1)
            h.addWidget(QLabel('height'))
            sp = QDoubleSpinBox()
            sp.setRange(0.1, 20.0)
            sp.setSingleStep(0.1)
            sp.setDecimals(1)
            sp.setValue(float(p['weight']))
            sp.setFixedWidth(60)
            sp.valueChanged.connect(self._ui_to_spec)
            h.addWidget(sp)
            up = QPushButton('↑')
            dn = QPushButton('↓')
            for b in (up, dn):
                b.setFixedWidth(26)
            up.setEnabled(i > 0)
            dn.setEnabled(i < len(self.spec['panels']) - 1)
            up.clicked.connect(lambda _c, k=i: self._move(k, -1))
            dn.clicked.connect(lambda _c, k=i: self._move(k, +1))
            h.addWidget(up)
            h.addWidget(dn)
            self._rows_box.addWidget(row)
            self._panel_rows[p['id']] = (chk, sp)

    def _option_box(self, name, opts):
        """A box with the options of one group, two controls per row."""
        entries, prev = [], ''
        for o in opts:
            e = self._option_entry(o)
            words = [name, o.label, o.tip or ''] + [t for _v, t in o.values]
            if o.label.strip().lower() == 'to':
                words.insert(0, prev)       # 'Age from … to …' is found as one
            prev = o.label
            e['text'] = ' '.join(words).lower()
            entries.append(e)
        return self._grid_box(QGroupBox(name), entries)

    def _option_entry(self, o):
        """The control (and label) of one host option."""
        if o.kind == 'bool':
            w = QCheckBox(o.label)
            w.stateChanged.connect(self._ui_to_spec)
            lbl = None
        elif o.kind == 'choice':
            w = QComboBox()
            for v, t in o.values:
                w.addItem(t, v)
            w.currentIndexChanged.connect(self._ui_to_spec)
            lbl = QLabel(o.label + ':')
        elif o.kind == 'text':
            w = QLineEdit()
            if o.placeholder:
                w.setPlaceholderText(o.placeholder)
            w.textChanged.connect(self._ui_to_spec)
            lbl = QLabel(o.label + ':')
        elif o.kind == 'colour':
            w = ColourButton(o.label)
            w.changed.connect(self._ui_to_spec)
            lbl = QLabel(o.label + ':')
        elif o.kind == 'int':
            w = QSpinBox()
            w.setRange(int(o.lo), int(o.hi))
            if o.placeholder:
                w.setSpecialValueText(o.placeholder)
            w.valueChanged.connect(self._ui_to_spec)
            lbl = QLabel(o.label + ':')
        else:
            w = QDoubleSpinBox()
            w.setRange(o.lo, o.hi)
            w.setSingleStep(o.step)
            w.valueChanged.connect(self._ui_to_spec)
            lbl = QLabel(o.label + ':')
        if o.tip:
            w.setToolTip(o.tip)
            if lbl is not None:
                lbl.setToolTip(o.tip)
        if o.width:
            w.setFixedWidth(o.width)
        elif o.kind in ('float', 'int', 'text', 'colour') and not o.wide:
            w.setFixedWidth(96)
        self._opt_widgets[o.id] = (w, lbl) if lbl is not None else (w,)
        # explicitly wide fields, and combos with long entries, get a row to
        # themselves; everything else pairs up two per row
        wide = o.wide or (o.kind == 'choice'
                          and max(len(t) for _v, t in o.values) > 22)
        return dict(w=w, lbl=lbl, wide=wide)

    def _grid_box(self, box, entries):
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)
        grid.setContentsMargins(8, 6, 8, 6)
        grid.setColumnStretch(4, 1)         # spare width: after the controls
        for e in entries:
            e['shown'] = True
            e['text'] = (e.get('text', '') + ' ' + box.title()).lower()
        box._entries = entries
        self._pack(box)
        return box

    @staticmethod
    def _pack(box):
        """Lay out the box's controls that are shown (all of them, or the
        ones a search found), two per row; a wide one takes a row."""
        grid = box.layout()
        while grid.count():
            grid.takeAt(0)                  # the widgets stay in the box
        row = cell = 0
        for e in box._entries:
            w, lbl = e['w'], e['lbl']
            if not e['shown']:
                for x in (w, lbl):
                    if x is not None:
                        x.setHidden(True)
                continue
            if e['wide']:
                if cell % 2:
                    row += 1
                    cell = 0
                if lbl is not None:
                    grid.addWidget(lbl, row, 0)
                    grid.addWidget(w, row, 1, 1, 4)
                else:
                    grid.addWidget(w, row, 0, 1, 5)
                row += 1
                cell = 0
            else:
                c = cell % 2
                if lbl is None:             # checkbox spans label + field
                    grid.addWidget(w, row, c * 2, 1, 2)
                else:
                    grid.addWidget(lbl, row, c * 2)
                    grid.addWidget(w, row, c * 2 + 1)
                cell += 1
                if cell == 2:
                    cell = 0
                    row += 1
            for x in (w, lbl):
                if x is not None:
                    x.setHidden(False)

    def _filter(self, text):
        """Show only the settings whose name, explanation or box has all the
        words typed; the side list counts what each section has left."""
        words = text.lower().split()
        first = None
        for row, key in enumerate(self._nav_keys):
            title, boxes = self._sections[key]
            n = 0
            for b in boxes:
                if b._entries is None:
                    k = int(all(x in b._text for x in words))
                else:
                    k = 0
                    for e in b._entries:
                        e['shown'] = all(x in e['text'] for x in words)
                        k += e['shown']
                    self._pack(b)
                b.setVisible(k > 0)
                n += k
            item = self.nav.item(row)
            item.setText(f'{title}  ({n})' if words else title)
            on = n > 0 or not words
            item.setFlags(item.flags() | Qt.ItemIsEnabled if on
                          else item.flags() & ~Qt.ItemIsEnabled)
            if on and first is None:
                first = row
        cur = self.nav.currentRow()
        if first is not None and not (self.nav.item(cur).flags() & Qt.ItemIsEnabled):
            self.nav.setCurrentRow(first)

    # ── state <-> widgets ────────────────────────────────────────────────
    def _spec_to_ui(self):
        self._building = True
        s = self.spec
        w_cm, h_cm = page_size_cm(s, self._page)
        self.sp_w.setValue(w_cm)
        self.sp_h.setValue(h_cm)
        self.sp_dpi.setValue(int(s['dpi']))
        i = self.cb_fmt.findData(s['fmt'])
        self.cb_fmt.setCurrentIndex(max(0, i))
        self.chk_transparent.setChecked(bool(s.get('transparent')))
        self.cb_style.setCurrentIndex(max(0, self.cb_style.findData(s.get('style', 'simplar'))))
        self.cb_let.setCurrentIndex(max(0, self.cb_let.findData(s.get('letters', 'off'))))
        ps = page_spec(s, self._page)
        self.sp_font.setValue(ps['font_scale'])
        self.sp_line.setValue(ps['line_scale'])
        self.sp_mark.setValue(ps['marker_scale'])
        i = self.cb_leg.findData(ps.get('legend', 'auto'))
        self.cb_leg.setCurrentIndex(max(0, i))
        self.sp_legcol.setValue(int(ps.get('legend_cols', 1)))
        self.sp_legsz.setValue(float(ps.get('legend_scale') or 1.0))
        self._rebuild_panel_rows()
        for o in self._options_decl:
            w = self._opt_widgets[o.id][0]
            v = s['options'].get(o.id, o.default)
            if o.kind == 'bool':
                w.setChecked(bool(v))
            elif o.kind == 'choice':
                j = w.findData(v)
                w.setCurrentIndex(max(0, j))
            elif o.kind == 'text':
                w.setText('' if v is None else str(v))
            elif o.kind == 'colour':
                w.set_value(v or '')
            elif o.kind == 'int':
                w.setValue(int(v) if str(v).isdigit() else int(o.lo))
            else:
                w.setValue(float(v))
        self._building = False
        self._sync_option_rows()

    def _on_style(self, *_a):
        """A design chosen: the switches that belong to it take its values (or
        their defaults, for a design that names none); the rest stay as set."""
        if self._building:
            return
        style = self.cb_style.currentData()
        self.spec['style'] = style
        for o in self._options_decl:
            if o.styles:
                self.spec['options'][o.id] = o.styles.get(style, o.default)
        self._spec_to_ui()
        self._queue()

    def _ui_to_spec(self, *_a):
        if self._building:
            return
        s = self.spec
        if self._page == 1:
            s['p2_width_cm'] = self.sp_w.value()
            s['p2_height_cm'] = self.sp_h.value()
        else:
            s['width_cm'] = self.sp_w.value()
            s['height_cm'] = self.sp_h.value()
        s['dpi'] = self.sp_dpi.value()
        s['fmt'] = self.cb_fmt.currentData()
        s['transparent'] = self.chk_transparent.isChecked()
        s['letters'] = self.cb_let.currentData()
        pre = 'p2_' if self._page == 1 else ''
        s[pre + 'font_scale'] = self.sp_font.value()
        s[pre + 'line_scale'] = self.sp_line.value()
        s[pre + 'marker_scale'] = self.sp_mark.value()
        if page_spec(s, self._page).get('legend', 'auto') != self.cb_leg.currentData():
            s[pre + 'legend_xy'] = {}        # a placement chosen: undo the dragging
        s[pre + 'legend'] = self.cb_leg.currentData()
        s[pre + 'legend_cols'] = self.sp_legcol.value()
        s[pre + 'legend_scale'] = self.sp_legsz.value()
        for p in s['panels']:
            row = self._panel_rows.get(p['id'])
            if row:
                p['on'] = row[0].isChecked()
                p['weight'] = row[1].value()
        before = dict(s['options'])
        for o in self._options_decl:
            w = self._opt_widgets[o.id][0]
            if o.kind == 'bool':
                s['options'][o.id] = w.isChecked()
            elif o.kind == 'choice':
                s['options'][o.id] = w.currentData()
            elif o.kind == 'text':
                s['options'][o.id] = w.text()
            else:                                   # numbers and colours
                s['options'][o.id] = w.value()
        self._apply_follows(before)
        self._sync_option_rows()
        self._queue()

    def _apply_follows(self, before):
        """Refill the fields that follow an option which was just switched
        (see Option.follows).  Leaving the free value stashes the fields;
        coming back to it untouched restores them."""
        opts = self.spec['options']
        stash = self.__dict__.setdefault('_follow_stash', {})
        for o in self._options_decl:
            fl = getattr(o, 'follows', None)
            if not fl or o.kind != 'text':
                continue
            src, table = fl
            old, new = before.get(src), opts.get(src)
            if old == new:
                continue
            cur = opts.get(o.id, '')
            if new in table:
                if old not in table:
                    stash[o.id] = cur            # what was typed, kept for later
                val = table[new]
            elif old in table and cur == table[old] and o.id in stash:
                val = stash.pop(o.id)            # back to typed, nothing edited
            else:
                continue
            opts[o.id] = val
            w = self._opt_widgets[o.id][0]
            self._building = True
            try:
                w.setText('' if val is None else str(val))
            finally:
                self._building = False

    def _sync_option_rows(self):
        """Grey out options whose 'depends' condition is not met."""
        for o in self._options_decl:
            if not o.depends:
                continue
            dep_id, dep_val = o.depends
            cur = self.spec['options'].get(dep_id)
            ok = bool(cur) if dep_val is True else (cur == dep_val)
            for w in self._opt_widgets[o.id]:
                w.setEnabled(ok)

    def _move(self, idx, step):
        ps = self.spec['panels']
        j = idx + step
        if 0 <= j < len(ps):
            ps[idx], ps[j] = ps[j], ps[idx]
            self._rebuild_panel_rows()
            self._queue()

    def _on_section(self, row):
        """A section chosen.  With a second page, a section that only holds
        settings of one page shows that page in the preview."""
        if row < 0:
            return
        self.stack.setCurrentIndex(row)
        if self._extra_render is None:
            return
        want = {'page2': 1, 'page': None, 'legend': None}.get(self._nav_keys[row], 0)
        if want is not None and want != self._page:
            self.page_sel.setCurrentIndex(want)      # -> _on_page_sel -> _on_page

    def _on_page_sel(self, idx):
        self._on_page(idx)

    def _on_page(self, idx):
        idx = int(idx)
        if idx == self._page:
            return
        self._page = idx
        if self._page == 1 and not self.spec.get('p2_width_cm'):
            # page 2 starts out the same size as page 1, then goes its own way
            self.spec['p2_width_cm'] = self.spec['width_cm']
            self.spec['p2_height_cm'] = self.spec['height_cm']
        self._building = True
        ps = page_spec(self.spec, self._page)
        w, h = page_size_cm(self.spec, self._page)
        self.sp_w.setValue(w)
        self.sp_h.setValue(h)
        self.sp_font.setValue(ps['font_scale'])
        self.sp_line.setValue(ps['line_scale'])
        self.sp_mark.setValue(ps['marker_scale'])
        self.cb_leg.setCurrentIndex(max(0, self.cb_leg.findData(ps.get('legend', 'auto'))))
        self.sp_legcol.setValue(int(ps.get('legend_cols', 1)))
        self.sp_legsz.setValue(float(ps.get('legend_scale') or 1.0))
        self._building = False
        self._page_group_title()
        self._queue()

    def _page_group_title(self):
        """With a second page, the per-page boxes say which page they set."""
        if getattr(self, '_page_box', None) is None:
            return
        tag = '' if self._extra_render is None else f'  ·  page {self._page + 1}'
        for b, t in ((self._page_box, 'Page size and file'),
                     (self._scale_box, 'Text, lines and symbols'),
                     (self._legend_box, 'Placement and size')):
            b.setTitle(t + tag)

    # ── preview ──────────────────────────────────────────────────────────
    def _queue(self):
        self._timer.start(140)

    def _refresh_preview(self):
        w_in, h_in = figsize(self.spec, self._page)
        box = self.preview.size()
        # render at screen resolution, then scale the image to the label
        dpi = max(30.0, min(160.0,
                            min(box.width() / max(w_in, 0.1),
                                box.height() / max(h_in, 0.1))))
        fig = Figure(figsize=(w_in, h_in), dpi=dpi, facecolor='white')
        second = self._page == 1 and self._extra_render is not None
        try:
            if second:
                self._extra_render(fig, page_spec(self.spec, 1))
            else:
                self._render(fig, self.spec)
            extra_note = ''
            if second:
                opts = self.spec.get('options', {})
                on = ((self._extra_page_flag and opts.get(self._extra_page_flag))
                      or (self._extra_flag and opts.get(self._extra_flag)))
                names = [f'"{o.label}"' for o in self._options_decl
                         if o.id in (self._extra_page_flag, self._extra_flag)]
                extra_note = ('' if on else
                              '   ·   not exported yet: tick '
                              + (' or '.join(names) or 'it on its tab'))
            ok = True
        except Exception as e:                      # never kill the dialog
            fig.clear()
            ax = fig.add_subplot(111)
            ax.axis('off')
            ax.text(0.5, 0.5, f'Preview failed:\n{e}', ha='center', va='center',
                    fontsize=9, color='#c0392b', wrap=True)
            self.note.setText('')
            ok = False
        # go through the same save path as the export, so the preview shows
        # the file as it will be written (fitted to the page size)
        FigureCanvasAgg(fig)
        finish_figure(fig, self.spec, 1 if second else 0)
        fbox, fits = fit_to_page(fig, self.spec, 1 if second else 0)
        if ok:
            self.note.setText(self._size_note(fig, fbox, fits) + extra_note)
        buf = io.BytesIO()
        tr = bool(self.spec.get('transparent'))
        fig.savefig(buf, format='png', dpi=dpi, facecolor='none' if tr else 'white',
                    transparent=tr, bbox_inches=fbox)
        img = QImage.fromData(buf.getvalue(), 'PNG')
        if tr:
            img = _on_checkerboard(img)
        pm = QPixmap.fromImage(img)
        # the tight bounding box can come out larger than the space we have;
        # scale it down so the whole page is always visible
        if pm.width() > box.width() or pm.height() > box.height():
            pm = pm.scaled(box.width(), box.height(),
                           Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview.setPixmap(pm)
        self._preview_map(fig, dpi, pm, img.width())

    # ── dragging a legend in the preview ─────────────────────────────────
    def _preview_map(self, fig, dpi, pm, w_img):
        """Where the legends of the preview are on the label, to drag them."""
        self._pv = None
        try:
            r = fig.canvas.get_renderer()
            tb = getattr(fig, '_figexp_box', None) or fig.get_tightbbox(r).padded(PAD_IN)
            k = pm.width() / max(w_img, 1)
            ox = (self.preview.width() - pm.width()) / 2
            oy = (self.preview.height() - pm.height()) / 2

            def to_label(xd, yd):          # display px -> label px
                return (ox + (xd / dpi - tb.x0) * dpi * k,
                        oy + (tb.y1 - yd / dpi) * dpi * k)
            legs = []
            for i, ax, lg in _legends(fig):
                bb = lg.get_window_extent(r)
                x0, y0 = to_label(bb.x0, bb.y1)
                x1, y1 = to_label(bb.x1, bb.y0)
                legs.append((i, ax, bb, QRectF(x0, y0, x1 - x0, y1 - y0)))
            self._pv = dict(k=k, pm=pm, legs=legs)
        except Exception:
            self._pv = None

    def _leg_at(self, pos):
        for leg in reversed((self._pv or {}).get('legs', [])):
            if leg[3].contains(pos.x(), pos.y()):
                return leg
        return None

    def eventFilter(self, obj, ev):
        if obj is not getattr(self, 'preview', None) or self._pv is None:
            return super().eventFilter(obj, ev)
        t = ev.type()
        if t == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            leg = self._leg_at(ev.pos())
            if leg is not None:
                self._drag = (leg, ev.pos())
                self.preview.setCursor(Qt.ClosedHandCursor)
                return True
        elif t == QEvent.MouseMove:
            if self._drag is not None:
                (_i, _ax, _bb, rect), p0 = self._drag
                pm = QPixmap(self._pv['pm'])
                qp = QPainter(pm)
                ox = (self.preview.width() - pm.width()) / 2
                oy = (self.preview.height() - pm.height()) / 2
                qp.setPen(QPen(QColor('#2a6fdb'), 1.5, Qt.DashLine))
                qp.drawRect(rect.translated(ev.pos().x() - p0.x() - ox,
                                            ev.pos().y() - p0.y() - oy))
                qp.end()
                self.preview.setPixmap(pm)
                return True
            if self._leg_at(ev.pos()) is not None:
                self.preview.setCursor(Qt.OpenHandCursor)
            else:
                self.preview.unsetCursor()
        elif t == QEvent.MouseButtonRelease and self._drag is not None:
            (i, ax, bb, _rect), p0 = self._drag
            self._drag = None
            self.preview.unsetCursor()
            dx, dy = ev.pos().x() - p0.x(), ev.pos().y() - p0.y()
            if abs(dx) + abs(dy) < 3:
                self.preview.setPixmap(self._pv['pm'])
                return True
            k = self._pv['k']
            x, y = ax.transAxes.inverted().transform((bb.x0 + dx / k, bb.y1 - dy / k))
            key = 'p2_legend_xy' if self._page == 1 else 'legend_xy'
            xy = dict(self.spec.get(key) or {})
            xy[str(i)] = [round(float(x), 4), round(float(y), 4)]
            self.spec[key] = xy
            self._queue()
            return True
        return super().eventFilter(obj, ev)

    def _size_note(self, fig, box, fits):
        """File and plot-area size for the note under the preview.

        The file is the Width × Height set (fit_to_page); the plot area (the
        frame of the panels) is what is left after the labels and legends.
        When those alone need more room, the note says how large the file
        will be instead."""
        dpi = int(self.spec.get('dpi', 1200))
        pw, ph = page_size_cm(self.spec, self._page)
        fw, fh = box.width * CM_PER_IN, box.height * CM_PER_IN
        if fits:
            txt = f'file {pw:.1f} × {ph:.1f} cm'
        else:
            txt = (f'does not fit {pw:.1f} × {ph:.1f} cm: the labels and legend '
                   f'need {fw:.1f} × {fh:.1f} cm, so the file will be that size')
        try:
            w_in, h_in = fig.get_size_inches()
            boxes = [a.get_position() for a in fig.axes if a.get_visible()]
            if boxes:
                x0 = min(b.x0 for b in boxes); x1 = max(b.x1 for b in boxes)
                y0 = min(b.y0 for b in boxes); y1 = max(b.y1 for b in boxes)
                txt += (f'  ·  plot area {(x1 - x0) * w_in * CM_PER_IN:.1f} × '
                        f'{(y1 - y0) * h_in * CM_PER_IN:.1f} cm')
        except Exception:
            pass
        txt += (f'  ·  {int(round(box.width * dpi))} × '
                f'{int(round(box.height * dpi))} px at {dpi} dpi')
        try:
            if labels_overlap(fig):
                txt += '  ·  labels overlap: set a larger size or smaller text'
        except Exception:
            pass
        return txt

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._queue()

    # ── presets ──────────────────────────────────────────────────────────
    def _presets(self):
        return self._store.get(self._pkey, {}).get('presets', {})

    def _refresh_presets(self, select=None):
        """List the shared presets; one saved from another figure type is
        marked with that type."""
        self.preset_sel.clear()
        # blank first entry: the dialog opens on the last-used settings, which
        # need not be any preset; choosing a preset applies it at once
        self.preset_sel.addItem('', '')
        for name, pres in sorted(self._presets().items()):
            kind = pres.get('kind', self._pkey)
            shown = (name if kind == self._key
                     else f"{name}   [{KIND_LABELS.get(kind, kind)}]")
            self.preset_sel.addItem(shown, name)
        if select is not None:
            i = self.preset_sel.findData(select)
            if i >= 0:
                self.preset_sel.setCurrentIndex(i)

    def _current_preset(self):
        return self.preset_sel.currentData() or ''

    def _load_preset(self):
        name = self._current_preset()
        pres = self._presets().get(name)
        if not pres:
            return
        self.spec = _merge(pres, self._panels_decl, self._options_decl)
        self._spec_to_ui()
        self._queue()

    def _save_preset(self):
        name, ok = QInputDialog.getText(self, 'Save preset', 'Preset name:',
                                        text=self._current_preset())
        if not ok or not name.strip():
            return
        pres = self._spec_to_store()
        pres['kind'] = self._key
        if self._snapshot is not None:
            try:
                fill = self._snapshot(copy.deepcopy(self.spec)) or {}
            except Exception:
                fill = {}
            for k, v in fill.items():
                if k in pres['options'] and not str(pres['options'][k]).strip():
                    pres['options'][k] = v
        self._store, ok = _update_store(
            lambda st: st.setdefault(self._pkey, {}).setdefault('presets', {})
            .__setitem__(name.strip(), pres))
        if not ok:
            QMessageBox.warning(self, 'Presets',
                                'Could not write the preset file.')
            return
        self._refresh_presets(select=name.strip())

    def _import_presets(self):
        """Add the presets of a presets file (same layout as the presets file
        SimplAr keeps) to this computer's; one of the same name is replaced."""
        path, _ = dfold.get_open_file_name(self, 'Import presets', '',
                                           'Presets (*.json);;All (*)')
        if not path:
            return
        try:
            with open(path, encoding='utf-8') as f:
                data = json.load(f)
            items = [(pres.get('kind', key), name, pres)
                     for key, host in data.items() if isinstance(host, dict)
                     for name, pres in (host.get('presets') or {}).items()]
        except Exception as e:
            QMessageBox.warning(self, 'Presets', f'Could not read the presets:\n{e}')
            return
        if not items:
            QMessageBox.information(self, 'Presets', 'There are no presets in that file.')
            return

        def add(st):
            for kind, name, pres in items:
                st.setdefault(_preset_group(kind)[0], {}).setdefault(
                    'presets', {})[name] = pres
        self._store, ok = _update_store(add)
        if not ok:
            QMessageBox.warning(self, 'Presets', 'Could not write the preset file.')
            return
        self._refresh_presets()
        QMessageBox.information(self, 'Presets', f'{len(items)} preset(s) imported.')

    def _delete_preset(self):
        name = self._current_preset()
        if name in self._presets():
            self._store, _ = _update_store(
                lambda st: st.get(self._pkey, {}).get('presets', {}).pop(name, None))
            self._refresh_presets()

    def _reset(self):
        self.spec = default_spec(self._panels_decl, self._options_decl)
        self.spec.update(self._defaults)
        self._spec_to_ui()
        self._queue()

    def _spec_to_store(self):
        """The spec as saved: everything shown in the dialog (page, text,
        legend, panels, titles, names, axis ranges ...) plus, for the
        per-sample fields, which sample each value belongs to."""
        out = copy.deepcopy(self.spec)
        out['idents'] = {o.id: o.ident for o in self._options_decl
                         if getattr(o, 'ident', None) is not None}
        return out

    def _remember(self):
        last = self._spec_to_store()
        self._store, _ = _update_store(
            lambda st: st.setdefault(self._key, {}).__setitem__('last', last))

    # ── saving ───────────────────────────────────────────────────────────
    def _export_batch(self):
        fmt = self.spec['fmt']
        opts = self.spec.get('options', {})
        one_pdf = bool(fmt == 'pdf' and self._batch_pdf_flag
                       and opts.get(self._batch_pdf_flag))
        if one_pdf:
            path, _ = dfold.get_save_file_name(
                self, 'Save figures', f'{self._name}.pdf', 'PDF (*.pdf)')
            if path and not os.path.splitext(path)[1]:
                path += '.pdf'
        else:
            path = dfold.get_existing_directory(
                self, 'Save the figures in this folder')
        if not path:
            return
        prog = QProgressDialog('Exporting…', 'Cancel', 0, 1, self)
        prog.setWindowTitle('Export')
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)

        def progress(i, n, label=''):
            prog.setMaximum(max(n, 1))
            prog.setValue(i)
            prog.setLabelText(label)
            QApplication.processEvents()
            return prog.wasCanceled()
        try:
            written = self._batch(copy.deepcopy(self.spec), path, progress)
        except Exception as e:
            prog.close()
            QMessageBox.critical(self, 'Export error', str(e))
            return
        prog.close()
        self._remember()
        shown = written[:14] + ([f'… and {len(written) - 14} more'] if len(written) > 14 else [])
        QMessageBox.information(
            self, 'Saved',
            ('Saved:\n' + '\n'.join(shown)) if written else 'Nothing was written.')

    def _export(self):
        if self._batch is not None:
            return self._export_batch()
        fmt = self.spec['fmt']
        opts = self.spec.get('options', {})
        want_page = bool(self._extra_page_flag and opts.get(self._extra_page_flag))
        want_file = bool(self._extra_flag and opts.get(self._extra_flag))
        path, _ = dfold.get_save_file_name(
            self, 'Save figure', f'{self._name}.{fmt}',
            f'{fmt.upper()} (*.{fmt});;All files (*)')
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += '.' + fmt
        note = ''
        try:
            fig = Figure(figsize=figsize(self.spec), facecolor='white')
            self._render(fig, self.spec)
            fig2 = None
            if self._extra_render is not None and (want_page or want_file):
                fig2 = Figure(figsize=figsize(self.spec, 1), facecolor='white')
                self._extra_render(fig2, page_spec(self.spec, 1))
            written, too_big = [], []
            if want_page and fig2 is not None and fmt == 'pdf':
                from matplotlib.backends.backend_pdf import PdfPages
                with matplotlib.rc_context(EDITABLE_TEXT), PdfPages(path) as pdf:
                    tr = bool(self.spec.get('transparent'))
                    for pg, f in enumerate((fig, fig2)):
                        finish_figure(f, self.spec, pg)
                        box, fits = fit_to_page(f, self.spec, pg)
                        if not fits:
                            too_big.append(box)
                        pdf.savefig(f, dpi=int(self.spec.get('dpi', 1200)),
                                    facecolor='none' if tr else 'white', transparent=tr,
                                    bbox_inches=box)
                written.append(path + '   (2 pages)')
            else:
                if want_page and fmt != 'pdf':
                    note = ('\nA second page needs the PDF format; '
                            f'the {self._extra_label.lower()} was written as its own '
                            'file instead.')
                    want_file = True
                if not save_figure(fig, path, self.spec):
                    too_big.append(fig._figexp_box)
                written.append(path)
            if want_file and fig2 is not None and not (want_page and fmt == 'pdf'):
                base, ext = os.path.splitext(path)
                p2 = f'{base}_{self._extra_suffix}{ext}'
                if not save_figure(fig2, p2, self.spec, page=1):
                    too_big.append(fig2._figexp_box)
                written.append(p2)
        except Exception as e:
            QMessageBox.critical(self, 'Export error', str(e))
            return
        for b in too_big:
            note += (f'\nThe labels and legend did not fit the size set, so a '
                     f'file is {b.width * CM_PER_IN:.1f} × {b.height * CM_PER_IN:.1f} cm.')
        self._remember()
        QMessageBox.information(self, 'Saved',
                                'Saved:\n' + '\n'.join(written) + note)

    def reject(self):
        self._remember()
        super().reject()
