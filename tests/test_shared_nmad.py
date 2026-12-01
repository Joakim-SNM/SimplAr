"""Shared NMAD in the Age distribution tool: samples set to NMAD rejection can
test their analyses against one median and NMAD taken from all of their ages
together (one ash measured in several labs or irradiations), while each sample
keeps its own J and weighted mean.

Run:  QT_QPA_PLATFORM=offscreen python tests/test_shared_nmad.py
"""
import os
import sys
import json
import tempfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('SIMPLAR_DATA_DIR', tempfile.mkdtemp())
os.environ.setdefault('SIMPLAR_STANDARDS_FILE', os.path.join(tempfile.mkdtemp(), 'standards.json'))
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import importlib.util
import numpy as np
from PyQt5.QtWidgets import QApplication, QMessageBox

app = QApplication.instance() or QApplication([])
for _n in ('information', 'warning', 'critical'):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: 0))

spec = importlib.util.spec_from_file_location(
    'ad_shared', os.path.join(ROOT, '5_age_distribution', 'age_distribution.py'))
ad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ad)


def ok(what):
    print(f'  ok  {what}')


def own_mask(s):
    """The sample's rejection on its own median and NMAD."""
    return ad.nmad_rejection(s.ages, s.nmad_thresh)


rng = np.random.default_rng(7)
# a precise dataset with a few older grains, and an imprecise one with more
prec = np.r_[55.30 + 0.03 * rng.standard_normal(40), 55.80, 55.85, 55.90, 55.95]
impr = np.r_[55.30 + 0.20 * rng.standard_normal(30), 55.65, 55.70, 55.72, 55.75, 55.78]

# --- the statistics themselves -------------------------------------------
med, nmad = ad.nmad_stats(prec)
assert abs(med - np.median(prec)) < 1e-15
assert abs(nmad - 1.4826 * np.median(np.abs(prec - med))) < 1e-15
assert np.array_equal(ad.nmad_rejection(prec, 2.5),
                      ad.nmad_rejection(prec, 2.5, ad.nmad_stats(prec)))
ok('nmad_rejection with its own statistics is unchanged')

# --- the window ----------------------------------------------------------
w = ad.ProbabilityWindow()
for sm in list(w.samples):
    w.remove_sample(sm)
a = w.add_sample(); a.name = 'Precise'; a.set_ages(prec, np.full(len(prec), 0.03))
b = w.add_sample(); b.name = 'Imprecise'; b.set_ages(impr, np.full(len(impr), 0.20))
small = w.add_sample(); small.name = 'Two grains'; small.set_ages([55.31, 56.4], [0.1, 0.1])
none_ = w.add_sample(); none_.name = 'No rejection'; none_.set_ages([55.3, 57.0, 55.32], [0.1] * 3)
plat = w.add_sample(); plat.name = 'Plateau'; plat.is_plateau = True
plat.set_ages([55.28, 55.30, 55.33, 55.9], [0.05] * 4)
for s in (a, b, small, plat):
    s.reject = 'nmad'; s.nmad_thresh = 2.5; s.compute_auto()
none_.reject = 'none'; none_.compute_auto()
w.redraw()
per_sample = {s.name: s.mask().copy() for s in w.samples}
n_pool_own = w.pool()['n']
assert per_sample['Imprecise'][-5:].sum() >= 3, 'on its own NMAD the imprecise set keeps older grains'
assert per_sample['Two grains'].all(), 'fewer than three points: no rejection on their own'

w.cb_shared.setChecked(True)          # the checkbox drives the setting and redraws
assert w.shared_nmad
group = [a, b, small]
gm, gn = ad.nmad_stats(np.concatenate([s.ages for s in group]))
(sm_, sn_), n_all, n_s = w._shared_stats
assert (abs(sm_ - gm) < 1e-12 and abs(sn_ - gn) < 1e-12 and
        n_all == len(prec) + len(impr) + 2 and n_s == 3)
for s in group:
    assert s.shared_nmad is not None and s.reject_label() == 'nmad (shared)'
    assert np.array_equal(s.auto_mask, np.abs(s.ages - gm) <= s.nmad_thresh * gn), s.name
ok(f'one median ({gm:.4f} Ma) and NMAD ({gn:.4f} Ma) for the three NMAD samples')
assert not b.mask()[-5:].any(), 'the older grains of the imprecise set go on the shared window'
assert not small.mask()[1], 'a two-grain sample is judged on the shared window too'
ok('older grains the imprecise set kept on its own are now rejected')
for s in (none_, plat):
    assert s.shared_nmad is None and s.reject_label() in ('none', 'nmad')
    assert np.array_equal(s.mask(), per_sample[s.name]), s.name
ok('"none" and plateau samples keep their own rejection')
assert w.pool()['n'] < n_pool_own
rep = '\n'.join(w._pool_text(w.pool(), w._active()))
assert 'Shared NMAD rejection' in rep and 'Imprecise' in rep, rep
assert 'Samples (' in rep and all(s.name in rep for s in (a, b)), rep
assert 'Shared NMAD' in '\n'.join(w._sample_report_text(b))
ok('pool and sample reports state the shared median, NMAD and rejections')

# Exclude: out of the plot, the pool and the export, still in the shared NMAD
stats_before, n_before = w._shared_stats, w.pool()['n']
b_mask = b.mask().copy()
b.excluded = True
w.redraw()
assert w._shared_stats == stats_before and b.shared_nmad is not None
assert np.array_equal(b.mask(), b_mask), 'its own rejection is unchanged'
assert b not in w._active_all() and w.pool()['n'] == n_before - int(b_mask.sum())
d0 = tempfile.mkdtemp()
pcsv = os.path.join(d0, 'x.csv')
ad.dfold.get_save_file_name = lambda *a_, **k: (pcsv, '')
w.export_csv()
txt = open(pcsv, encoding='utf-8-sig').read()
assert 'Imprecise' not in txt and 'Precise' in txt, 'only the samples not excluded are exported'
b.excluded = False
w.redraw()
assert w.pool()['n'] == n_before
ok('an excluded sample keeps its place in the shared NMAD but leaves the pool and the export')

# a disabled sample leaves the group and returns to its own NMAD
small.enabled = False
w.redraw()
assert small.shared_nmad is None and np.array_equal(small.mask(), own_mask(small))
small.enabled = True
w.redraw()
ok('a disabled sample leaves the group')

# session round trip
d = tempfile.mkdtemp()
p = os.path.join(d, 'shared.arprob')
ad.dfold.get_save_file_name = lambda *a_, **k: (p, '')
w.save_session()
assert json.load(open(p, encoding='utf-8'))['shared_nmad'] is True
w2 = ad.ProbabilityWindow()
ad.dfold.get_open_file_name = lambda *a_, **k: (p, '')
w2.load_session()
assert w2.shared_nmad and w2.cb_shared.isChecked()
for s, s2 in zip(w.samples, w2.samples):
    assert np.array_equal(s.mask(), s2.mask()), s.name
ok('the session keeps Shared NMAD and gives the same rejections')

# off again: every sample back on its own median and NMAD
w.cb_shared.setChecked(False)
for s in w.samples:
    assert s.shared_nmad is None
    assert np.array_equal(s.mask(), per_sample[s.name]), s.name
assert w._shared_stats is None and w.pool()['n'] == n_pool_own
ok('switched off, every sample is back on its own rejection')
print('all shared NMAD tests passed')
