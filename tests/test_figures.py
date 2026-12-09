"""The export dialog and both hosts render without touching the screen view.

Run:  QT_QPA_PLATFORM=offscreen python tests/test_figures.py
"""
import copy, importlib.util, os, sys, tempfile
import numpy as np
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('SIMPLAR_DATA_DIR', tempfile.mkdtemp())
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from PyQt5.QtWidgets import QApplication
from matplotlib.figure import Figure
import export
from synthetic_data import load_ratios, CFG_R
from synthetic_data import plateau_steps

app = QApplication.instance() or QApplication([])


def load(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def load_demo(w, title='synthetic'):
    """Put the synthetic step-heating experiment into a Plateau window."""
    w.raw_steps = plateau_steps()
    w.title_edit.setText(title)
    w._update_all()


def render(win, spec, what):
    fig = Figure(figsize=export.figsize(spec), facecolor='white')
    win._export_render(fig, spec)
    n = len([a for a in fig.axes])
    print(f'  ok  {what:<52} {n} axes')
    return fig


def test_plateau():
    print('Plateau: panel switches, K/Ca and content toggles')
    pl = load('4_plateau_isochron/plateau_isochron.py', 'pl')
    w = pl.PlateauWindow()
    load_demo(w)
    base = export.default_spec(w._export_panels(), w._export_options())
    render(w, base, 'three panels (default)')
    s = copy.deepcopy(base)
    for p in s['panels']:
        p['on'] = p['id'] in ('cak', 'age')
    s['options']['cak_mode'] = 'kca'
    f = render(w, s, 'K/Ca + age spectrum')
    labels = [a.get_ylabel() for a in f.axes]
    assert 'K/Ca' in labels, labels
    s = copy.deepcopy(base)
    for p in s['panels']:
        p['on'] = p['id'] == 'age'
    s['options']['iso_inset'] = True
    render(w, s, 'age spectrum with isochron inset')
    s = copy.deepcopy(base)
    s['options'].update(show_title=False, show_step_labels=False,
                        show_int_age=False, show_err_box=False,
                        show_bracket=False)
    f = render(w, s, 'everything optional switched off')
    assert not f.axes[0].get_title()
    ax_age = [a for a in f.axes if a.get_ylabel().startswith('Apparent')][0]
    assert not [t for t in ax_age.texts if t.get_text().strip()], \
        'content switches left text on the age panel'
    # the screen canvas must be untouched by all of that
    w._do_redraw()
    assert len(w.canvas.fig.axes) == 3, len(w.canvas.fig.axes)
    print('  ok  on-screen canvas still has its three panels')


def test_probability():
    print('Age distribution: element switches and legend placement')
    pp = load('5_age_distribution/age_distribution.py', 'pp')
    R, sR, _F, _sF = load_ratios()
    w = pp.ProbabilityWindow()
    for sm in list(w.samples):
        w.remove_sample(sm)
    for nm, sl in (('A', slice(0, 20)), ('B', slice(20, None))):
        s = w.add_sample(); s.name = nm; s.input_mode = 'ratio'; s.reject = 'none'
        s.j_cfg.update(CFG_R)
        s.r_vals = np.array(R[sl]); s.r_uncs = np.array(sR[sl]); s.recompute()
    base = export.default_spec(w._export_panels(), w._export_options())
    f = render(w, base, 'default')
    assert f.axes[0].get_legend() is not None
    s = copy.deepcopy(base); s['legend'] = 'off'
    f = render(w, s, 'legend off')
    assert f.axes[0].get_legend() is None
    s = copy.deepcopy(base); s['legend'] = 'outside'
    f = render(w, s, 'legend outside')
    assert f.axes[0].get_legend() is not None
    s = copy.deepcopy(base)
    s['options'].update(curve=False, fill=False, dashed=False)
    render(w, s, 'points only')
    s = copy.deepcopy(base); s['options']['points'] = False
    render(w, s, 'curves only')
    w.redraw()
    print('  ok  on-screen plot redrawn after export')


def test_dialog_and_presets():
    print('Dialog: preview, panel edits and preset round-trip')
    pl = load('4_plateau_isochron/plateau_isochron.py', 'pl')
    w = pl.PlateauWindow(); load_demo(w)
    dlg = export.FigureExportDialog(w, '_selftest', w._export_panels(),
                                    w._export_options(), w._export_render)
    dlg.show(); app.processEvents()
    dlg._refresh_preview()
    assert dlg.preview.pixmap() is not None and dlg.preview.pixmap().width() > 50
    dlg._panel_rows['p40'][0].setChecked(False)
    dlg._panel_rows['age'][1].setValue(3.5)
    dlg.sp_font.setValue(1.4)
    app.processEvents()
    on = {p['id']: p for p in dlg.spec['panels']}
    assert on['p40']['on'] is False and on['age']['weight'] == 3.5
    assert dlg.spec['font_scale'] == 1.4
    dlg._move(0, 1)
    assert [p['id'] for p in dlg.spec['panels']][:2] == ['cak', 'p40']
    store = export._load_store()
    store.setdefault('_selftest', {})['presets'] = {'T': copy.deepcopy(dlg.spec)}
    export._save_store(store)
    back = export._merge(export._load_store()['_selftest']['presets']['T'],
                         w._export_panels(), w._export_options())
    assert back['font_scale'] == 1.4
    assert [p['id'] for p in back['panels']][:2] == ['cak', 'p40']
    # choosing a preset in the list applies it; the list opens blank
    from PyQt5.QtWidgets import QInputDialog
    get_text = QInputDialog.getText
    try:
        for name, fs in (('small', 0.8), ('big', 1.6)):
            dlg.sp_font.setValue(fs); app.processEvents()
            QInputDialog.getText = staticmethod(lambda *a, n=name, **k: (n, True))
            dlg._save_preset()
    finally:
        QInputDialog.getText = get_text
    dlg._refresh_presets()
    assert dlg.preset_sel.itemData(0) == '' and dlg.preset_sel.currentIndex() == 0
    for name, fs in (('small', 0.8), ('big', 1.6), ('small', 0.8)):
        i = dlg.preset_sel.findData(name)
        dlg.preset_sel.setCurrentIndex(i); dlg.preset_sel.activated.emit(i)
        assert dlg.spec['font_scale'] == fs and dlg.sp_font.value() == fs, (name, dlg.spec['font_scale'])
    store = export._load_store(); store.pop('_selftest', None); export._save_store(store)
    # 1200 dpi by default; old settings at the old default 300 move up, a choice stays
    P, O = w._export_panels(), w._export_options()
    assert export.default_spec(P, O)['dpi'] == 1200
    assert export._merge({'dpi': 300}, P, O)['dpi'] == 1200
    assert export._merge({'dpi': 300, 'dpi_v': 2}, P, O)['dpi'] == 300
    assert export._merge({'dpi': 600}, P, O)['dpi'] == 600
    print('  ok  preview, edits, ordering and presets; choosing a preset applies it; 1200 dpi')



def test_legend_controls():
    print('Dialog: dragging a legend, legend text size, transparent background')
    from PyQt5.QtCore import QEvent, QPoint, Qt
    from PyQt5.QtGui import QMouseEvent
    import tempfile
    from matplotlib.figure import Figure
    from matplotlib.image import imread
    pp = load('5_age_distribution/age_distribution.py', 'pp')
    R, sR, _F, _sF = load_ratios()
    w = pp.ProbabilityWindow()
    for sm in list(w.samples):
        w.remove_sample(sm)
    s = w.add_sample(); s.name = 'A'; s.input_mode = 'ratio'; s.reject = 'none'
    s.j_cfg.update(CFG_R)
    s.r_vals = np.array(R); s.r_uncs = np.array(sR); s.recompute()
    dlg = export.FigureExportDialog(w, '_selftest', w._export_panels(),
                                    w._export_options(), w._export_render)
    dlg.show(); app.processEvents()
    dlg._refresh_preview()
    assert dlg._pv and dlg._pv['legs'], 'the preview knows where its legends are'
    i, _ax, bb0, r0 = dlg._pv['legs'][0]
    k0 = dlg._pv['k']
    p0 = QPoint(int(r0.center().x()), int(r0.center().y()))
    p1 = p0 + QPoint(-40, 30)

    def send(t, p, b=Qt.LeftButton):
        app.sendEvent(dlg.preview, QMouseEvent(t, p, b, b, Qt.NoModifier))
    send(QEvent.MouseButtonPress, p0)
    send(QEvent.MouseMove, p1, Qt.NoButton)
    send(QEvent.MouseButtonRelease, p1)
    assert str(i) in dlg.spec['legend_xy']
    dlg._refresh_preview()
    # it moved with the mouse (in figure units: the crop of the preview may change)
    _i, _ax, bb1, r1 = next(L for L in dlg._pv['legs'] if L[0] == i)
    dx, dy = (bb1.x0 - bb0.x0) * k0, (bb0.y1 - bb1.y1) * k0
    assert abs(dx + 40) < 2 and abs(dy - 30) < 2, (dx, dy)
    # dragged past the frame: the legend goes outside the plot
    send(QEvent.MouseButtonPress, p1)
    send(QEvent.MouseButtonRelease, p1 + QPoint(-int(r1.right()) - 60, 0))
    x, _y = dlg.spec['legend_xy'][str(i)]
    assert x < 0, x
    # a placement chosen in the list undoes the dragging
    dlg.cb_leg.setCurrentIndex(dlg.cb_leg.findData('inside-lr')); app.processEvents()
    assert dlg.spec['legend_xy'] == {}
    # legend text size, on its own
    sizes = []
    for f in (1.0, 1.5):
        dlg.sp_legsz.setValue(f); app.processEvents()
        fig = Figure(figsize=export.figsize(dlg.spec), facecolor='white')
        w._export_render(fig, dlg.spec)
        export.FigureCanvasAgg(fig)
        export.finish_figure(fig, dlg.spec)
        lg = export._legends(fig)[0][2]
        sizes.append((lg.get_texts()[0].get_fontsize(), fig.axes[0].xaxis.label.get_fontsize()))
    assert abs(sizes[1][0] / sizes[0][0] - 1.5) < 1e-6 and sizes[1][1] == sizes[0][1]
    # transparent: see-through file, checkerboard in the preview
    dlg.chk_transparent.setChecked(True); app.processEvents()
    with tempfile.TemporaryDirectory() as d:
        fig = Figure(figsize=export.figsize(dlg.spec), facecolor='white')
        w._export_render(fig, dlg.spec)
        export.save_figure(fig, os.path.join(d, 't.png'), dict(dlg.spec, dpi=60))
        assert imread(os.path.join(d, 't.png'))[2, 2, 3] == 0, 'corner is see-through'
    dlg._refresh_preview()
    im = dlg.preview.pixmap().toImage()
    assert im.pixelColor(im.width() - 3, 2).alpha() == 255
    dlg.close()
    store = export._load_store(); store.pop('_selftest', None); export._save_store(store)
    print('  ok  legend dragged (also outside the plot) and put back; legend text ×; transparent')



def test_panel_letters():
    print('Panel letters on every multi-panel figure')
    from matplotlib.figure import Figure
    pl = load('4_plateau_isochron/plateau_isochron.py', 'pl')
    w = pl.PlateauWindow(); load_demo(w)
    spec = export.default_spec(w._export_panels(), w._export_options())
    for p in spec['panels']:
        p['on'] = True
    for mode in ('tl', 'tr', 'out', 'off'):
        spec['letters'] = mode
        fig = Figure(figsize=export.figsize(spec), facecolor='white')
        w._export_render(fig, spec)
        export.FigureCanvasAgg(fig)
        export.finish_figure(fig, spec)
        pan = export.panel_axes(fig)
        got = [t.get_text() for a in pan for t in a.texts if len(t.get_text()) == 1
               and t.get_fontweight() == 'bold']
        want = [chr(65 + j) for j in range(len(pan))] if mode != 'off' else []
        assert len(pan) >= 2 and got == want, (mode, got, len(pan))
        tops = [a.get_position().y1 for a in pan]
        assert tops == sorted(tops, reverse=True), 'A at the top'
    print(f'  ok  plateau: {len(pan)} panels lettered top to bottom, in each place; off')


def _synthetic_window(pl):
    """A plateau window holding one synthetic aliquot with isochron data."""
    import math
    lam, J = 5.463e-10, 0.00271
    Rrad = (math.exp(lam * 55.3e6) - 1) / J
    steps = []
    for k in range(8):
        f = 0.2 + 0.1 * k
        ar39, ar40r = 1.0, Rrad
        ar36 = f * 0.01
        ar40 = ar40r + 295.5 * ar36
        steps.append(dict(label=chr(65 + k), power=k + 1.0, age=55.3 + 0.02 * k,
                          err1s=0.05, pct39Ar=12.5, caK=30.0 + k, err_cak=1.0,
                          pct40=100 * ar40r / ar40, r4039=Rrad,
                          err_r4039=Rrad * 0.002, j_val=J, j_err=J * 2e-4,
                          status='normal',
                          iso_ix=ar39 / ar36, iso_isx=ar39 / ar36 * 0.004,
                          iso_iy=ar40 / ar36, iso_isy=ar40 / ar36 * 0.004,
                          iso_iri=0.5,
                          iso_nx=ar39 / ar40, iso_nsx=ar39 / ar40 * 0.004,
                          iso_ny=ar36 / ar40, iso_nsy=ar36 / ar40 * 0.004,
                          iso_nri=0.1))
    w = pl.PlateauWindow()
    w.cfg['ageFluxMode'] = 'imported'
    w.raw_steps = steps
    w.title_edit.setText('Sample 2')
    w._update_all()
    return w


def test_isochron_variants():
    print('Isochron: inverse and normal, inset, own page')
    pl = load('4_plateau_isochron/plateau_isochron.py', 'pl2')
    w = _synthetic_window(pl)
    base = export.default_spec(w._export_panels(), w._export_options())
    for mode in ('inverse', 'normal'):
        s = copy.deepcopy(base); s['options']['iso_type'] = mode
        fig = Figure(figsize=(6.0, 5.0), facecolor='white')
        w._export_render_isochron_only(fig, s)
        txt = [t.get_text() for t in fig.findobj(lambda o: hasattr(o, 'get_text'))]
        assert not any('No isochron data' in t for t in txt if isinstance(t, str)), mode
        # an artist outside the axes would make the tight bounding box huge
        import io
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=60, bbox_inches='tight')
        from PIL import Image
        im = Image.open(buf)
        ratio = im.width / im.height
        assert 0.7 < ratio < 1.9, (mode, im.size)
        print(f'  ok  {mode:<8} isochron drawn, image {im.width}×{im.height}')
    s = copy.deepcopy(base); s['options']['iso_type'] = 'both'
    fig = Figure(figsize=(8.0, 4.0), facecolor='white')
    w._export_render_isochron_only(fig, s)
    assert len(fig.axes) == 2, 'both isochrons should share the page'
    assert {a.get_ylabel() for a in fig.axes} == {'\u00b3\u2076Ar/\u2074\u2070Ar',
                                                 '\u2074\u2070Ar/\u00b3\u2076Ar'}
    print('  ok  inverse and normal side by side on the isochron page')
    s = copy.deepcopy(base)
    for p in s['panels']:
        p['on'] = p['id'] == 'age'
    s['options'].update(iso_inset=True, iso_x=95, iso_y=95, iso_w=40, iso_h=42,
                        title='Renamed sample', y_min='55.15', y_max='55.60')
    # 'Main window' (default): the sample name in the main window wins over typed text
    fig = Figure(figsize=export.figsize(s), facecolor='white')
    w._export_render(fig, s)
    assert fig.axes[0].get_title() == w.title_edit.text(), fig.axes[0].get_title()
    s['options']['names_from'] = 'typed'
    fig = Figure(figsize=export.figsize(s), facecolor='white')
    w._export_render(fig, s)
    ax = fig.axes[0]
    assert ax.get_title() == 'Renamed sample', ax.get_title()
    assert abs(ax.get_ylim()[0] - 55.15) < 1e-9 and abs(ax.get_ylim()[1] - 55.60) < 1e-9
    assert len(ax.child_axes) == 1, 'inset missing'
    ins = ax.child_axes[0]
    stats = [t for t in ins.texts if 'MSWD' in t.get_text()]
    assert not stats, 'inset should not carry the statistics box'
    # asked for 95/95: it must still be pushed fully inside the panel frame
    x, y, bw, bh = ins.get_position().bounds
    host = ax.get_position().bounds
    assert x > host[0] and y > host[1]
    assert x + bw < host[0] + host[2] and y + bh < host[1] + host[3], \
        'the inset frame runs into the age-panel frame'
    assert len(ins.get_xticks()) <= 5 and len(ins.get_yticks()) <= 5
    print('  ok  inset inside the panel, few ticks, no stats box; title and range applied')
    # atmospheric reference (Lee et al. 2006) and the intercept switch
    s = copy.deepcopy(base)
    s['options'].update(iso_type='both', iso_atm=True)
    fig = Figure(figsize=(8.0, 4.0), facecolor='white')
    w._export_render_isochron_only(fig, s)
    inv = [a for a in fig.axes if a.get_ylabel().startswith('\u00b3\u2076')][0]
    nrm = [a for a in fig.axes if a.get_ylabel().startswith('\u2074\u2070')][0]
    for ax_, expect in ((inv, 1.0 / pl.ATM_40_36), (nrm, pl.ATM_40_36)):
        atm = [t for t in ax_.texts if 'atmospheric' in t.get_text()]
        assert len(atm) == 1, (ax_.get_ylabel(), len(atm))
        ys = [ln.get_ydata()[0] for ln in ax_.lines
              if ln.get_linestyle() != '-' and len(set(ln.get_ydata())) == 1]
        assert any(abs(y - expect) < 1e-9 for y in ys), (ax_.get_ylabel(), expect)
    assert 'iso_atm_value' not in {o.id for o in w._export_options()}
    print('  ok  atmospheric line at 298.56, once per diagram, no value field')
    # the trapped-argon label works with the statistics box off, and the box
    # switch must not change anything else about the diagram
    s = copy.deepcopy(base)
    s['options'].update(iso_stats=False, iso_init=True, iso_atm=True)
    fig = Figure(figsize=(6.5, 5.0), facecolor='white')
    w._export_render_isochron_only(fig, s)
    txt = [t.get_text() for t in fig.axes[0].texts]
    assert not any('MSWD' in t for t in txt), 'statistics box still drawn'
    assert any(t.startswith('\u2074\u2070Ar/\u00b3\u2076Ar\u2080 =') for t in txt), txt
    assert any('atmospheric' in t for t in txt), 'atmospheric caption missing'
    assert [t for t in txt if t in list('ABCDEFGH')], \
        'the stats-box switch should not remove the step labels'
    print('  ok  \u2074\u2070Ar/\u00b3\u2076Ar\u2080 label independent of the statistics box')
    s = copy.deepcopy(base); s['options']['iso_intercept'] = False
    fig = Figure(figsize=(6.0, 5.0), facecolor='white')
    w._export_render_isochron_only(fig, s)
    caps = [c for c in fig.axes[0].containers]
    assert not caps, 'intercept marker still drawn with the switch off'
    print('  ok  intercept marker can be switched off')
    # two-page PDF
    import tempfile
    from matplotlib.backends.backend_pdf import PdfPages
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'both.pdf')
        f1 = Figure(figsize=export.figsize(base), facecolor='white')
        w._export_render(f1, base)
        f2 = Figure(figsize=export.figsize(base), facecolor='white')
        w._export_render_isochron_only(f2, base)
        with PdfPages(path) as pdf:
            pdf.savefig(f1, bbox_inches='tight')
            pdf.savefig(f2, bbox_inches='tight')
        assert os.path.getsize(path) > 5000
    print('  ok  spectrum + isochron written as a two-page PDF')


def test_isochron_spread():
    print('Isochron spread: spreading factor S (Jourdan et al. 2009)')
    import math
    pl = load('4_plateau_isochron/plateau_isochron.py', 'pl4')

    def window(fracs):
        lam, J = 5.463e-10, 0.00271
        Rrad = (math.exp(lam * 55.3e6) - 1) / J
        steps = []
        for k, f in enumerate(fracs):            # f = radiogenic fraction
            ar39, ar40r = 1.0, Rrad
            ar40 = ar40r / f
            ar36 = (ar40 - ar40r) / pl.ATM_40_36
            steps.append(dict(
                label=chr(65 + k), power=k + 1.0, age=55.3, err1s=0.05,
                pct39Ar=100.0 / len(fracs), caK=30.0, err_cak=1.0,
                pct40=100 * f, r4039=Rrad, err_r4039=Rrad * 0.002,
                j_val=J, j_err=J * 2e-4, status='normal',
                iso_ix=ar39 / ar36, iso_isx=ar39 / ar36 * 0.004,
                iso_iy=ar40 / ar36, iso_isy=ar40 / ar36 * 0.004, iso_iri=0.5,
                iso_nx=ar39 / ar40, iso_nsx=ar39 / ar40 * 0.004,
                iso_ny=ar36 / ar40, iso_nsy=ar36 / ar40 * 0.004, iso_nri=0.1))
        w = pl.PlateauWindow()
        w.cfg['ageFluxMode'] = 'imported'
        w.raw_steps = steps
        w._update_all()
        return w

    def measure(w, **opts):
        spec = export.default_spec(w._export_panels(), w._export_options())
        spec['options'].update(iso_spread=True, **opts)
        fig = Figure(figsize=(6.5, 5.0), facecolor='white')
        w._export_render_isochron_only(fig, spec)
        txt = [t.get_text() for t in fig.axes[0].texts if 'Spread' in t.get_text()]
        assert txt, 'no spread line drawn'
        return txt[0], fig

    import re

    def S_of(line):
        m = re.search(r'Spreading factor S = (\d+)%', line)
        assert m, line
        return int(m.group(1))

    wide = window([0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.98, 0.99])
    narrow = window([0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.992, 0.995])
    # on the inverse axis x = f / R, x-intercept = 1 / R, so S = f_max - f_min
    S_w, S_n = S_of(measure(wide)[0]), S_of(measure(narrow)[0])
    assert S_w == 94, S_w
    assert S_n <= 4, S_n
    print(f'  ok  wide data: S = {S_w}%  ·  clustered: S = {S_n}%')
    # a normal isochron of the same steps gives the same S
    R = 1000.0
    f = np.array([0.05, 0.5, 0.99])
    x39_36 = (f / R) / ((1 - f) / pl.ATM_40_36)
    y40_36 = pl.ATM_40_36 + R * x39_36
    inv = pl.IsochronCanvas.spread_stats(f / R, (1 - f) / pl.ATM_40_36,
                                         {'slope': -R / pl.ATM_40_36,
                                          'intercept': 1 / pl.ATM_40_36})
    nor = pl.IsochronCanvas.spread_stats(x39_36, y40_36,
                                         {'slope': R, 'intercept': pl.ATM_40_36},
                                         inverse=False)
    assert abs(inv['S'] - 94.0) < 1e-6 and abs(nor['S'] - inv['S']) < 1e-6, (inv, nor)
    print('  ok  normal and inverse isochron give the same S')
    # with the statistics box off the line moves to the corner label
    line, _fig = measure(narrow, iso_stats=False)
    assert 'MSWD' not in line and 'Spreading factor' in line
    print('  ok  spread still shown when the statistics box is off')

    def age_line(**opts):
        _l, fig = measure(wide, **opts)
        return [ln for t in fig.axes[0].texts for ln in t.get_text().split('\n')
                if ln.startswith('Age =')][0]
    on, off = age_line(), age_line(iso_pct=False)
    assert re.search(r'2σ, [0-9.]+%', on) and '%' not in off, (on, off)
    print('  ok  the relative error in the age line can be switched off')


def test_page_switcher_and_range():
    print('Preview pages, and an age window applied before drawing')
    pl = load('4_plateau_isochron/plateau_isochron.py', 'pl3')
    w = pl.PlateauWindow()
    load_demo(w)
    dlg = export.FigureExportDialog(
        w, '_selftest2', w._export_panels(), w._export_options(),
        w._export_render, default_name='demo',
        extra_render=w._export_render_isochron_only,
        extra_flag='iso_file', extra_page_flag='iso_page',
        extra_suffix='isochron', extra_label='isochron')
    dlg.show(); app.processEvents()
    assert hasattr(dlg, 'page_sel') and dlg.page_sel.count() == 2
    dlg.page_sel.setCurrentIndex(1); app.processEvents()
    dlg._refresh_preview()
    assert dlg.preview.pixmap() is not None and dlg.preview.pixmap().width() > 50
    assert 'not exported yet' in dlg.note.text()          # neither flag ticked
    dlg._opt_widgets['iso_page'][0].setChecked(True); app.processEvents()
    dlg._refresh_preview()
    assert 'not exported yet' not in dlg.note.text()
    # page 2 carries its own page size
    dlg.sp_w.setValue(24.0); dlg.sp_h.setValue(12.0); app.processEvents()
    assert dlg.spec['p2_width_cm'] == 24.0 and dlg.spec['p2_height_cm'] == 12.0
    assert dlg.spec['width_cm'] != 24.0, 'page 1 size must not follow page 2'
    assert abs(export.figsize(dlg.spec, 1)[0] - 24.0 * export.CM) < 1e-9
    dlg.page_sel.setCurrentIndex(0); app.processEvents()
    assert abs(dlg.sp_w.value() - dlg.spec['width_cm']) < 1e-9
    dlg._refresh_preview()
    print('  ok  page 2 previews the isochron, has its own size, and says when '
          'it is not exported')
    assert 'iso_zoom' not in {o.id for o in w._export_options()}
    print('  ok  no isochron y-range option (the intercept is always shown)')
    # an age window must not push the plateau bracket out of the figure
    w2 = _synthetic_window(pl)
    assert w2.plateau, 'the synthetic sample should have a plateau'
    spec = export.default_spec(w2._export_panels(), w2._export_options())
    spec['options'].update(y_min='50', y_max='60')
    fig = Figure(figsize=export.figsize(spec), facecolor='white')
    w2._export_render(fig, spec)
    ax = [a for a in fig.axes if a.get_ylabel().startswith('Apparent')][0]
    lo, hi = ax.get_ylim()
    assert abs(lo - 50.0) < 1e-9 and abs(hi - 60.0) < 1e-9
    # the bracket and its label are placed in data coordinates
    data_txt = [t for t in ax.texts
                if t.get_transform() is ax.transData and 'Ma' in t.get_text()]
    assert data_txt, 'no plateau label drawn'
    assert all(lo < t.get_position()[1] < hi for t in data_txt), \
        'the plateau label fell outside the age window'
    print('  ok  the plateau label stays inside a hand-set age window')
    txt = [t.get_text() for t in ax.texts]
    assert any(t.startswith('Analytical:') and '\nExternal:' in t for t in txt), txt
    assert not any('Full external' in t for t in txt)
    print('  ok  error box: analytical and external, no full external by default')


def test_probability_names_and_ranges():
    print('Age distribution: renaming and axis ranges')
    pp = load('5_age_distribution/age_distribution.py', 'pp2')
    R, sR, _F, _sF = load_ratios()
    w = pp.ProbabilityWindow()
    for sm in list(w.samples):
        w.remove_sample(sm)
    s0 = w.add_sample(); s0.name = 'raw name'; s0.input_mode = 'ratio'
    s0.reject = 'none'; s0.j_cfg.update(CFG_R)
    s0.r_vals = np.array(R); s0.r_uncs = np.array(sR); s0.recompute()
    spec = export.default_spec(w._export_panels(), w._export_options())
    spec['options'].update(title='Test samples', name_0='Sample A', names_from='typed',
                           x_min='54.8', x_max='55.9')
    fig = Figure(figsize=export.figsize(spec), facecolor='white')
    w._export_render(fig, spec)
    ax = fig.axes[0]
    assert ax.get_title() == 'Test samples'
    assert abs(ax.get_xlim()[0] - 54.8) < 1e-9 and abs(ax.get_xlim()[1] - 55.9) < 1e-9
    leg = ax.get_legend()
    assert leg and any('Sample A' in t.get_text() for t in leg.get_texts())
    assert w.samples[0].name == 'raw name', 'the sample must keep its own name'
    print('  ok  title, renamed sample and x range applied; sample untouched')


def test_isochron_batch():
    print('Plateau: Ca/K and %40Ar* ranges, export of every isochron')
    import tempfile
    pl = load('4_plateau_isochron/plateau_isochron.py', 'pl_batch')
    # Ca/K: a far outlier is left off the scale, the rest keeps zero-based range
    lo, hi = pl._cak_ylim([0.3, 0.4, 0.5, 0.45, 0.35, 60.0], [0.05] * 6)
    assert lo == 0.0 and 0.5 < hi < 2.0, (lo, hi)
    # non-zero floor kept for values that all sit well above zero
    lo, hi = pl._cak_ylim([4.0, 4.5, 5.0, 5.5], [0.1] * 4)
    assert lo > 2.0, lo
    assert pl._p40_ylim([20, 99.5, 100.0]) == (0.0, 100.0)
    top = pl._p40_ylim([20, 99.5, 101.3])[1]
    assert 101.3 < top <= 106.0, top
    w = pl.PlateauWindow()
    load_demo(w)
    opts = w._batch_options()
    spec = export.default_spec(w._batch_panels(), opts)
    spec['options']['text_style'] = 'big'
    f = Figure(figsize=export.figsize(spec))
    w._export_render_batch(f, spec)
    assert f.axes
    with tempfile.TemporaryDirectory() as d:
        spec['fmt'] = 'png'; spec['options']['batch_one_pdf'] = False
        lines = w._export_samples_all(spec, d, lambda i, n, l='': False)
        pngs = [f for f in os.listdir(d) if f.endswith('.png')]
        assert pngs and all(os.path.getsize(os.path.join(d, f)) > 1000 for f in pngs), pngs
        print(f'  ok  {len(pngs)} PNG file(s) written', lines[:1])


def test_uniform_style():
    print('One font, frame and tick style in every export')
    import matplotlib
    fam = matplotlib.rcParams['font.family']
    assert fam[-1] == 'DejaVu Sans' and set(fam[:-1]) <= {'Arial', 'Helvetica'}, fam
    print(f'  ok  font family {fam}')
    pl = load('4_plateau_isochron/plateau_isochron.py', 'pl_style')
    w = pl.PlateauWindow()
    load_demo(w)
    spec = export.default_spec(w._export_panels(), w._export_options())
    spec['line_scale'] = 1.5
    f = render(w, spec, 'plateau, three panels, line scale 1.5')
    export.finish_figure(f, spec)
    for ax in f.axes:
        if not ax.get_visible() or not ax.axison:
            continue
        for side, sp in ax.spines.items():
            if sp.get_visible():
                assert sp.get_edgecolor()[:3] == (0.0, 0.0, 0.0), (side, sp.get_edgecolor())
                assert abs(sp.get_linewidth() - 1.2) < 1e-9, (side, sp.get_linewidth())
        t = ax.yaxis.get_major_ticks()[0]
        assert t._tickdir == 'in' and abs(t.tick1line.get_markersize() - 5.25) < 1e-9
        assert t.tick2line.get_visible() == ax.spines['right'].get_visible()
    print('  ok  black frame, inward ticks on every framed side, lengths follow line scale')


def test_full_width_legend_and_import():
    print('Legend below at full width; presets imported from a file')
    import json
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    pp = load('5_age_distribution/age_distribution.py', 'pp_full')
    R, sR, _F, _sF = load_ratios()
    w = pp.ProbabilityWindow()
    for sm in list(w.samples):
        w.remove_sample(sm)
    for nm, sl in (('A', slice(0, 20)), ('B', slice(20, None))):
        s = w.add_sample(); s.name = nm; s.input_mode = 'ratio'; s.reject = 'none'
        s.j_cfg.update(CFG_R)
        s.r_vals = np.array(R[sl]); s.r_uncs = np.array(sR[sl]); s.recompute()
    spec = export.default_spec(w._export_panels(), w._export_options())
    spec.update(legend='below-full', legend_cols=2)
    spec['options']['split'] = True
    f = render(w, spec, 'two panels, legend below at full width')
    export.finish_figure(f, spec)
    cv = FigureCanvasAgg(f); cv.draw()          # the legend takes its width when drawn
    r = cv.get_renderer()
    ax = [a for a in f.axes if a.get_legend() is not None][0]
    lb, ab = ax.get_legend().get_window_extent(r), ax.get_window_extent(r)
    assert abs(lb.x0 - ab.x0) < 2 and abs(lb.x1 - ab.x1) < 2, (lb, ab)
    assert lb.y1 < ab.y0, (lb, ab)
    print('  ok  the legend spans the plot, under it')
    path = os.path.join(tempfile.mkdtemp(), 'shared presets.json')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump({'ageprob': {'presets': {'_selftest import': dict(copy.deepcopy(spec),
                                                                    kind='ageprob')}}}, fh)
    dlg = export.FigureExportDialog(w, 'ageprob', w._export_panels(),
                                    w._export_options(), w._export_render)
    get, info = export.dfold.get_open_file_name, export.QMessageBox.information
    try:
        export.dfold.get_open_file_name = lambda *a, **k: (path, '')
        export.QMessageBox.information = staticmethod(lambda *a, **k: 0)
        dlg._import_presets()
    finally:
        export.dfold.get_open_file_name, export.QMessageBox.information = get, info
    i = dlg.preset_sel.findData('_selftest import')
    assert i >= 0
    dlg.preset_sel.setCurrentIndex(i); dlg.preset_sel.activated.emit(i)
    assert dlg.spec['legend'] == 'below-full'
    st = export._load_store()
    st['ageprob']['presets'].pop('_selftest import', None)
    export._save_store(st)
    print('  ok  a preset imported from a file is offered and applies')


def test_preset_per_sample_fields():
    """A sample's panel and its typed name both come back to that sample
    (they share the sample, and one used to overwrite the other)."""
    opts = []
    for k, nm in enumerate(('A', 'B')):
        for fid, val in (('panel', '1'), ('name', '')):
            o = export.Option(f'{fid}_{k}', fid, 'text', val)
            o.ident = nm
            opts.append(o)
    spec = export.default_spec([], opts)
    spec['options'].update(panel_0='1', panel_1='2', name_0='Lab A', name_1='Lab B')
    pres = copy.deepcopy(spec)
    pres['idents'] = {o.id: o.ident for o in opts}
    for o in opts:                        # the samples now in reverse order
        o.ident = 'B' if o.ident == 'A' else 'A'
    back = export._merge(pres, [], opts)['options']
    assert (back['panel_0'], back['name_0'], back['panel_1'], back['name_1']) == \
        ('2', 'Lab B', '1', 'Lab A'), back
    print('  ok  per-sample panel and name return to their own sample')


def test_text_hierarchy():
    """Axis labels 9/8 and titles 10/8 of the tick labels, and a tick added
    while drawing (the 100 at the top) the size of the others."""
    f = Figure(figsize=(4, 3))
    ax = f.add_subplot(111)
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel('Age (Ma)', fontsize=14)
    ax.set_title('Title', fontsize=7)
    ax.tick_params(labelsize=10)
    export.scale_text(f, font_scale=0.8)
    ax.set_ylim(0, 1.15)                  # adds ticks after the text was scaled
    export.uniform_text(f)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(f).draw()
    sizes = {round(t.label1.get_fontsize(), 3) for t in ax.yaxis.get_major_ticks()}
    assert sizes == {8.0}, sizes
    assert abs(ax.xaxis.label.get_fontsize() - 9.0) < 1e-9, ax.xaxis.label.get_fontsize()
    assert abs(ax.title.get_fontsize() - 10.0) < 1e-9, ax.title.get_fontsize()
    print('  ok  one text hierarchy; ticks added while drawing keep the size')


def test_style_selector():
    """Choosing the Clean design sets the switches that belong to it and gives
    open symbols without end caps, a dashed pooled curve, square legend boxes
    and boxed letters; going back to SimplAr restores them."""
    print('Style selector: SimplAr and Clean')
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    pp = load('5_age_distribution/age_distribution.py', 'pp_style')
    R, sR, _F, _sF = load_ratios()
    w = pp.ProbabilityWindow()
    for sm in list(w.samples):
        w.remove_sample(sm)
    for nm, sl in (('A', slice(0, 20)), ('B', slice(20, None))):
        s = w.add_sample(); s.name = nm; s.input_mode = 'ratio'; s.reject = 'nmad'
        s.j_cfg.update(CFG_R)
        s.r_vals = np.array(R[sl]); s.r_uncs = np.array(sR[sl]); s.recompute()
    w.pool_on = True
    dlg = export.FigureExportDialog(w, 'ageprob', w._export_panels(),
                                    w._export_options(), w._export_render)
    o = dlg.spec['options']
    o['title'] = 'kept'
    dlg.cb_style.setCurrentIndex(dlg.cb_style.findData('clean'))
    assert dlg.spec['style'] == 'clean'
    assert (o['fill'], o['dashed'], o['wm'], o['wm_band'], o['marks'], o['caps'], o['thin'], o['pool_dash']) == \
        (False, False, True, False, 'open', False, True, True), o
    assert o['title'] == 'kept', o['title']          # switches outside the design stay
    spec = copy.deepcopy(dlg.spec)
    spec.update(letters='tl'); spec['options']['split'] = True
    f = render(w, spec, 'Clean design')
    export.finish_figure(f, spec)
    FigureCanvasAgg(f).draw()
    from matplotlib.container import ErrorbarContainer
    ebs = [c for a in f.axes for c in a.containers if isinstance(c, ErrorbarContainer)]
    assert ebs and all(len(c.lines[1]) == 0 for c in ebs), 'end caps drawn'
    faces = {str(c.lines[0].get_markerfacecolor()) for c in ebs}
    assert 'white' in faces or '(1.0, 1.0, 1.0, 1.0)' in faces, faces
    lg = [a.get_legend() for a in f.axes if a.get_legend() is not None]
    assert lg and type(lg[0].get_frame().get_boxstyle()).__name__ == 'Square', lg
    assert any(ln.get_linestyle() == '--' for a in f.axes for ln in a.lines), 'no dashed pooled curve'
    wm = [ln for a in f.axes for ln in a.lines
          if ln.get_linestyle() != 'None' and len(set(np.atleast_1d(ln.get_xdata()))) == 1]
    assert wm and all(ln.get_linestyle() == '-' for ln in wm), 'weighted-mean lines'
    assert not [p for a in f.axes for p in a.patches if p.get_alpha() in (0.07, 0.08)], 'bands drawn'
    letters = [t for a in f.axes for t in a.texts if t.get_text() in ('A', 'B')]
    assert letters and all(t.get_bbox_patch() is not None for t in letters), letters
    print('  ok  Clean: open symbols, no caps, dashed pooled curve, square legends, boxed letters')
    dlg.cb_style.setCurrentIndex(dlg.cb_style.findData('simplar'))
    assert (o['fill'], o['marks'], o['caps'], o['thin'], o['pool_dash']) == \
        (True, 'filled', True, False, False), o
    print('  ok  back to SimplAr: its switches restored')
    dlg.close()


def test_dialog_sections_and_search():
    print('Dialog: settings in sections, found by searching')
    from PyQt5.QtCore import Qt
    pl = load('4_plateau_isochron/plateau_isochron.py', 'pl_sec')
    w = pl.PlateauWindow(); load_demo(w)
    dlg = export.FigureExportDialog(
        w, '_selftest2', w._export_panels(), w._export_options(),
        w._export_render, default_name='demo',
        extra_render=w._export_render_isochron_only,
        extra_flag='iso_file', extra_page_flag='iso_page',
        extra_suffix='isochron', extra_label='isochron')
    dlg.show(); app.processEvents()
    names = [dlg.nav.item(i).text() for i in range(dlg.nav.count())]
    assert names == ['Page & text', 'Panels', 'Data & look', 'Legend', 'Title & names',
                     'Axes', 'Isochron', 'Page 2: isochron'], names

    def section(oid):
        wd = dlg._opt_widgets[oid][0]
        return next(t for t, bs in dlg._sections.values()
                    for b in bs if b._entries and any(e['w'] is wd for e in b._entries))
    want = dict(cak_mode='Panels', gap_spec='Panels', show_err_box='Data & look',
                show_title='Title & names', title='Title & names', y_min='Axes',
                iso_inset='Isochron', iso_type='Page 2: isochron',
                iso_page='Page 2: isochron')
    assert {k: section(k) for k in want} == want, {k: section(k) for k in want}
    # a page-2 section shows page 2; a page-1 section page 1; Page & text the page in view
    row = names.index
    dlg.nav.setCurrentRow(row('Page 2: isochron')); app.processEvents()
    assert dlg._page == 1 and dlg.page_sel.currentIndex() == 1
    dlg.nav.setCurrentRow(row('Page & text')); app.processEvents()
    assert dlg._page == 1 and 'page 2' in dlg._page_box.title()
    dlg.nav.setCurrentRow(row('Axes')); app.processEvents()
    assert dlg._page == 0
    # searching: only what matches stays, the side list counts it per section
    dlg.nav.setCurrentRow(row('Axes'))
    dlg.find.setText('external note'); app.processEvents()
    shown = [e['w'] for _t, bs in dlg._sections.values() for b in bs
             if b._entries for e in b._entries if e['shown']]
    assert shown == [dlg._opt_widgets['show_err_box'][0]], shown
    assert dlg.nav.currentRow() == row('Data & look')
    assert dlg.nav.item(row('Data & look')).text() == 'Data & look  (1)'
    assert not dlg.nav.item(row('Axes')).flags() & Qt.ItemIsEnabled
    dlg.find.setText('legend'); app.processEvents()
    assert dlg.nav.item(row('Legend')).flags() & Qt.ItemIsEnabled
    assert not dlg.sp_legsz.isHidden() and dlg.sp_w.isHidden()
    dlg.find.setText(''); app.processEvents()
    assert [dlg.nav.item(i).text() for i in range(dlg.nav.count())] == names
    assert all(e['shown'] for _t, bs in dlg._sections.values() for b in bs
               if b._entries for e in b._entries)
    # the settings still drive the figure
    dlg._opt_widgets['show_err_box'][0].setChecked(False); app.processEvents()
    assert dlg.spec['options']['show_err_box'] is False
    dlg.close()
    # step lines of a single sample: Step line width x, and Line width x
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    def widths(step=1.0, lines=1.0):
        sp = export.default_spec(w._export_panels(), w._export_options())
        sp['options']['step_lw'], sp['line_scale'] = step, lines
        f = Figure(figsize=export.figsize(sp))
        w._export_render(f, sp)
        return sorted({round(r.get_linewidth(), 3) for a in f.axes for r in a.patches
                       if isinstance(r, Rectangle) and r.get_linewidth() > 0})
    base = widths()
    assert base and widths(step=2.0) == [2 * x for x in base], (base, widths(step=2.0))
    assert widths(lines=1.5) == [round(1.5 * x, 3) for x in base]
    print('  ok  sections hold their settings, switch the preview page, and the '
          'search finds settings by name')


def test_file_is_the_size_set():
    print('Export: the file is exactly the Width x Height set')
    import re
    from PIL import Image
    pl = load('4_plateau_isochron/plateau_isochron.py', 'pl_size')
    w = pl.PlateauWindow()
    load_demo(w)
    d = tempfile.mkdtemp()
    for wcm, hcm, legend, fmt in ((8.3, 8.4, 'auto', 'pdf'), (17.0, 19.0, 'below', 'pdf'),
                                  (18.0, 20.0, 'below', 'png'), (8.7, 12.0, 'auto', 'svg')):
        sp = export.default_spec(w._export_panels(), w._export_options())
        sp.update(width_cm=wcm, height_cm=hcm, dpi=300, legend=legend, fmt=fmt)
        fig = Figure(figsize=export.figsize(sp), facecolor='white')
        w._export_render(fig, sp)
        path = os.path.join(d, f'f.{fmt}')
        assert export.save_figure(fig, path, sp), (wcm, hcm, 'did not fit')
        if fmt == 'pdf':
            # the page size as matplotlib writes it, read without a PDF library
            # (pypdf is not among the requirements)
            box = re.search(rb'/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)',
                            open(path, 'rb').read())
            x0, y0, x1, y1 = (float(v) for v in box.groups())
            got = (x1 - x0) / 72 * 2.54, (y1 - y0) / 72 * 2.54
            tol = 0.001
        elif fmt == 'png':
            im = Image.open(path)
            got = im.width / 300 * 2.54, im.height / 300 * 2.54
            tol = 2.54 / 300 / 2 + 1e-9          # half a pixel
        else:
            head = open(path, encoding='utf8').read(2000)
            pt = [float(v) for v in re.search(r'width="([\d.]+)pt" height="([\d.]+)pt"', head).groups()]
            got = pt[0] / 72 * 2.54, pt[1] / 72 * 2.54
            tol = 0.001
        assert abs(got[0] - wcm) <= tol and abs(got[1] - hcm) <= tol, (fmt, wcm, hcm, got)
        print(f'  ok  {fmt.upper()} set {wcm} x {hcm} cm, file {got[0]:.3f} x {got[1]:.3f} cm')
    # too small for the text: nothing is cut off, and the export says so
    sp = export.default_spec(w._export_panels(), w._export_options())
    sp.update(width_cm=3.0, height_cm=3.0, dpi=100, legend='below')
    fig = Figure(figsize=export.figsize(sp), facecolor='white')
    w._export_render(fig, sp)
    assert not export.save_figure(fig, os.path.join(d, 'small.pdf'), sp)
    print('  ok  a page too small for the labels keeps them whole and reports it')


if __name__ == '__main__':
    test_plateau()
    test_probability()
    test_isochron_batch()
    test_dialog_and_presets()
    test_legend_controls()
    test_panel_letters()
    test_isochron_variants()
    test_isochron_spread()
    test_page_switcher_and_range()
    test_probability_names_and_ranges()
    test_uniform_style()
    test_full_width_legend_and_import()
    test_preset_per_sample_fields()
    test_text_hierarchy()
    test_style_selector()
    test_dialog_sections_and_search()
    test_file_is_the_size_set()
    print('ALL PASSED')
