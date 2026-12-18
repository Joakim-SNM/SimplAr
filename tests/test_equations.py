"""The equations of arar_math and of the tools checked independently: every
analytical partial derivative against a finite difference, the York fit
against York's (1966) benchmark, a direct minimisation and a Monte Carlo of
its errors, the isochron ages and the minimum age model against their
definitions, and the tools' own fits and formulas against closed forms.

Run:  python tests/test_equations.py
"""
import math
import os
import sys
import tempfile

os.environ.setdefault('SIMPLAR_DATA_DIR', tempfile.mkdtemp())
os.environ.setdefault('SIMPLAR_STANDARDS_FILE', os.path.join(tempfile.mkdtemp(), 'standards.json'))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
from scipy import integrate, optimize, stats

import arar_math as am

ROOT = os.path.dirname(HERE)


def load_tool(name, rel):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

LAM = 5.463e-10


def close(label, got, want, rel=1e-6, abs_=0.0):
    ok = abs(got - want) <= max(rel * abs(want), abs_)
    print(f"  {'ok ' if ok else 'BAD'} {label:52s} {got:.10g}  vs  {want:.10g}")
    assert ok, label


def fd(f, x, h):
    return (f(x + h) - f(x - h)) / (2.0 * h)


def chain_age(R, t_a, lam):
    """Age (yr) on the two-step chain, R = R_u/A."""
    return math.log1p(R * math.expm1(lam * t_a)) / lam


def test_partials():
    print('Partial derivatives against finite differences:')
    age = 56.0
    T = age * 1e6
    close('dt_dlnR', am.dt_dlnR(age, LAM),
          fd(lambda lr: math.log1p(math.exp(lr)) / LAM / 1e6,
             math.log(math.expm1(LAM * T)), 1e-6))

    anc = am.FC_ANCHORS['Kuiper et al. (2008)']
    t_a = anc[0] * 1e6
    P = math.expm1(LAM * T) / math.expm1(LAM * t_a)
    d_lnR, d_ta, d_lam = am.anchored_partials(age, anc, LAM)
    close('anchored ∂t/∂ln R', d_lnR,
          fd(lambda lp: chain_age(math.exp(lp), t_a, LAM), math.log(P), 1e-6) / 1e6)
    close('anchored ∂t/∂t_A', d_ta, fd(lambda ta: chain_age(P, ta, LAM), t_a, 1.0))
    close('anchored ∂t/∂λ', d_lam, fd(lambda l: chain_age(P, t_a, l), LAM, LAM * 1e-6))

    t_s = 28.201e6
    Rv = math.expm1(LAM * T) / math.expm1(LAM * t_s)

    def rv_age(R, ts, lam):
        return math.log1p(R * math.expm1(lam * ts)) / lam

    d_ts, d_l, _ = am._rvalue_partials(age, 28.201, LAM)
    close('R-value ∂t/∂t_std', d_ts, fd(lambda ts: rv_age(Rv, ts, LAM), t_s, 1.0))
    close('R-value ∂t/∂λ', d_l, fd(lambda l: rv_age(Rv, t_s, l), LAM, LAM * 1e-6))
    r = am.rvalue_age_external(Rv, 0.001, 28.201, 0.023, LAM, 5.4e-12)
    close('rvalue_age_external age', r['age_ma'], age, 1e-12)
    close('rvalue_age_external ∂T/∂R', r['dT_dR'], fd(lambda R: rv_age(R, t_s, LAM), Rv, 1e-7))

    J, R = 0.0027, 11.5
    a, s = am.r_to_age(R, 0.02, J, 0.001, LAM)
    gR = fd(lambda x: math.log1p(J * x) / LAM / 1e6, R, 1e-6)
    gJ = fd(lambda x: math.log1p(x * R) / LAM / 1e6, J, 1e-9)
    close('r_to_age σ (R and J terms)', s, math.hypot(gR * 0.02, gJ * J * 0.001))

    ing = am.cfg_ingrowth(dict(stdAgeMa=28.201, stdAgeErrMa=0.023, lambdaYr=LAM))
    cfg = dict(stdAgeMa=28.201, stdAgeErrMa=0.023, lambdaYr=LAM, ageFluxMode='ratio_R_std',
               rStd=ing / J)
    rr, drdt = am.rr_from_age(age, cfg)
    close('rr_from_age dR/dt', drdt,
          fd(lambda t: math.expm1(LAM * t * 1e6) / ing, age, 1e-4))


def test_systematic_components():
    print('Calibration components:')
    age = 56.0
    # joint calibration: the two independent components carry the covariance
    cfg = dict(stdAgeMa=28.172, stdAgeErrMa=0.012, lambdaYr=5.4842e-10,
               lambdaErrYr=0.0045e-10, calibClass='joint', stdCov=0.3 * 0.012e6 * 0.0045e-10)
    d_ts, d_l, _ = am._rvalue_partials(age, cfg['stdAgeMa'], cfg['lambdaYr'])
    st = cfg['stdAgeErrMa'] * 1e6
    want = math.sqrt((d_ts * st)**2 + (d_l * cfg['lambdaErrYr'])**2
                     + 2 * d_ts * d_l * cfg['stdCov']) / 1e6
    got = math.sqrt(sum(v * v for _, v in am.systematic_components(age, cfg)))
    close('joint: components = R-value form with covariance', got, want, 1e-9)

    # single-step route: FCs-age term is ∂t/∂t_std · σ, with R held fixed
    cfg = dict(stdAgeMa=28.02, stdAgeErrMa=0.16, lambdaYr=5.543e-10, lambdaErrYr=0.0,
               stdAgeErrType='internal', calibClass='other')
    lam = cfg['lambdaYr']
    Rv = math.expm1(lam * age * 1e6) / math.expm1(lam * 28.02e6)
    d = fd(lambda ts: math.log1p(Rv * math.expm1(lam * ts)) / lam, 28.02e6, 1.0)
    comp = am.systematic_components(age, cfg)[0]
    close(f'single-step FCs-age term ({comp[0]})', comp[1], d * 0.16)

    # every component of an age on the anchored chain, by finite differences
    cfg = dict(stdAgeMa=28.201, stdAgeErrMa=0.023, lambdaYr=LAM, lambdaErrYr=0.0045e-10)
    t_a, s_a, R_fa, s_R = am.cfg_anchor(cfg)
    P = math.expm1(LAM * age * 1e6) / math.expm1(LAM * t_a * 1e6)
    Ru = P / R_fa
    f = lambda Ru_, Rfa, ta, lam: math.log1p(Ru_ * Rfa * math.expm1(lam * ta * 1e6)) / lam / 1e6
    want = math.sqrt((fd(lambda x: f(Ru, x, t_a, LAM), R_fa, 1e-7) * s_R)**2
                     + (fd(lambda x: f(Ru, R_fa, x, LAM), t_a, 1e-5) * s_a)**2
                     + (fd(lambda x: f(Ru, R_fa, t_a, x), LAM, LAM * 1e-6) * cfg['lambdaErrYr'])**2)
    close('anchored external, by finite differences', am.external_error(age, cfg), want, 1e-6)


def test_min_full_external():
    print('Min et al. (2000) decay-constant terms against the derivatives:')
    le, le_s, lb, lb_s = am.MIN_DECAY_SETS[am.MIN_DECAY_DEFAULT]
    age = 1090.0
    T = age * 1e6
    lam = le + lb
    D = le / lam * math.expm1(lam * T)
    # t = ln(1 + (λ/λe) D)/λ; X = 1 + λD/λe = e^{λt}
    X = 1 + lam * D / le
    dle = (D * (1 / le - lam / le**2) / X) / lam - math.log(X) / lam**2
    dlb = (D / le / X) / lam - math.log(X) / lam**2
    r = am.min_full_external(age)
    close('λe term', r['le_ma'], abs(dle * le_s) / 1e6, 1e-5)
    close('λβ term', r['lb_ma'], abs(dlb * lb_s) / 1e6, 1e-5)


def test_weighted_mean_and_scatter():
    print('Weighted mean, scatter χ² and the combination variances:')
    rng = np.random.default_rng(3)
    t = 56 + rng.normal(0, 0.05, 6)
    a = rng.uniform(0.02, 0.06, 6)
    w = 1 / a**2
    m = (w * t).sum() / w.sum()
    r = am.weighted_mean(t, a)
    close('mean', r['mean'], m, 1e-12)
    close('SEM', r['sem'], 1 / math.sqrt(w.sum()), 1e-12)
    close('MSWD', r['mswd'], (w * (t - m)**2).sum() / 5, 1e-12)
    close('χ² with diagonal V0', am.scatter_chi2(t, np.diag(a**2)), r['chi2'], 1e-12)
    close('χ² unchanged by a term all ages share',
          am.scatter_chi2(t, np.diag(a**2) + 0.04**2), r['chi2'], 1e-9)

    # tier variances of combine_ages against wᵀ V w with the matrices
    p = rng.uniform(0.01, 0.03, 6)
    s = rng.uniform(0.02, 0.04, 6)
    groups = [0, 0, 1, 1, 2, 2]
    res = am.combine_ages(t, a, np.hypot(a, p), np.sqrt(a**2 + p**2 + s**2),
                          position_group=groups, scale_overdispersion=False)
    P, S = am.shared_cov(p, s, groups, [0] * 6)
    wh = w / w.sum()
    close('combine_ages internal = wᵀ(A + P)w', res['sigma_int'],
          math.sqrt(wh @ (np.diag(a**2) + P) @ wh), 1e-12)
    close('combine_ages external = wᵀ(A + P + S)w', res['sigma_ext'],
          math.sqrt(wh @ (np.diag(a**2) + P + S) @ wh), 1e-12)
    g = am.combine_ages_vermeesch(t, a, np.hypot(a, p), np.sqrt(a**2 + p**2 + s**2),
                                  position_group=groups, random_effects=False)
    V = np.diag(a**2) + P + S
    wg = np.linalg.solve(V, np.ones(6))
    wg /= wg.sum()
    close('GLS mean', g['wm'], float(wg @ t), 1e-12)
    close('GLS external', g['sigma_ext'], math.sqrt(wg @ V @ wg), 1e-12)


YORK_X = [0.0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4]
YORK_Y = [5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5]
YORK_WX = [1000, 1000, 500, 800, 200, 80, 60, 20, 1.8, 1]
YORK_WY = [1, 1.8, 4, 8, 20, 20, 70, 70, 100, 500]


def york_s(b, x, sx, y, sy, r):
    """York's minimised sum: the intercept is profiled out at a given slope."""
    W = 1 / (sy**2 + b**2 * sx**2 - 2 * b * r * sx * sy)
    a = (W * (y - b * x)).sum() / W.sum()
    return (W * (y - a - b * x)**2).sum(), a


def test_york():
    print('York regression:')
    x, y = np.array(YORK_X), np.array(YORK_Y)
    sx, sy = 1 / np.sqrt(YORK_WX), 1 / np.sqrt(YORK_WY)
    f = am.york_regression(x, sx, y, sy)
    # York (1966), Pearson's data with York's weights
    close("slope, Pearson-York benchmark", f['slope'], -0.480533, 2e-6)
    close("intercept, Pearson-York benchmark", f['intercept'], 5.479910, 2e-6)

    rng = np.random.default_rng(11)
    n = 12
    xt = np.linspace(0.01, 0.06, n)
    sx = 0.002 * np.ones(n) + 0.01 * xt
    sy = 0.0001 + 0.02 * (0.0034 - 0.05 * xt)
    r = rng.uniform(-0.6, 0.6, n)
    b0, a0 = -0.05, 0.0034
    cov = lambda i: [[sx[i]**2, r[i] * sx[i] * sy[i]], [r[i] * sx[i] * sy[i], sy[i]**2]]
    pts = np.array([rng.multivariate_normal([xt[i], a0 + b0 * xt[i]], cov(i)) for i in range(n)])
    f = am.york_regression(pts[:, 0], sx, pts[:, 1], sy, r)
    best = optimize.minimize_scalar(lambda b: york_s(b, pts[:, 0], sx, pts[:, 1], sy, r)[0],
                                    bracket=(b0 * 2, b0 / 2), tol=1e-14)
    close('slope = minimum of York\'s sum (with correlation)', f['slope'], best.x, 1e-6)
    close('intercept at that slope', f['intercept'],
          york_s(best.x, pts[:, 0], sx, pts[:, 1], sy, r)[1], 1e-6)

    # Monte Carlo of the slope and intercept errors and their covariance
    bs, as_ = [], []
    for _ in range(1500):
        q = np.array([rng.multivariate_normal([xt[i], a0 + b0 * xt[i]], cov(i)) for i in range(n)])
        g = am.york_regression(q[:, 0], sx, q[:, 1], sy, r)
        bs.append(g['slope'])
        as_.append(g['intercept'])
    bs, as_ = np.array(bs), np.array(as_)
    close('σ slope vs Monte Carlo (1500 fits)', f['slope_1s'], bs.std(ddof=1), 0.08)
    close('σ intercept vs Monte Carlo', f['intercept_1s'], as_.std(ddof=1), 0.08)
    close('cov(a, b) vs Monte Carlo', f['cov_ab'], np.cov(as_, bs)[0, 1], 0.12)


def test_isochron():
    print('Isochron ages on a trapped ⁴⁰Ar/³⁶Ar of 310 and R = 17:')
    T0, R0, J = 310.0, 17.0, 0.0018
    x = np.linspace(0.04, 0.058, 8)
    y = (1 - R0 * x) / T0
    inv = am.isochron_age(am.york_regression(x, x * 1e-3, y, y * 1e-3), J, LAM, True)
    nor = am.isochron_age(am.york_regression(x / y, x / y * 1e-3, 1 / y, 1 / y * 1e-3), J, LAM, False)
    age = math.log1p(J * R0) / LAM / 1e6
    close('inverse: age', inv['age_ma'], age, 1e-9)
    close('inverse: initial ratio', inv['init_ratio'], T0, 1e-9)
    close('normal: age', nor['age_ma'], age, 1e-9)
    close('normal: initial ratio', nor['init_ratio'], T0, 1e-9)

    # the analytical error by finite differences of the age in (a, b)
    fit = dict(slope=-0.05, intercept=0.0034, slope_1s=0.002, intercept_1s=0.00005,
               cov_ab=-6e-8, mswd=0.8)
    g = lambda a, b: math.log1p(-b / a * J) / LAM / 1e6
    ga = fd(lambda a: g(a, fit['slope']), fit['intercept'], 1e-9)
    gb = fd(lambda b: g(fit['intercept'], b), fit['slope'], 1e-8)
    want = math.sqrt(ga**2 * fit['intercept_1s']**2 + gb**2 * fit['slope_1s']**2
                     + 2 * ga * gb * fit['cov_ab'])
    close('inverse: σ age from (a, b) and cov(a, b)', am.isochron_age(fit, J, LAM, True)['s_ana'],
          want, 1e-5)


def test_mam_density():
    print('Minimum age model density against its integral:')
    gam, prop, sig, mu = 0.0, 0.3, 0.5, 0.2
    for z, s in ((0.1, 0.2), (0.9, 0.3), (-0.4, 0.15)):
        tn = stats.truncnorm((gam - mu) / sig, np.inf, loc=mu, scale=sig)
        cont = integrate.quad(lambda xx: tn.pdf(xx) * stats.norm.pdf(z, xx, s), gam, np.inf,
                              epsabs=1e-13)[0]
        want = prop * stats.norm.pdf(z, gam, s) + (1 - prop) * cont
        got = math.exp(-am._mam_nll(gam, prop, sig, mu, np.array([z]), np.array([s])))
        close(f'density at z = {z}', got, want, 1e-7)


def test_monitor_conversions():
    print('Monitor ages and ratios:')
    cfg = dict(stdAgeMa=28.201, stdAgeErrMa=0.023, lambdaYr=LAM,
               monitor='ACs', monitorR=0.04603, monitorRErr=0.00004)
    t_m = am.monitor_age(cfg)
    close('FCs-equivalent age of the monitor age gives back the FCs age',
          am.fcs_equivalent_age(t_m, LAM, cfg['monitorR']), am.effective_fc_age(cfg), 1e-12)
    close('to_fcs_r ∘ from_fcs_r', am.to_fcs_r(am.from_fcs_r(5.67, cfg), cfg), 5.67, 1e-15)
    rec = am.recalculate(56.0, 28.201, LAM, dict(stdAgeMa=28.201, stdAgeErrMa=0.023, lambdaYr=LAM))
    close('recalculate onto its own calibration', rec['age'], 56.0, 1e-12)
    close('… with dt\'/dt = 1', rec['factor'], 1.0, 1e-12)


def test_tool_equations():
    print('Flux regression: the weighted plane and its lack of fit:')
    from PyQt5.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    ad = load_tool('ad_eq', '5_age_distribution/age_distribution.py')
    fr = load_tool('fr_eq', '3_flux_regression/flux_regression.py')
    dc = load_tool('dc_eq', '1_data_converter/data_converter.py')
    rng = np.random.default_rng(3)
    xyz = rng.uniform(-1, 1, (12, 3))
    sig = rng.uniform(1e-6, 3e-6, 12)
    y = 0.002 + 1e-5 * xyz[:, 0] - 2e-5 * xyz[:, 1] + 3e-6 * xyz[:, 2] + rng.normal(0, sig)
    for kind, cx, k in (('individual', False, 3), ('3d', False, 4), ('3d', True, 8)):
        X = fr.design_matrix(xyz, kind, cx)
        assert X.shape == (12, k), kind
        W = np.diag(1 / sig ** 2)
        b_ref = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)
        b = fr._wls(X, y, sig)
        close(f'{kind}{" complex" if cx else ""}: WLS = (XᵀWX)⁻¹XᵀWy, largest coef.',
              b[np.argmax(abs(b_ref))], b_ref[np.argmax(abs(b_ref))], 1e-9)
        mswd, dof, scale = fr.lack_of_fit(X, y, sig)
        chi2 = float(((y - X @ b_ref) / sig) @ ((y - X @ b_ref) / sig))
        close(f'  MSWD = χ²/(n − {k})', mswd, chi2 / (12 - k), 1e-9)
        want = math.sqrt(mswd) if mswd > 1 + 2 * math.sqrt(2 / dof) else 1.0
        close('  error scale √MSWD above the W&C limit, else 1', scale, want, 1e-12)
    xc = fr.design_matrix([[0.3, -0.2, 0.5]], '3d', True)[0]
    close('  complex row: xyz term', xc[7], 0.3 * -0.2 * 0.5, 1e-12)

    print('Age distribution: NMAD and the summed Gaussian:')
    med, nmad = ad.nmad_stats([1.0, 2.0, 3.0, 4.0, 100.0])
    close('median of 1,2,3,4,100', med, 3.0)
    close('NMAD = 1.4826 × median |x − median|', nmad, 1.4826)
    keep = ad.nmad_rejection(np.array([1.0, 2.0, 3.0, 4.0, 100.0]), 2.5)
    assert list(keep) == [True, True, True, True, False]
    ages, s1 = np.array([55.1, 55.3, 56.0]), np.array([0.05, 0.1, 0.2])
    axis = np.linspace(53, 58, 20001)
    close('summed Gaussian integrates to n', integrate.trapezoid(ad.summed_gaussian_pdf(ages, s1, axis), axis), 3.0, 1e-6)

    print('Data converter: apparent age of a monitor step:')
    import pandas as pd
    J, R, sR, lam = 0.0021, 8.0, 0.004, 5.463e-10
    df = pd.DataFrame({'Sample Name': ['FCs'], 'Ar40/39': [R], 'Ar40/39 SD': [sR],
                       'J-Value': [J], 'J-Value SD': [1e-6], 'Lambda': [lam]})
    out = dc._monitor_as_summary(df, {})
    close('t = ln(1 + J·R)/λ', out['Analysis Age'].iloc[0], math.log1p(J * R) / lam / 1e6, 1e-12)
    dtdR = fd(lambda r: math.log1p(J * r) / lam / 1e6, R, 1e-4)
    close('σt = ∂t/∂R · σR', out['Analysis Age SD'].iloc[0], dtdR * sR, 1e-7)


if __name__ == '__main__':
    test_partials()
    test_systematic_components()
    test_min_full_external()
    test_weighted_mean_and_scatter()
    test_york()
    test_isochron()
    test_mam_density()
    test_monitor_conversions()
    print('ALL PASSED')
    test_tool_equations()
