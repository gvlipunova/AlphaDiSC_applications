"""
S-curves (Mdot as the parameter along the curve) at fixed radii for M = 10 Msun, alpha = 0.1,
Bell & Lin (1994) opacities + ideal gas, radiative transport, no advection.

Models:
  noirr                   -- no irradiation
  zero_C0.5, zero_C0.9    -- simple scheme, Q_irr = C (1/12)(z0/r) Mdot c^2 / 4 pi r^2  (Q_irr follows the local Mdot)
  cpl1.7_100keV_C0.9      -- spectral scheme, L_X = 0.9 Mdot c^2, hard cutoff PL + Compton heating
  bb1keV_C0.9             -- spectral scheme, L_X = 0.9 Mdot c^2, blackbody 1 keV (r = 20 rg only)
  Qfix_1e+20..1e+23       -- simple scheme with fixed Q_irr [erg/s/cm^2] (r = 20 rg only)

Each (radius, model) curve is traced along increasing Mdot, starting from the previous solution.
Number of worker processes: environment variable NPROC (default 8).

Usage: python3 scurve.py run basic|spectral [outdir]   -- compute a group, one json per curve in outdir/scurve_parts
       python3 scurve.py merge [outdir]                -- merge parts into scurves.json / scurves.dat
"""
import os
import sys
import json
import time
import warnings
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
warnings.filterwarnings('ignore')

from irr_analytic import (BellLinExternalIrradiation, BellLinIrrZero, robust_fit_z0, spec_bb,  # noqa: E402
                          spec_cutoffpl, G, c, M_sun)
from alpha_disc import vs  # noqa: E402

M = 10 * M_sun
ALPHA = 0.1
MDOT_EDD = 1.39e18 * M / M_sun
RG = 2 * G * M / c ** 2
F_GEOM = 1 / 12
R_RG = [10, 20, 100, 1000]
QFIX = [1e20, 1e21, 1e22, 1e23]
MDOT_GRID = np.geomspace(1e-3, 1.0, 49)
ZGRID = np.geomspace(1e-3, 1.5, 130)
NPROC = int(os.environ.get("NPROC", 8))  # number of worker processes

SPEC = {
    'cpl1.7_100keV': dict(E=np.geomspace(0.1, 300, 80), f=spec_cutoffpl, kw=dict(Gamma=1.7, Ecut=100.0), compton=True),
    'bb1keV': dict(E=np.geomspace(0.1, 20, 60), f=spec_bb, kw=dict(kT=1.0), compton=False),
}

GROUPS = {
    'basic': [(x, m) for x in R_RG for m in ('noirr', 'zero_C0.5', 'zero_C0.9')]
             + [(20, f'Qfix_{q:.0e}') for q in QFIX],
    'spectral': [(x, 'cpl1.7_100keV_C0.9') for x in R_RG] + [(20, 'bb1keV_C0.9')],
}


def F_of(r, Mdot):
    return Mdot * np.sqrt(G * M * r) * (1 - np.sqrt(3 * RG / r))


def rec(s, model, x, mdot, extra=None):
    kap, rho, T, P, Sig = s.parameters_C()
    d = dict(model=model, r_rg=x, mdot=mdot, Mdot=mdot * MDOT_EDD, Sigma0=Sig, T_c=T, rho_c=rho, z0r=s.z0 / s.r,
             Prad_Pgas_c=s.rad_pressure(T) / P, Teff=s.Teff, Q_vis=s.Q0)
    if extra:
        d.update(extra)
    return d


def fit1d(s, z_prev):
    if z_prev is not None:
        try:
            return robust_fit_z0(s, zgrid=np.geomspace(z_prev / 1.4, z_prev * 1.4, 15))
        except Exception:
            pass
    return robust_fit_z0(s, zgrid=ZGRID)


def make_1d(model, r, Mdot):
    F = F_of(r, Mdot)
    if model == 'noirr':
        return vs.IdealBellLin1994VerticalStructure(M, ALPHA, r, F)
    if model.startswith('zero_C'):
        return BellLinIrrZero(M, ALPHA, r, F, Mdot, C=float(model[6:]), cos_theta_irr_exp=F_GEOM)
    if model.startswith('Qfix_'):
        return BellLinIrrZero(M, ALPHA, r, F, Mdot, C=0.0, Q_irr_fixed=float(model[5:]), cos_theta_irr_exp=F_GEOM)
    raise ValueError(model)


def curve(args):
    x, model, outdir = args
    t0 = time.time()
    r = x * RG
    out, z_prev, Sig_prev = [], None, None
    for mdot in MDOT_GRID:
        Mdot = mdot * MDOT_EDD
        try:
            if '_C0.9' in model and model.split('_C')[0] in SPEC:
                sp = SPEC[model.split('_C')[0]]
                if z_prev is None:  # start from the non-irradiated solution
                    s0 = make_1d('noirr', r, Mdot)
                    z_prev = fit1d(s0, None)
                    Sig_prev = s0.parameters_C()[4]
                    z_prev_noirr = z_prev
                s0 = make_1d('noirr', r, Mdot)
                z_n = fit1d(s0, z_prev)
                S_n = s0.parameters_C()[4]
                # starting estimates: continuation first, then the non-irradiated solution, then perturbed
                # ('try higher Sigma0_par or smaller z0r' as IrrNotConvergeError suggests)
                starts = [(z_prev, Sig_prev), (z_n, S_n)] + [(z_n * fz, S_n * fs) for fz, fs in
                                                             [(1, 1.2), (0.97, 1.1), (1, 1.5), (0.95, 1.3), (0.9, 2.0)]]
                last = None
                for z_est, S_est in starts:
                    try:
                        s = BellLinExternalIrradiation(M, ALPHA, r, F_of(r, Mdot), nu_irr=sp['E'],
                                                       spectrum_irr=sp['f'], L_X_irr=0.9 * Mdot * c ** 2,
                                                       spectrum_irr_par='E_in_keV', kwargs_spectrum_irr=sp['kw'],
                                                       cos_theta_irr_exp=F_GEOM, compton_heating=sp['compton'])
                        res = s.fit(z0r_estimation=z_est, Sigma0_estimation=S_est)
                        s.y_c()
                        if res.cost > 1e-10:
                            raise RuntimeError(f'not converged, cost={res.cost:g}')
                        break
                    except Exception as e:
                        last = e
                else:
                    raise last
                qi, qt, qp = s.irr_budget()
                d = rec(s, model, x, mdot, dict(Q_irr=qp, T_irr=s.T_irr, Q_inc=qi, Q_top=qt, cost=float(res.cost)))
                Sig_prev = d['Sigma0']
            else:
                s = make_1d(model, r, Mdot)
                fit1d(s, z_prev)
                ex = dict(Q_irr=0.0) if model == 'noirr' else dict(Q_irr=s.Q_irr, T_irr=s.T_irr)
                d = rec(s, model, x, mdot, ex)
            z_prev = d['z0r']
            out.append(d)
        except Exception as e:
            out.append(dict(model=model, r_rg=x, mdot=mdot, error=str(e)[:150]))
            z_prev = None  # restart from a full scan
    os.makedirs(os.path.join(outdir, 'scurve_parts'), exist_ok=True)
    with open(os.path.join(outdir, 'scurve_parts', f'{model}_r{x:g}.json'), 'w') as f:
        json.dump(out, f, default=float)
    nerr = sum('error' in d for d in out)
    return f'{model} r={x:g}: {len(out) - nerr}/{len(out)} ok, {time.time() - t0:.0f} s'


def run(group, outdir):
    tasks = [(x, m, outdir) for x, m in GROUPS[group]]
    with Pool(min(NPROC, len(tasks))) as pool:
        for msg in pool.imap_unordered(curve, tasks, chunksize=1):
            print(msg, flush=True)


def merge(outdir):
    pdir = os.path.join(outdir, 'scurve_parts')
    rows = [d for fn in sorted(os.listdir(pdir)) for d in json.load(open(os.path.join(pdir, fn)))]
    json.dump(rows, open(os.path.join(outdir, 'scurves.json'), 'w'), indent=1, default=float)
    keys = ['r_rg', 'model', 'mdot', 'Mdot', 'Sigma0', 'Teff', 'T_c', 'rho_c', 'z0r', 'Prad_Pgas_c', 'Q_irr', 'Q_vis']
    with open(os.path.join(outdir, 'scurves.dat'), 'w') as f:
        f.write('# ' + ' '.join(keys) + '\n')
        for d in sorted(rows, key=lambda d: (d['r_rg'], d['model'], d['mdot'])):
            if 'error' in d:
                f.write(f"# {d['r_rg']:g} {d['model']} {d['mdot']:g} ERROR {d['error']}\n")
            else:
                f.write(' '.join(d[k] if k == 'model' else f'{d.get(k, np.nan):.6g}' for k in keys) + '\n')
    print(f"merged {len(rows)} rows, {sum('error' in d for d in rows)} failed")


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'run':
        run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, 'output'))
    else:
        merge(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'output'))
