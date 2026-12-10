"""
Where does the X-ray energy go in the spectral (Mescheryakov et al. 2011) scheme, and what is its effect?

  radial   : Mdot = 0.1 Mdot_Edd, C = 0.9, cos(theta) = z0/(12 r), r = 10..1000 rg, three spectra,
             couplings 'code' (only the net X-ray flux crossing tau_R = 2/3 heats the photosphere, as in mesa_vs)
             and 'grey' (grey Eddington radiative equilibrium: sigma T_irr^4(tau) = Q_abs/2 + 3/4 int_0^tau F_X dtau).
             Energy budget, photospheric temperature, structure; F_X(Sigma, E) profiles at 10, 100, 1000 rg.
  scurve S : S-curves at r = 20 rg with FIXED incident flux Q_inc = 1e20..1e23 erg/s/cm^2, cos(theta) = 0.005,
             spectrum S (bb1keV or cpl1.7_100keV), both couplings.

Usage: python3 xray_budget.py radial | scurve bb1keV|cpl1.7_100keV [code,grey,greyNF]   (at most 8 processes)
  greyNF = grey temperature law but the radiation force of the reprocessed X-ray flux above tau_R=2/3 neglected
  (with that force, Q_abs above the local Eddington flux c g/kappa has no hydrostatic atmosphere).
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

from irr_analytic import BellLinSpectral, BellLinIrrZero, robust_fit_z0, spec_bb, spec_cutoffpl, sigmaSB  # noqa
from scurve import M, ALPHA, MDOT_EDD, RG, F_of, make_1d, fit1d, c  # noqa: E402
from alpha_disc import vs  # noqa: E402

OUT = os.path.join(HERE, 'output', 'xray')
NPROC = int(os.environ.get("NPROC", 8))  # number of worker processes
SPEC = {
    'bb1keV': dict(E=np.geomspace(0.1, 20, 60), f=spec_bb, kw=dict(kT=1.0), compton=False),
    'cpl1.4_8keV': dict(E=np.geomspace(0.1, 10, 50), f=spec_cutoffpl, kw=dict(Gamma=1.4, Ecut=8.0), compton=False),
    'cpl1.7_100keV': dict(E=np.geomspace(0.1, 300, 80), f=spec_cutoffpl, kw=dict(Gamma=1.7, Ecut=100.0), compton=True),
}
COUPLINGS = ['code', 'grey']


def spectral(r, Mdot, sname, coupling, L_X, cos_theta=None):
    sp = SPEC[sname]
    irr_force = True
    if coupling == 'greyNF':  # grey temperature law, radiation force of the reprocessed flux neglected
        coupling, irr_force = 'grey', False
    return BellLinSpectral(M, ALPHA, r, F_of(r, Mdot), nu_irr=sp['E'], spectrum_irr=sp['f'], L_X_irr=L_X,
                           spectrum_irr_par='E_in_keV', kwargs_spectrum_irr=sp['kw'], cos_theta_irr=cos_theta,
                           cos_theta_irr_exp=1 / 12, compton_heating=sp['compton'], coupling=coupling,
                           irr_force=irr_force)


def fit_spectral(make, z_est, S_est):
    last = None
    for fz, fs in [(1, 1), (1, 1.3), (0.95, 1.2), (0.9, 2.0)]:
        try:
            s = make()
            res = s.fit(z0r_estimation=z_est * fz, Sigma0_estimation=S_est * fs)
            if res.cost > 1e-10:
                raise RuntimeError(f'cost={res.cost:g}')
            s.y_c()
            return s
        except Exception as e:
            last = e
            if type(e).__name__ == 'NoHydrostaticAtmosphere':  # physical, not a bad start: no retry
                break
    raise last


def summary(s, **kw):
    kap, rho, T, P, Sig = s.parameters_C()
    d = dict(z0r=s.z0 / s.r, Sigma0=Sig, T_c=T, Teff_vis=s.Teff, Q_vis=s.Q0, Prad_Pgas_c=s.rad_pressure(T) / P)
    d.update(kw)
    return d


# ------------------------------------------------ radial -------------------------------------------------------
R_RG = np.geomspace(10, 1000, 21)
R_PROF = [10, 100, 1000]


def radial_task(x):
    r = x * RG
    Mdot = 0.1 * MDOT_EDD
    out, prof = [], {}
    s0 = make_1d('noirr', r, Mdot)
    z0 = fit1d(s0, None)
    S0 = s0.parameters_C()[4]
    out.append(summary(s0, r_rg=x, model='noirr', T_ph=s0.Teff))
    sz = BellLinIrrZero(M, ALPHA, r, F_of(r, Mdot), Mdot, C=0.9, cos_theta_irr_exp=1 / 12)
    robust_fit_z0(sz)
    out.append(summary(sz, r_rg=x, model='simple', Q_inc=sz.Q_irr, Q_top=sz.Q_irr, Q_ph=sz.Q_irr, Q_couple=sz.Q_irr,
                       T_ph=(sz.Teff ** 4 + sz.T_irr ** 4) ** 0.25, cos_theta=sz.cos_theta_irr))
    for sname in SPEC:
        for cpl in COUPLINGS:
            try:
                s = fit_spectral(lambda: spectral(r, Mdot, sname, cpl, 0.9 * Mdot * c ** 2), z0, S0)
                qi, qt, qp, qc = s.irr_budget()
                out.append(summary(s, r_rg=x, model=f'{sname}_{cpl}', Q_inc=qi, Q_top=qt, Q_ph=qp, Q_couple=qc,
                                   Sigma_ph=s.Sigma_ph, T_ph=(s.Teff ** 4 + qc / sigmaSB) ** 0.25,
                                   cos_theta=s.cos_theta_irr))
                if cpl == 'code' and any(np.isclose(x, R_PROF)):
                    Sg, H = s.Fx_profile()
                    Fn = s.F_nu_irr * s.cos_theta_irr  # incident normal flux per unit frequency
                    # steep-incidence reference (cos theta = 0.5; cos theta = 1 hits the two-stream k*zeta0 = 1 pole)
                    s.cos_theta_irr_key = True
                    s.cos_theta_irr = 0.5
                    Sg2, H2 = s.Fx_profile()
                    prof[sname] = dict(E=SPEC[sname]['E'].tolist(), Sigma=Sg.tolist(), Sigma_ph=s.Sigma_ph,
                                       Hnu_over_Finc=(H / Fn).tolist(), Hnu05_over_Finc=(H2 / (s.F_nu_irr * 0.5)).tolist(),
                                       Fnu=s.F_nu_irr.tolist(), nu=s.nu_irr.tolist(), cos_theta=float(Fn[0] / s.F_nu_irr[0]))
            except Exception as e:
                out.append(dict(r_rg=x, model=f'{sname}_{cpl}', error=str(e)[:150]))
    return out, (x, prof)


def run_radial():
    os.makedirs(OUT, exist_ok=True)
    rows, profs = [], {}
    with Pool(NPROC) as pool:
        for out, (x, prof) in pool.imap_unordered(radial_task, R_RG, chunksize=1):
            rows += out
            if prof:
                profs[f'{x:g}'] = prof
            print(f'r={x:.4g} done, {sum("error" in d for d in out)} failed', flush=True)
    json.dump(rows, open(os.path.join(OUT, 'radial_budget.json'), 'w'), indent=1, default=float)
    json.dump(profs, open(os.path.join(OUT, 'profiles.json'), 'w'))


# ------------------------------------------------ S-curves -----------------------------------------------------
X_S = 20
QINC = [1e20, 1e21, 1e22, 1e23]
COS_FIX = 0.005
MDOT_S = np.geomspace(1e-3, 1.0, 33)


def scurve_task(args):
    sname, cpl, Qinc = args
    t0 = time.time()
    r = X_S * RG
    L_X = Qinc * 4 * np.pi * r ** 2 / COS_FIX
    out, prev = [], None
    for mdot in MDOT_S:
        Mdot = mdot * MDOT_EDD
        try:
            s0 = make_1d('noirr', r, Mdot)
            zn = fit1d(s0, prev[0] if prev else None)
            Sn = s0.parameters_C()[4]
            s = None
            for z_est, S_est in ([prev] if prev else []) + [(zn, Sn)]:
                try:
                    s = fit_spectral(lambda: spectral(r, Mdot, sname, cpl, L_X, cos_theta=COS_FIX), z_est, S_est)
                    break
                except Exception as e:
                    err = e
            if s is None:
                raise err
            qi, qt, qp, qc = s.irr_budget()
            d = summary(s, r_rg=X_S, model=f'{sname}_{cpl}_Q{Qinc:.0e}', mdot=mdot, Q_inc=qi, Q_top=qt, Q_ph=qp,
                        Q_couple=qc, Sigma_ph=s.Sigma_ph, T_ph=(s.Teff ** 4 + qc / sigmaSB) ** 0.25)
            prev = (d['z0r'], d['Sigma0'])
            out.append(d)
        except Exception as e:
            out.append(dict(r_rg=X_S, model=f'{sname}_{cpl}_Q{Qinc:.0e}', mdot=mdot, error=str(e)[:150]))
            prev = None
    pdir = os.path.join(OUT, 'scurve_parts')
    os.makedirs(pdir, exist_ok=True)
    json.dump(out, open(os.path.join(pdir, f'{sname}_{cpl}_Q{Qinc:.0e}.json'), 'w'), default=float)
    return f'{sname} {cpl} Q={Qinc:.0e}: {sum("error" not in d for d in out)}/{len(out)} ok, {time.time() - t0:.0f} s'


def run_scurve(sname, couplings=None, qlist=None):
    tasks = [(sname, cpl, q) for cpl in (couplings or COUPLINGS) for q in (qlist or QINC)]
    with Pool(NPROC) as pool:
        for msg in pool.imap_unordered(scurve_task, tasks, chunksize=1):
            print(msg, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'radial':
        run_radial()
    else:
        run_scurve(sys.argv[2], sys.argv[3].split(',') if len(sys.argv) > 3 else None,
                   [float(q) for q in sys.argv[4].split(',')] if len(sys.argv) > 4 else None)
