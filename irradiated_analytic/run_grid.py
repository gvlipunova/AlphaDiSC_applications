"""
Vertical structure of an irradiated alpha-disc around a 10 Msun BH, Mdot = 0.1 Mdot_Edd, alpha = 0.1,
r = 10..1000 rg (rg = 2GM/c^2), analytic opacities (Bell & Lin 1994) + ideal gas, radiative transport.

Irradiation: Q_irr,inc = C cos(theta) Mdot c^2 / (4 pi r^2), cos(theta) = f_geom z0/r, f_geom = 1/12,
C = 0.5, 0.9.  Schemes:
  'noirr'          -- no irradiation
  'zero'           -- Q_irr,inc fully thermalised at the photosphere (spectrum-independent)
  '<spectrum>'     -- Mescheryakov et al. (2011) two-stream X-ray penetration, L_X = C Mdot c^2

Usage: python3 run_grid.py [outdir]
"""
import os
import sys
import json
import warnings
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
warnings.filterwarnings('ignore')

from irr_analytic import (BellLinExternalIrradiation, BellLinIrrZero, robust_fit_z0, spec_bb,  # noqa: E402
                          spec_cutoffpl, G, c, M_sun, sigmaSB, Vars)
from alpha_disc import vs  # noqa: E402

M = 10 * M_sun
ALPHA = 0.1
MDOT = 0.1 * 1.39e18 * M / M_sun  # Mdot_Edd = 1.39e18 (M/Msun) g/s as in alpha_disc.profiles
RG = 2 * G * M / c ** 2
F_GEOM = 1 / 12
C_LIST = [0.5, 0.9]
R_RG = np.geomspace(10, 1000, 21)
R_PROFILES = [10, 100, 1000]

SPECTRA = {
    'bb1keV': dict(E=np.geomspace(0.1, 20, 60), f=spec_bb, kw=dict(kT=1.0), compton=False,
                   label='blackbody kT=1 keV'),
    'cpl1.4_8keV': dict(E=np.geomspace(0.1, 10, 50), f=spec_cutoffpl, kw=dict(Gamma=1.4, Ecut=8.0), compton=False,
                        label=r'cutoff PL $\Gamma$=1.4, $E_c$=8 keV'),
    'cpl1.7_100keV': dict(E=np.geomspace(0.1, 300, 80), f=spec_cutoffpl, kw=dict(Gamma=1.7, Ecut=100.0),
                          compton=True, label=r'cutoff PL $\Gamma$=1.7, $E_c$=100 keV (+Compton heating)'),
    'cpl1.7_100keV_noC': dict(E=np.geomspace(0.1, 300, 80), f=spec_cutoffpl, kw=dict(Gamma=1.7, Ecut=100.0),
                              compton=False, label=r'cutoff PL $\Gamma$=1.7, $E_c$=100 keV (no Compton heating)'),
}

NT = 200  # vertical profile points


def F_vis(r):
    return MDOT * np.sqrt(G * M * r) * (1 - np.sqrt(3 * RG / r))


def summarize(s, scheme, C, x, extra=None):
    kap, rho, T, P, Sig = s.parameters_C()
    d = dict(r_rg=x, scheme=scheme, C=C, z0r=s.z0 / s.r, Sigma0=Sig, T_c=T, rho_c=rho, Pgas_c=P,
             Prad_Pgas_c=s.rad_pressure(T) / P, kappa_c=kap, Teff=s.Teff, Q_vis=s.Q0, tau=s.tau())
    if extra:
        d.update(extra)
    return d


def profile(s):
    t = np.linspace(0, 1, NT)
    y = s.integrate(t)[0]
    S, P, Q, T = y[Vars.S] * s.sigma_norm, y[Vars.P] * s.P_norm, y[Vars.Q] * s.Q_norm, y[Vars.T] * s.T_norm
    rho = s.law_of_rho(P, T, False)
    kap = np.array([s.law_of_opacity(ri, Ti, 0.0) for ri, Ti in zip(rho, T)], dtype=float)
    return dict(z=(1 - t) * s.z0, Sigma=S, Pgas=P, Q=Q, T=T, rho=rho, kappa=kap)


def run_radius(x):
    r = x * RG
    F = F_vis(r)
    out, prof = [], {}
    want_prof = any(np.isclose(x, R_PROFILES))

    s0 = vs.IdealBellLin1994VerticalStructure(M, ALPHA, r, F)
    z0r0 = robust_fit_z0(s0)
    out.append(summarize(s0, 'noirr', 0.0, x))
    Sig0 = out[-1]['Sigma0']
    if want_prof:
        prof['noirr'] = profile(s0)

    for C in C_LIST:
        try:
            sz = BellLinIrrZero(M, ALPHA, r, F, MDOT, C=C, cos_theta_irr_exp=F_GEOM)
            robust_fit_z0(sz)
            out.append(summarize(sz, 'zero', C, x, dict(T_irr=sz.T_irr, cos_theta=sz.cos_theta_irr,
                                                        Q_inc=sz.Q_irr, Q_top=sz.Q_irr, Q_ph=sz.Q_irr)))
            if want_prof:
                prof[f'zero_C{C}'] = profile(sz)
        except Exception as e:
            out.append(dict(r_rg=x, scheme='zero', C=C, error=str(e)[:200]))

        for name, sp in SPECTRA.items():
            try:
                s = BellLinExternalIrradiation(M, ALPHA, r, F, nu_irr=sp['E'], spectrum_irr=sp['f'],
                                               L_X_irr=C * MDOT * c ** 2, spectrum_irr_par='E_in_keV',
                                               kwargs_spectrum_irr=sp['kw'], cos_theta_irr_exp=F_GEOM,
                                               compton_heating=sp['compton'])
                res = s.fit(z0r_estimation=z0r0, Sigma0_estimation=Sig0)
                s.y_c()  # sets Sigma_ph, T_irr for the final state
                qi, qt, qp = s.irr_budget()
                d = summarize(s, name, C, x, dict(T_irr=s.T_irr, cos_theta=s.cos_theta_irr, Q_inc=qi, Q_top=qt,
                                                  Q_ph=qp, Sigma_ph=s.Sigma_ph, cost=float(res.cost)))
                out.append(d)
                if want_prof:
                    p = profile(s)
                    # X-ray heating rate per unit volume inside the structure
                    t = np.linspace(0, 1, NT)
                    y = s.integrate(t)[0]
                    p['eps_X'] = np.array([s.epsilon(y[:, i], t[i]) for i in range(NT)])
                    prof[f'{name}_C{C}'] = p
            except Exception as e:
                out.append(dict(r_rg=x, scheme=name, C=C, error=str(e)[:200]))
    return out, (x, prof) if want_prof else None


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    with Pool(min(len(R_RG), int(os.environ.get("NPROC", 8)))) as pool:
        results = pool.map(run_radius, R_RG)
    rows = [d for out, _ in results for d in out]
    with open(os.path.join(outdir, 'radial_summary.json'), 'w') as f:
        json.dump(rows, f, indent=1, default=float)
    profs = {f'{x:g}': {k: {kk: vv.tolist() for kk, vv in v.items()} for k, v in p.items()}
             for _, pr in results if pr is not None for x, p in [pr]}
    with open(os.path.join(outdir, 'vertical_profiles.json'), 'w') as f:
        json.dump(profs, f)
    # plain-text table
    keys = ['r_rg', 'scheme', 'C', 'z0r', 'Sigma0', 'T_c', 'rho_c', 'Prad_Pgas_c', 'tau', 'Teff', 'T_irr',
            'cos_theta', 'Q_inc', 'Q_top', 'Q_ph', 'Q_vis']
    with open(os.path.join(outdir, 'radial_summary.dat'), 'w') as f:
        f.write('# ' + ' '.join(keys) + '\n')
        for d in rows:
            if 'error' in d:
                f.write(f"# {d['r_rg']:g} {d['scheme']} {d['C']} ERROR {d['error']}\n")
                continue
            f.write(' '.join(f'{d.get(k, np.nan):.6g}' if k != 'scheme' else d[k] for k in keys) + '\n')
    nerr = sum('error' in d for d in rows)
    print(f'{len(rows)} structures, {nerr} failed; written to {outdir}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'output'))
