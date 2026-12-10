"""Estimate of the radial advection term for the non-irradiated vertical structures (r = 20 rg by default).

Q_adv = Sigma v_r <T ds/dr> = -(Mdot / 2 pi r^2) <T ds/dln r>, both disc sides together, where
<...> = int_0^1 (...) dm averages over the mass fraction m = S(z)/S(0) and the radial derivative is taken at
fixed m and fixed Mdot from two stationary vertical structures at r(1 -+ eps). Entropy per unit mass of an ideal
gas (mu = 0.6) plus radiation: s = (R/mu) [ (3/2) ln T - ln rho ] + (4/3) a T^3 / rho.
Compared with Q_vis+ = 2 Q0 (both sides). Also returns the usual one-zone form
Q_adv = (Mdot / 2 pi r^2) (Pi/Sigma) xi, i.e. xi = -<T ds/dlnr> / <P_tot/rho>.

Usage: python3 advection.py [r_rg ...]   ->  output/advection.json
"""
import os
import sys
import json
import warnings

import numpy as np
from scipy.integrate import trapezoid

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scurve import make_1d, fit1d, MDOT_EDD, RG, M  # noqa: E402
from alpha_disc.vs import Vars  # noqa: E402

R_GAS, A_RAD, G = 8.314462618e7, 7.5657e-15, 6.674e-8
MU = 0.6
EPS = 0.02
NT = 600


def profile(r, Mdot, z_prev=None):
    s = make_1d('noirr', r, Mdot)
    z = fit1d(s, z_prev)
    t = np.linspace(0, 1, NT)
    y = s.integrate(t)[0]
    S = y[Vars.S] * s.sigma_norm
    T = y[Vars.T] * s.T_norm
    Pg = y[Vars.P] * s.P_norm
    rho = s.rho(y, full_output=True)[0]
    return s, z, dict(m=S / S[-1], T=T, rho=rho, P=Pg + A_RAD * T ** 4 / 3, Sigma0=S[-1])


def entropy(p):
    return R_GAS / MU * (1.5 * np.log(p['T']) - np.log(p['rho'])) + (4 / 3) * A_RAD * p['T'] ** 3 / p['rho']


def advection(x, mdot, z_prev=None):
    r = x * RG
    Mdot = mdot * MDOT_EDD
    s0, z0, p0 = profile(r, Mdot, z_prev)
    _, _, p1 = profile(r * (1 - EPS), Mdot, z0)
    _, _, p2 = profile(r * (1 + EPS), Mdot, z0)
    m = p0['m'][1:]  # skip the surface point m = 0 (rho -> 0)
    s1 = np.interp(m, p1['m'], entropy(p1))
    s2 = np.interp(m, p2['m'], entropy(p2))
    Tdsdlnr = np.interp(m, p0['m'], p0['T']) * (s2 - s1) / np.log((1 + EPS) / (1 - EPS))
    mean_Tds = trapezoid(Tdsdlnr, m)
    Pi_Sigma = trapezoid(p0['P'][1:] / p0['rho'][1:], m)
    Q_adv = -Mdot / (2 * np.pi * r ** 2) * mean_Tds
    vK2 = G * M / r
    return dict(r_rg=x, mdot=mdot, z0r=s0.z0 / r, Sigma0=p0['Sigma0'], Q_vis_tot=2 * s0.Q0, Q_adv=Q_adv,
                ratio=Q_adv / (2 * s0.Q0), xi=-mean_Tds / Pi_Sigma, Pi_Sigma_vK2=Pi_Sigma / vK2,
                Prad_Pgas_c=A_RAD * p0['T'][-1] ** 4 / 3 / (p0['P'][-1] - A_RAD * p0['T'][-1] ** 4 / 3)), z0


if __name__ == '__main__':
    radii = [float(a) for a in sys.argv[1:]] or [20.0]
    out = []
    for x in radii:
        z = None
        for mdot in np.geomspace(1e-3, 0.42, 16):
            try:
                d, z = advection(x, mdot, z)
                out.append(d)
                print(f"r={x:5.0f} mdot={mdot:7.4f} z0/r={d['z0r']:.4f} Sigma0={d['Sigma0']:8.1f} "
                      f"Prad/Pgas={d['Prad_Pgas_c']:7.2f} Qadv/Qvis={d['ratio']:.2e} xi={d['xi']:.2f} "
                      f"(Pi/Sigma)/vK2={d['Pi_Sigma_vK2']:.2e}", flush=True)
            except Exception as e:
                print(f"r={x} mdot={mdot:.4f} failed: {str(e)[:80]}", flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'output', 'advection.json'), 'w') as f:
        json.dump(out, f, indent=1)
