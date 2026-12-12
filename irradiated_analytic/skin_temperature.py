"""Temperature of the X-ray-heated skin against depth (Table O.4 of Paper II, Appendix app:skin).

Balance per electron of non-relativistic Compton heating/cooling by the X-rays (beam + diffuse field) and by the
disc's outgoing thermal radiation against bremsstrahlung, times f_line = 1 or 5 for line cooling:
  sigma_T c (4k/m_e c^2) [u_X (T_IC - T) + u_d (T_d - T)] = f_line 2.0e-27 T^1/2 n_e,
u_X = Q_inc [exp(-s)/cos + 2 (1 - exp(-s))] / c,  u_d = 2 Q_out / c,  s = kappa_T Sigma / cos,
P = g (1 - Gamma) Sigma,  n_e = 0.513 P / kT,  T_IC = <E>/4k.
Models (MOD): r = 10 r_g and 1e5 r_g, C = 0.9, Mdot = 0.1 Mdot_Edd (see skin_illustration.py).
Prints, per spectrum and f_line, the vertical tau_T down to which T > 1e7 K and T > 3e7 K.
"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import irr_analytic as ia
from scipy.integrate import simpson
k, me_c2, sT, c, sig = 1.380649e-16, 8.187e-7, 6.652e-25, 2.998e10, 5.6704e-5
keV = 1.602e-9; KT = 0.34
SPEC = {'bb1keV': (np.geomspace(0.1, 20, 400), ia.spec_bb, dict(kT=1.0)),
        'cpl1.4_8keV': (np.geomspace(0.1, 10, 400), ia.spec_cutoffpl, dict(Gamma=1.4, Ecut=8.0)),
        'cpl1.7_100keV': (np.geomspace(0.1, 300, 400), ia.spec_cutoffpl, dict(Gamma=1.7, Ecut=100.0))}
TX = {}
for n, (E, f, kw) in SPEC.items():
    F = f(E, **kw)
    TX[n] = simpson(E * F, x=E) / simpson(F, x=E) * keV / (4 * k)
    print(f'{n:14s} T_IC (non-rel.) = {TX[n]:.3g} K')
# radius: cos, Gamma, g [cm/s2], Q_inc, Q_soft (outgoing thermal), T_soft
G, Msun = 6.674e-8, 1.989e33
MOD = {'10 r_g': dict(cos=0.0065, Gam=0.37, g=1.19e11, Qinc=6.65e20, Qs=3.87e21 + 0.5 * 6.65e20, Ts=0.96 * 2.9e6),
       '1e5 r_g': dict(cos=0.0053, Gam=0.0, g=971.0, Qinc=5.45e12, Qs=0.5 * 5.45e12, Ts=0.96 * 1.5e4)}
Tg = np.geomspace(1e5, 3e8, 4000)

def T_hot(S, m, TXs, line=1.0):
    s = KT * S / m['cos']
    uX = m['Qinc'] * (np.exp(-s) / m['cos'] + 2 * -np.expm1(-s)) / c
    us = 2 * m['Qs'] / c
    P = m['g'] * (1 - m['Gam']) * S
    heat = sT * c * 4 * k / me_c2 * (uX * (TXs - Tg) + us * (m['Ts'] - Tg))
    cool = 2.0e-27 * np.sqrt(Tg) * 0.513 * P / (k * Tg) * line
    f = heat - cool
    i = np.flatnonzero((f[:-1] > 0) & (f[1:] <= 0))
    TC = (uX * TXs + us * m['Ts']) / (uX + us)
    return (Tg[i[-1]] if i.size else np.nan), TC, uX * c / (c * P)

S = np.geomspace(1e-6, 1, 3000)
for rn, m in MOD.items():
    print(f'\n=== {rn}: cos={m["cos"]}, beam layer tau_v < {m["cos"]}')
    for n in SPEC:
        for line in (1.0, 5.0):
            T = np.array([T_hot(x, m, TX[n], line)[0] for x in S])
            TC0 = T_hot(1e-6, m, TX[n])[1]
            hot = np.isfinite(T)
            Send = S[hot][-1] if hot.any() else 0
            out = []
            for Tlim in (1e7, 3e7):
                ok = hot & (T > Tlim)
                out.append(KT * S[ok][-1] if ok.any() else 0.0)
            Tmid = T[np.argmin(abs(KT * S - m['cos']))]
            print(f'{n:14s} cool x{line:g}: T_C(top)={TC0:.2g} K  T(tau_v=cos)={Tmid:.2g}  '
                  f'tau_v(T>1e7)={out[0]:.4f} ({out[0]/m["cos"]:.1f} slant)  tau_v(T>3e7)={out[1]:.4f} ({out[1]/m["cos"]:.1f})  '
                  f'hot branch ends tau_v={KT*Send:.4f} ({KT*Send/m["cos"]:.1f}), T there={T[hot][-1] if hot.any() else 0:.2g}')
