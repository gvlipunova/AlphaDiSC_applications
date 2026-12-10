"""Plots for run_grid.py output.  Usage: python3 plot_grid.py [outdir]"""
import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'output')

rows = [d for d in json.load(open(os.path.join(outdir, 'radial_summary.json'))) if 'error' not in d]
prof = json.load(open(os.path.join(outdir, 'vertical_profiles.json')))

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
STYLE = {  # scheme -> (color, label)
    'noirr': ('#666666', 'no irradiation'),
    'zero': (INK, 'simple: $Q_{\\rm irr}$ thermalised at photosphere'),
    'bb1keV': ('#257de0', 'blackbody kT = 1 keV'),
    'cpl1.4_8keV': ('#f47230', 'cutoff PL Γ=1.4, $E_c$=8 keV'),
    'cpl1.7_100keV': ('#00b894', 'cutoff PL Γ=1.7, $E_c$=100 keV, +Compton heat.'),
    'cpl1.7_100keV_noC': ('#6a4ce2', 'cutoff PL Γ=1.7, $E_c$=100 keV, no Compton'),
}
LS = {0.5: '--', 0.9: '-', 0.0: ':'}
plt.rcParams.update({'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'lines.linewidth': 2, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})


def series(scheme, C, key):
    rr = sorted([d for d in rows if d['scheme'] == scheme and d['C'] == C], key=lambda d: d['r_rg'])
    return np.array([d['r_rg'] for d in rr]), np.array([d[key] if callable(key) is False else key(d) for d in rr])


def sel(scheme, C):
    rr = sorted([d for d in rows if d['scheme'] == scheme and d['C'] == C], key=lambda d: d['r_rg'])
    return rr


r0 = np.array([d['r_rg'] for d in sel('noirr', 0.0)])
z0 = np.array([d['z0r'] for d in sel('noirr', 0.0)])

# ------------------------------------------------ radial figure --------------------------------------
fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
ax = ax.ravel()
irr_schemes = ['zero', 'bb1keV', 'cpl1.4_8keV', 'cpl1.7_100keV', 'cpl1.7_100keV_noC']

a = ax[0]
a.plot(r0, z0, color=STYLE['noirr'][0], ls=':', label=STYLE['noirr'][1])
for sc in irr_schemes:
    for C in (0.5, 0.9):
        rr = sel(sc, C)
        a.plot([d['r_rg'] for d in rr], [d['z0r'] for d in rr], color=STYLE[sc][0], ls=LS[C], lw=1.5)
a.set(xscale='log', xlabel='$r / r_g$', ylabel='$z_0 / r$', title='photospheric half-thickness')

a = ax[1]
for sc in irr_schemes:
    for C in (0.5, 0.9):
        rr = sel(sc, C)
        a.plot([d['r_rg'] for d in rr], [100 * (d['z0r'] / z - 1) for d, z in zip(rr, z0)],
               color=STYLE[sc][0], ls=LS[C], lw=1.5)
a.axhline(0, color=INK2, lw=1)
a.set(xscale='log', xlabel='$r / r_g$', ylabel=r'$\Delta z_0 / z_0$  [%]', title='change of $z_0$ vs no irradiation')

a = ax[2]
rr = sel('bb1keV', 0.9)
a.plot([d['r_rg'] for d in rr], [d['Q_inc'] / d['Q_vis'] for d in rr], color=INK, ls='-',
       label='incident, C=0.9')
rr = sel('bb1keV', 0.5)
a.plot([d['r_rg'] for d in rr], [d['Q_inc'] / d['Q_vis'] for d in rr], color=INK, ls='--',
       label='incident, C=0.5')
for sc in irr_schemes[1:]:
    for C in (0.5, 0.9):
        rr = sel(sc, C)
        a.plot([d['r_rg'] for d in rr], [d['Q_ph'] / d['Q_vis'] for d in rr], color=STYLE[sc][0], ls=LS[C], lw=1.5)
a.set(xscale='log', yscale='log', xlabel='$r / r_g$', ylabel=r'$Q / Q_{\rm vis}$',
      title='incident X-ray flux and flux reaching $\\tau_R=2/3$')
a.legend(loc='lower right', fontsize=8)

a = ax[3]
for sc in irr_schemes[1:]:
    for C in (0.5, 0.9):
        rr = sel(sc, C)
        a.plot([d['r_rg'] for d in rr], [1 - d['Q_top'] / d['Q_inc'] for d in rr], color=STYLE[sc][0],
               ls=LS[C], lw=1.5)
a.set(xscale='log', xlabel='$r / r_g$', ylabel='albedo  $1 - Q_{\\rm abs}/Q_{\\rm inc}$',
      title='X-ray albedo (two-stream)', ylim=(0, None))

a = ax[4]
rr = sel('noirr', 0.0)
a.plot(r0, [d['Teff'] for d in rr], color=STYLE['noirr'][0], ls=':', label=r'$T_{\rm eff}$ (viscous)')
a.plot(r0, [d['T_c'] for d in rr], color=INK2, ls='-.', label=r'$T_c$ (all models within 0.02%)')
for sc in irr_schemes:
    for C in (0.5, 0.9):
        rr = sel(sc, C)
        a.plot([d['r_rg'] for d in rr], [d['T_irr'] for d in rr], color=STYLE[sc][0], ls=LS[C], lw=1.5)
a.set(xscale='log', yscale='log', xlabel='$r / r_g$', ylabel='T  [K]',
      title=r'$T_{\rm irr}$ entering the photospheric b.c.')
a.legend(loc='upper right', fontsize=8)

a = ax[5]
lr, lz = np.log(r0), np.log(z0 * r0)
f = np.gradient(lz, lr) - 1
a.plot(r0, f, color=INK, label=r'$d\ln z_0/d\ln r - 1$ (no irr.)')
a.axhline(1 / 12, color='#f47230', ls='--', lw=1.5, label='adopted $f=1/12$')
a.axhline(0, color=INK2, lw=1)
a.plot(r0, [d['Prad_Pgas_c'] for d in sel('noirr', 0.0)], color='#257de0', lw=1.5, label=r'$P_{\rm rad}/P_{\rm gas}$ at midplane')
a.set(xscale='log', yscale='symlog', xlabel='$r / r_g$', title=r'geometry: $\cos\theta = f\,z_0/r$', ylim=(-1, 100))
a.legend(loc='upper right', fontsize=8)

handles = [plt.Line2D([], [], color=STYLE[k][0], ls=':' if k == 'noirr' else '-', label=STYLE[k][1]) for k in STYLE]
handles += [plt.Line2D([], [], color=INK2, ls='-', label='C = 0.9'), plt.Line2D([], [], color=INK2, ls='--', label='C = 0.5')]
fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=9)
fig.suptitle(r'$M=10\,M_\odot$, $\dot M = 0.1\,\dot M_{\rm Edd}$, $\alpha=0.1$, Bell & Lin (1994) opacities, '
             r'$Q_{\rm irr,inc} = C\,\cos\theta\,\dot M c^2/4\pi r^2$', color=INK)
fig.tight_layout(rect=(0, 0.08, 1, 0.97))
fig.savefig(os.path.join(outdir, 'radial.png'), dpi=130)
fig.savefig(os.path.join(outdir, 'radial.pdf'))
plt.close(fig)

# ------------------------------------------------ vertical profiles ----------------------------------
radii = sorted(prof, key=float)
fig, ax = plt.subplots(3, len(radii), figsize=(5 * len(radii), 11))
for j, rk in enumerate(radii):
    P = prof[rk]
    for k, p in P.items():
        if k == 'noirr':
            sc, C = 'noirr', 0.0
        else:
            sc, C = k.rsplit('_C', 1)
            C = float(C)
        col = STYLE[sc][0]
        Sig = np.array(p['Sigma']) / 2  # column from surface (one side)
        T, rho, Q = np.array(p['T']), np.array(p['rho']), np.array(p['Q'])
        m = Sig > 0
        ax[0, j].plot(Sig[m], T[m], color=col, ls=LS[C], lw=1.5)
        ax[1, j].plot(np.array(p['z'])[m] / p['z'][0], Q[m] / P['noirr']['Q'][0], color=col, ls=LS[C], lw=1.5)
        if 'eps_X' in p:
            ax[2, j].plot(Sig[m], np.array(p['eps_X'])[m] / rho[m], color=col, ls=LS[C], lw=1.5)
    ax[0, j].set(xscale='log', yscale='log', xlabel=r'column from photosphere $\Sigma(z)$  [g cm$^{-2}$]', ylabel='T  [K]',
                 title=f'r = {float(rk):g} $r_g$')
    ax[1, j].set(xlabel='$z / z_0$', ylabel=r'$Q(z) / Q_{\rm vis}$', title='energy flux')
    ax[2, j].set(xscale='log', yscale='log', xlabel=r'$\Sigma(z)$  [g cm$^{-2}$]',
                 ylabel=r'X-ray heating $\varepsilon/\rho$  [erg g$^{-1}$ s$^{-1}$]', title='X-ray heating below photosphere')
    top = max(l.get_ydata().max() for l in ax[2, j].get_lines())
    ax[2, j].set_ylim(top * 1e-8, top * 3)
fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=9)
fig.suptitle('Vertical structure (inside the Rosseland photosphere)', color=INK)
fig.tight_layout(rect=(0, 0.06, 1, 0.97))
fig.savefig(os.path.join(outdir, 'vertical.png'), dpi=120)
fig.savefig(os.path.join(outdir, 'vertical.pdf'))
plt.close(fig)
print('saved radial.png/pdf, vertical.png/pdf in', outdir)
