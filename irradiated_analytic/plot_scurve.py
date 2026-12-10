"""Plots for scurve.py output.  Usage: python3 plot_scurve.py [outdir]"""
import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'output')
rows = [d for d in json.load(open(os.path.join(outdir, 'scurves.json'))) if 'error' not in d]

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'lines.linewidth': 2, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})

MODELS = {  # name -> (color, ls, label)
    'noirr': (INK, '-', 'no irradiation'),
    'zero_C0.5': ('#f47230', '--', 'simple scheme, C=0.5'),
    'zero_C0.9': ('#f47230', '-', 'simple scheme, C=0.9'),
    'bb1keV_C0.9': ('#257de0', '-', 'spectral, blackbody 1 keV, C=0.9'),
    'cpl1.7_100keV_C0.9': ('#00b894', '-', r'spectral, cutoff PL $\Gamma$=1.7, $E_c$=100 keV, C=0.9'),
}
QFIX = {'Qfix_1e+20': '#257de0', 'Qfix_1e+21': '#f47230', 'Qfix_1e+22': '#00b894', 'Qfix_1e+23': '#f2a600'}
QUANT = [('Teff', r'$T_{\rm eff}$,  $\sigma T_{\rm eff}^4 = Q_{\rm vis} + Q_{\rm irr,abs}$  [K]'), ('mdot', r'$\dot M / \dot M_{\rm Edd}$'), ('T_c', r'$T_c$  [K]')]


def get(model, x):
    rr = sorted([d for d in rows if d['model'] == model and d['r_rg'] == x], key=lambda d: d['mdot'])
    out = {k: np.array([d.get(k, np.nan) for d in rr]) for k in
           ['mdot', 'Sigma0', 'Teff', 'T_c', 'rho_c', 'z0r', 'Prad_Pgas_c', 'Q_irr', 'Q_vis', 'Q_top']}
    # Dubus et al. (1999): sigma Teff^4 = Q_vis + absorbed (thermalised) irradiation flux.
    # simple scheme: Q_irr; spectral scheme: Q_top = (1 - albedo) Q_inc (incl. energy deposited above tau_R=2/3)
    Q_abs = np.where(np.isfinite(out['Q_top']), out['Q_top'], np.nan_to_num(out['Q_irr']))
    out['Teff_vis'] = out['Teff']
    out['Teff'] = ((out['Q_vis'] + Q_abs) / 5.670374e-5) ** 0.25
    # midplane-opacity optical depth (Bell & Lin 1994 ff + Thomson; H- branch irrelevant at these T)
    out['tau0'] = (1.5e20 * out['rho_c'] * out['T_c'] ** -2.5 + 0.34) * out['Sigma0'] / 2
    return out


def unstable_mask(d):
    """dlnMdot/dlnSigma < 0 (thermally & viscously unstable radiation-pressure branch)."""
    s = np.gradient(np.log(d['mdot']), np.log(d['Sigma0']))
    return s < 0


radii = sorted({d['r_rg'] for d in rows})

# ------------------------------- figure 1: all radii, our irradiation prescription ------------------
fig, ax = plt.subplots(3, len(radii), figsize=(4.6 * len(radii), 11), squeeze=False)
for j, x in enumerate(radii):
    for name, (col, ls, lab) in MODELS.items():
        d = get(name, x)
        if len(d['mdot']) == 0:
            continue
        for i, (q, _) in enumerate(QUANT):
            ax[i, j].plot(d['Sigma0'], d[q], color=col, ls=ls, lw=2 if name == 'noirr' else 1.5,
                          zorder=3 if name == 'noirr' else 2)
    d = get('noirr', x)
    um = unstable_mask(d)
    k01 = np.argmin(abs(np.log(d['mdot'] / 0.1)))
    thick = d['z0r'] > 0.15
    for i, (q, ylab) in enumerate(QUANT):
        a = ax[i, j]
        a.plot(np.where(um, d['Sigma0'], np.nan), np.where(um, d[q], np.nan), color='#ec4647', lw=6, alpha=0.25,
               zorder=1, solid_capstyle='round')
        a.plot(np.where(thick, d['Sigma0'], np.nan), np.where(thick, d[q], np.nan), color=INK2, lw=8, alpha=0.15,
               zorder=0)
        a.plot(d['Sigma0'][k01], d[q][k01], 'o', ms=8, mfc='white', mec=INK, mew=2, zorder=4)
        a.set(xscale='log', yscale='log', ylabel=ylab)
        if i == 2:
            a.set_xlabel(r'$\Sigma_0$  [g cm$^{-2}$]')
    ax[0, j].set_title(f'r = {x:g} $r_g$')

handles = [plt.Line2D([], [], color=c_, ls=l_, label=lab) for c_, l_, lab in MODELS.values()]
handles += [plt.Line2D([], [], color='#ec4647', lw=6, alpha=0.25, label=r'$d\ln\dot M/d\ln\Sigma<0$ (unstable)'),
            plt.Line2D([], [], color=INK2, lw=8, alpha=0.15, label=r'$z_0/r>0.15$ (thin disc doubtful)'),
            plt.Line2D([], [], ls='', marker='o', ms=8, mfc='white', mec=INK, mew=2,
                       label=r'$\dot M = 0.1\,\dot M_{\rm Edd}$')]
fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=9)
fig.suptitle(r'S-curves, $M=10\,M_\odot$, $\alpha=0.1$, Bell & Lin (1994) opacities, no advection; '
             r'$Q_{\rm irr} = C\,(z_0/12r)\,\dot M c^2/4\pi r^2$ with the local $\dot M$', color=INK)
fig.tight_layout(rect=(0, 0.07, 1, 0.97))
fig.savefig(os.path.join(outdir, 'scurves.png'), dpi=120)
fig.savefig(os.path.join(outdir, 'scurves.pdf'))
plt.close(fig)

# ------------------------------- figure 2: fixed Q_irr at r = 20 rg ----------------------------------
xq = sorted({d['r_rg'] for d in rows if d['model'].startswith('Qfix')})
for x in xq:
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    curves = [('noirr', INK, r'$Q_{\rm irr}=0$')] + [(k, v, rf'$Q_{{\rm irr}}=10^{{{int(k[-2:])}}}$ erg s$^{{-1}}$cm$^{{-2}}$')
                                                       for k, v in QFIX.items()]
    curves += [('zero_C0.9', '#6a4ce2', r'$Q_{\rm irr}=0.9\,(z_0/12r)\,\dot M c^2/4\pi r^2$')]
    for name, col, lab in curves:
        d = get(name, x)
        for i, (q, ylab) in enumerate(QUANT):
            ax[i].plot(d['Sigma0'], d[q], color=col, ls='--' if name == 'zero_C0.9' else '-', label=lab,
                       lw=2 if name == 'noirr' else 1.5)
    for name, col, lab in curves:  # optically thin part: diffusion approximation invalid
        d = get(name, x)
        thin = d['tau0'] < 1
        if thin.any():
            for i, (q, _) in enumerate(QUANT):
                ax[i].plot(np.where(thin, d['Sigma0'], np.nan), np.where(thin, d[q], np.nan), color=INK2, lw=8,
                           alpha=0.2, zorder=0)
    ax[1].plot([], [], color=INK2, lw=8, alpha=0.2, label=r'$\tau_0<1$ (optically thin: invalid)')
    ax[1].legend(fontsize=8, loc='upper left')
    d = get('noirr', x)
    k01 = np.argmin(abs(np.log(d['mdot'] / 0.1)))
    for i, (q, ylab) in enumerate(QUANT):
        ax[i].plot(d['Sigma0'][k01], d[q][k01], 'o', ms=8, mfc='white', mec=INK, mew=2)
        ax[i].set(xscale='log', yscale='log', xlabel=r'$\Sigma_0$  [g cm$^{-2}$]', ylabel=ylab)
    ax[2].axhline((1e23 / 5.670374e-5) ** 0.25, color='#f2a600', lw=1, ls=':')
    ax[2].annotate(r'$T_{\rm irr}(Q_{\rm irr}=10^{23})$', ((1e23 / 5.670374e-5) ** 0.25 and 1.0,
                   (1e23 / 5.670374e-5) ** 0.25), xytext=(0, 4), textcoords='offset points', fontsize=8, color=INK2)
    fig.suptitle(rf'r = {x:g} $r_g$: simple scheme with fixed irradiation flux (open circle: '
                 r'$\dot M=0.1\,\dot M_{\rm Edd}$, no irr.)', color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(outdir, f'scurves_Qfix_r{x:g}.png'), dpi=120)
    fig.savefig(os.path.join(outdir, f'scurves_Qfix_r{x:g}.pdf'))
    plt.close(fig)
print('saved scurves*.png/pdf in', outdir)
