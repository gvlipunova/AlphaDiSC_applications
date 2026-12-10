"""Figures for xray_budget.py output (output/xray/)."""
import os
import json
import glob

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'output', 'xray')
sig = 5.670374e-5
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'lines.linewidth': 2, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
SPN = {'bb1keV': 'blackbody kT = 1 keV', 'cpl1.4_8keV': r'cutoff PL $\Gamma$=1.4, $E_c$=8 keV',
       'cpl1.7_100keV': r'cutoff PL $\Gamma$=1.7, $E_c$=100 keV (+Compton heating)'}
SPC = {'bb1keV': '#257de0', 'cpl1.4_8keV': '#f47230', 'cpl1.7_100keV': '#00b894'}

rows = [d for d in json.load(open(os.path.join(D, 'radial_budget.json'))) if 'error' not in d]


def sel(model):
    rr = sorted([d for d in rows if d['model'] == model], key=lambda d: d['r_rg'])
    return {k: np.array([d.get(k, np.nan) for d in rr]) for k in rr[0]} if rr else None


# ---------------------------------------- Fig 1: energy budget -------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
for a, sn in zip(ax, SPN):
    d = sel(f'{sn}_code')
    g = sel(f'{sn}_grey')
    r = d['r_rg']
    refl = 1 - d['Q_top'] / d['Q_inc']
    above = (d['Q_top'] - d['Q_ph']) / d['Q_inc']
    below = d['Q_ph'] / d['Q_inc']
    a.stackplot(r, below, above, refl, colors=['#257de0', '#f2a600', '#cfcfcf'], edgecolor='white', lw=1.5,
                labels=[r'absorbed below $\tau_R=2/3$', r'absorbed above $\tau_R=2/3$', 'reflected (albedo)'])
    a.plot(r, d['Q_couple'] / d['Q_inc'], color=INK, ls=':', label=r'heats photosphere: code ($=F_X(\tau_R{=}2/3)$)')
    a.plot(g['r_rg'], g['Q_couple'] / g['Q_inc'], color=INK, ls='-',
           label=r'heats photosphere: grey Eddington ($Q_{\rm abs}/2+\frac{3}{4}\int_0^{2/3}F_X d\tau$)')
    a.set(xscale='log', xlabel='$r/r_g$', title=SPN[sn], ylim=(0, 1), xlim=(r[0], r[-1]))
ax[0].set_ylabel(r'fraction of incident flux $Q_{\rm inc}=C\cos\theta\,\dot Mc^2/4\pi r^2$')
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, fontsize=9)
fig.suptitle(r'Fate of the incident X-rays in the two-stream scheme ($\dot M=0.1\dot M_{\rm Edd}$, C=0.9, '
             r'$\cos\theta=z_0/12r\approx0.004$–$0.006$)', color=INK)
fig.tight_layout(rect=(0, 0.1, 1, 0.95))
fig.savefig(os.path.join(D, 'xray_budget.png'), dpi=130)
fig.savefig(os.path.join(D, 'xray_budget.pdf'))
plt.close(fig)

# ---------------------------------------- Fig 2: depth & energy dependence -------------------------------------
prof = json.load(open(os.path.join(D, 'profiles.json')))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
for rk, ls in [('100', '-'), ('1000', '--')]:
    for sn in SPN:
        p = prof[rk][sn]
        S = np.array(p['Sigma'])
        Hn = np.array(p['Hnu_over_Finc'])  # H_nu / (F_nu cos theta)
        nu = np.array(p['nu'])
        Fn = np.array(p['Fnu'])
        ct = p['cos_theta']
        Ftot = np.trapz(Hn * Fn * ct, nu, axis=1) / np.trapz(Fn * ct, nu)
        ax[0].plot(S[1:], Ftot[1:], color=SPC[sn], ls=ls)
        Sph = p['Sigma_ph']
        iph = np.searchsorted(S, Sph)
        E = np.array(p['E'])
        if rk == '100':
            frac = Hn[iph] / Hn[0]
            ax[1].plot(E, frac, color=SPC[sn], ls='-')
            Hn5 = np.array(p['Hnu05_over_Finc'])
            ax[1].plot(E, Hn5[iph] / Hn5[0], color=SPC[sn], ls=(0, (1, 1.5)), lw=2)
            # column where the net flux at E has dropped to half of its surface value
            for H_, lsx in [(Hn, '-'), (Hn5, (0, (1, 1.5)))]:
                Sh = np.array([np.interp(0.5, (H_[:, j] / H_[0, j])[::-1], S[::-1]) for j in range(len(E))])
                ax[2].plot(E, Sh, color=SPC[sn], ls=lsx)
    ax[0].axvline(prof[rk]['bb1keV']['Sigma_ph'], color=INK2, lw=1, ls=ls)
ax[2].axhline(prof['100']['bb1keV']['Sigma_ph'], color=INK2, lw=1)
ax[2].text(0.12, prof['100']['bb1keV']['Sigma_ph'] * 1.3, r'$\Sigma_{\rm ph}$ ($\tau_R=2/3$), 100 $r_g$', color=INK2, fontsize=8)
ax[0].set(xscale='log', xlim=(1e-6, 1e3), xlabel=r'column from the surface $\Sigma$  [g cm$^{-2}$]',
          ylabel=r'net inward X-ray flux $F_X(\Sigma)/Q_{\rm inc}$', title='depth profile (grey lines: $\\Sigma_{\\rm ph}$)')
ax[1].set(xscale='log', xlabel='E  [keV]', ylabel=r'$F_{X,E}(\Sigma_{\rm ph}) / F_{X,E}(0)$', ylim=(0, 1.02),
          title='fraction of absorbed energy deposited below $\\tau_R=2/3$ (100 $r_g$)')
ax[2].set(xscale='log', yscale='log', xlabel='E  [keV]', ylabel=r'$\Sigma_{1/2}(E)$  [g cm$^{-2}$]',
          title='column where $F_{X,E}$ falls to 1/2 (100 $r_g$)')
hh = [plt.Line2D([], [], color=SPC[s], label=SPN[s]) for s in SPN]
hh += [plt.Line2D([], [], color=INK2, ls='-', label=r'r = 100 $r_g$, actual $\cos\theta\approx0.0045$'),
       plt.Line2D([], [], color=INK2, ls='--', label=r'r = 1000 $r_g$, actual $\cos\theta\approx0.004$'),
       plt.Line2D([], [], color=INK2, ls=(0, (1, 1.5)), label=r'r = 100 $r_g$, $\cos\theta=0.5$ (steep, reference)')]
fig.legend(handles=hh, loc='lower center', ncol=3, fontsize=9)
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(os.path.join(D, 'xray_depth.png'), dpi=130)
fig.savefig(os.path.join(D, 'xray_depth.pdf'))
plt.close(fig)

# ---------------------------------------- Fig 3: effect at Mdot = 0.1 ------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
n = sel('noirr')
smp = sel('simple')
ax[0].plot(n['r_rg'], np.ones_like(n['r_rg']), color=INK2, ls=':', label='no irradiation')
ax[0].plot(smp['r_rg'], smp['T_ph'] / n['T_ph'], color=INK, label=r'simple: $Q_{\rm inc}$ thermalised')
ax[1].plot(smp['r_rg'], 100 * (smp['z0r'] / n['z0r'] - 1), color=INK)
ax[2].plot(smp['r_rg'], smp['Q_couple'] / smp['Q_vis'], color=INK)
for sn in SPN:
    for cpl, ls in [('code', ':'), ('grey', '-')]:
        d = sel(f'{sn}_{cpl}')
        ax[0].plot(d['r_rg'], d['T_ph'] / n['T_ph'], color=SPC[sn], ls=ls, lw=1.6)
        ax[1].plot(d['r_rg'], 100 * (d['z0r'] / n['z0r'] - 1), color=SPC[sn], ls=ls, lw=1.6)
        ax[2].plot(d['r_rg'], d['Q_couple'] / d['Q_vis'], color=SPC[sn], ls=ls, lw=1.6)
ax[0].set(xscale='log', xlabel='$r/r_g$', ylabel=r'$T_{\rm ph}/T_{\rm eff,vis}$', title='photospheric temperature')
ax[1].set(xscale='log', xlabel='$r/r_g$', ylabel=r'$\Delta z_0/z_0$  [%]', title='half-thickness (T$_c$, $\\Sigma_0$ change < 0.05%)')
ax[1].axhline(0, color=INK2, lw=1)
ax[2].set(xscale='log', yscale='log', xlabel='$r/r_g$', ylabel=r'$Q_{\rm couple}/Q_{\rm vis}$',
          title='irradiation flux entering $T_{\\rm ph}$')
hh = [plt.Line2D([], [], color=INK2, ls=':', label='no irradiation'),
      plt.Line2D([], [], color=INK, label=r'simple scheme ($Q_{\rm inc}$ fully thermalised)')]
hh += [plt.Line2D([], [], color=SPC[s], label=SPN[s]) for s in SPN]
hh += [plt.Line2D([], [], color=INK2, ls=':', label='spectral, code coupling'),
       plt.Line2D([], [], color=INK2, ls='-', label='spectral, grey Eddington coupling')]
fig.legend(handles=hh, loc='lower center', ncol=4, fontsize=9)
fig.suptitle(r'Effect at $\dot M = 0.1\,\dot M_{\rm Edd}$, C = 0.9', color=INK)
fig.tight_layout(rect=(0, 0.11, 1, 0.95))
fig.savefig(os.path.join(D, 'xray_effect.png'), dpi=130)
fig.savefig(os.path.join(D, 'xray_effect.pdf'))
plt.close(fig)

# ---------------------------------------- Fig 4: S-curves with fixed Q_inc -------------------------------------
parts = glob.glob(os.path.join(D, 'scurve_parts', '*.json'))
if parts:
    srows = [d for fn in parts for d in json.load(open(fn)) if 'error' not in d]
    qrows = [d for d in json.load(open(os.path.join(HERE, 'output', 'scurves.json')))
             if 'error' not in d and d['r_rg'] == 20 and (d['model'].startswith('Qfix') or d['model'] == 'noirr')]
    QC = {'1e+20': '#257de0', '1e+21': '#f47230', '1e+22': '#00b894', '1e+23': '#f2a600'}

    def curve(rr):
        rr = sorted(rr, key=lambda d: d['mdot'])
        g = {k: np.array([d.get(k, np.nan) for d in rr]) for k in ['mdot', 'Sigma0', 'T_c', 'Q_vis', 'Q_top', 'Q_irr']}
        qa = np.where(np.isfinite(g['Q_top']), g['Q_top'], np.nan_to_num(g['Q_irr']))
        g['Teff'] = ((g['Q_vis'] + qa) / sig) ** 0.25
        return g

    cols = [('simple', 'simple scheme\n($Q_{\\rm inc}$ thermalised at photosphere)'),
            ('code', 'spectral, code coupling\n(only $F_X(\\tau_R{=}2/3)$ heats)'),
            ('grey', 'spectral, grey Eddington coupling\n(with radiation force of reprocessed flux)'),
            ('greyNF', 'spectral, grey Eddington $T(\\tau)$\n(reprocessed-flux force neglected)')]
    QU = [('Teff', r'$T_{\rm eff}$, $\sigma T_{\rm eff}^4=Q_{\rm vis}+Q_{\rm abs}$  [K]'),
          ('mdot', r'$\dot M/\dot M_{\rm Edd}$'), ('T_c', r'$T_c$  [K]')]
    fig, ax = plt.subplots(3, 4, figsize=(19, 12), sharex=True, sharey='row')
    n0 = curve([d for d in qrows if d['model'] == 'noirr'])
    # local Eddington temperature at the photosphere along the non-irradiated curve: sigma T^4 = c g / kappa_T
    Gc, cc, Mbh = 6.674e-8, 2.998e10, 10 * 1.989e33
    rr20 = 20 * 2 * Gc * Mbh / cc ** 2
    nz = np.array([d['z0r'] for d in sorted([d for d in qrows if d['model'] == 'noirr'], key=lambda d: d['mdot'])])
    T_Edd = (cc * (Gc * Mbh / rr20 ** 3) * nz * rr20 / 0.34 / sig) ** 0.25
    for j, (cm, title) in enumerate(cols):
        for i, (q, yl) in enumerate(QU):
            ax[i, j].plot(n0['Sigma0'], n0[q], color=INK, lw=2.2, zorder=3)
        ax[0, j].plot(n0['Sigma0'], T_Edd, color=INK2, ls='-.', lw=1.2)
        missing = []
        for qk, col in QC.items():
            if cm == 'simple':
                cvs = [(curve([d for d in qrows if d['model'] == f'Qfix_{qk}']), '-')]
            else:
                cvs = [(curve([d for d in srows if d['model'] == f'cpl1.7_100keV_{cm}_Q{qk}']), '-'),
                       (curve([d for d in srows if d['model'] == f'bb1keV_{cm}_Q{qk}']), '--')]
            for (g, ls), sn in zip(cvs, ['cpl', 'bb']):
                if len(g['mdot']) == 0:
                    missing.append(f"$10^{{{int(qk[-2:])}}}$" + ('' if cm == 'simple' else f' ({sn})'))
                    continue
                for i, (q, yl) in enumerate(QU):
                    ax[i, j].plot(g['Sigma0'], g[q], color=col, ls=ls, lw=1.6)
        ax[0, j].set_title(title, fontsize=10)
        if missing:
            why = {'simple': '', 'code': '\n(P$_{\\rm gas}<0$ inside: flux deposited below $\\tau_R{=}2/3$ is super-Eddington)',
                   'grey': '\n(no hydrostatic atmosphere: reprocessed flux > $c\\,g/\\kappa$)',
                   'greyNF': '\n(cpl $10^{23}$: as code; others: 2D solver did not converge,\n'
                             ' expect simple scheme at $\\approx0.45\\,Q_{\\rm inc}$)'}[cm]
            note = 'no converged solution at any $\\dot M$:\n' + ', '.join(missing) + why
            ax[1, j].text(0.03, 0.97, note,
                          transform=ax[1, j].transAxes, va='top', fontsize=8, color=INK2)
        for i, (q, yl) in enumerate(QU):
            ax[i, j].set(xscale='log', yscale='log')
            if j == 0:
                ax[i, j].set_ylabel(yl)
        ax[2, j].set_xlabel(r'$\Sigma_0$  [g cm$^{-2}$]')
    hh = [plt.Line2D([], [], color=INK, lw=2.2, label='no irradiation'),
          plt.Line2D([], [], color=INK2, ls='-.', lw=1.2, label=r'local Eddington: $\sigma T^4 = c\,g/\kappa_T$ at $z_0$')]
    hh += [plt.Line2D([], [], color=c_, label=rf'$Q_{{\rm inc}}=10^{{{int(k[-2:])}}}$ erg s$^{{-1}}$cm$^{{-2}}$')
           for k, c_ in QC.items()]
    hh += [plt.Line2D([], [], color=INK2, ls='-', label=r'cutoff PL $\Gamma$=1.7, $E_c$=100 keV (spectral columns)'),
           plt.Line2D([], [], color=INK2, ls='--', label='blackbody 1 keV (spectral columns)')]
    fig.legend(handles=hh, loc='lower center', ncol=4, fontsize=9)
    fig.suptitle(r'S-curves at r = 20 $r_g$ with fixed incident X-ray flux, $\cos\theta=0.005$', color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(os.path.join(D, 'xray_scurves_r20.png'), dpi=120)
    fig.savefig(os.path.join(D, 'xray_scurves_r20.pdf'))
    plt.close(fig)
print('figures in', D)
