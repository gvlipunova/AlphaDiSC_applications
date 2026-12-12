"""Illustration of the X-ray-heated top layers of the disc (Compton skin, warm layer, photosphere).

(a) schematic, not to scale; (b), (c) pressure ionisation parameter Xi(Sigma) at 10 r_g and 1e5 r_g
(r_g = 2GM/c^2 as in scurve.py), C = 0.9, Mdot = 0.1 Mdot_Edd; (d) Monte Carlo albedo of the skin for the grazing
beam, on a base of diffuse albedo A_b.  Model numbers (z0/r, Sigma_ph, Gamma) come from the simple-scheme models.

Xi_beam = (Q_inc/cos) exp(-tau/cos) / (c P),   Xi_diff = 2 Q_inc (1 - exp(-tau/cos)) / (c P),
P = g (1 - Gamma) Sigma,  g = Omega^2 z0,  tau = kappa_T Sigma (vertical).
Output: output/xray/skin_illustration.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from skin_mc import albedo

BLUE, ORANGE, AQUA, YELLOW, VIOLET, GREEN = '#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2', '#008a17'
INK, INK2, GRID = '#191919', '#666666', '#d9d9d9'
KT = 0.34
QX = 0.9 / 12 * 0.8496  # Q_inc / F_Edd,loc = C (r cos/z0) (Mdot c^2/L_Edd), cos = z0/(12 r)
XI_CRIT = 10.0
MODELS = [  # radius label, cos(theta), Gamma = kappa_T Q_vis/(c g), Sigma_ph [g/cm^2]
    dict(name=r'$r = 10\,r_g$', cos=0.0065, Gam=0.37, Sph=0.88),
    dict(name=r'$r = 10^5\,r_g$ (irradiated $z_0/r = 0.064$)', cos=0.0053, Gam=1e-5, Sph=0.75),
]
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})


def xi(S, m, q=QX):
    tau = KT * S; s = tau / m['cos']
    Xb = q / m['cos'] * np.exp(-s) / ((1 - m['Gam']) * tau)
    Xd = 2 * q * -np.expm1(-s) / ((1 - m['Gam']) * tau)
    return Xb, Xd


def skin_base(m, xc=XI_CRIT):
    S = np.geomspace(1e-7, 10, 20000); Xb, Xd = xi(S, m)
    return S[np.argmax(Xb + Xd < xc)]


def arrow(ax, p, q, color, lw=1.8, style='-|>', ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=14, color=color, lw=lw, linestyle=ls))


def schematic(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    layers = [(0.70, 0.90, ORANGE, 0.16), (0.38, 0.70, YELLOW, 0.16), (0.0, 0.38, BLUE, 0.10)]
    for y0, y1, col, a in layers:
        ax.add_patch(Rectangle((0, y0), 1, y1 - y0, color=col, alpha=a, lw=0))
    ax.add_patch(Rectangle((0, 0.855), 1, 0.045, facecolor='none', edgecolor=ORANGE, hatch='////', lw=0, alpha=0.5))
    ax.plot([0, 1], [0.90, 0.90], color=INK2, lw=0.8)
    ax.plot([0, 1], [0.38, 0.38], color=INK, lw=1.2, ls='--')
    tx = 0.565
    ax.text(tx, 0.877, r'beam layer: slant $\tau_T<1$, i.e. vertical $\tau_T<\cos\theta\approx0.005$', fontsize=8.5, va='center', color=INK2)
    ax.text(tx, 0.80, 'Compton skin: $\\Xi>\\Xi_{\\rm crit}$, fully ionised, $T\\lesssim T_{\\rm IC}$ ($\\approx10^7$ K soft spectra, $9\\times10^7$ K for $\\Gamma=1.7$),\n'
            'opacity = electron scattering; vertical $\\tau_T\\approx0.02$–$0.07$ ($\\Sigma\\approx0.05$–$0.2$ g cm$^{-2}$): thin for diffuse light;\n'
            'along the beam $\\tau_T/\\cos\\theta\\approx3$–$10$: thick for the beam',
            fontsize=8.5, va='center', linespacing=1.35)
    ax.text(tx, 0.555, 'warm photoionised layer: diffuse X-rays photoabsorbed\n(1 keV within $\\Sigma\\sim0.01$ g cm$^{-2}$); '
            'cools in UV/EUV lines,\nrecombination continua, optical (at 10 $r_g$ this gas is at $\\approx3\\times10^6$ K,\n'
            'highly ionised by the disc\'s own radiation)', fontsize=8.5, va='center', linespacing=1.35)
    ax.text(tx, 0.405, r'photosphere $\tau_R = 2/3$  ($\Sigma_{\rm ph}\approx0.25$–$0.9$ g cm$^{-2}$)', fontsize=8.5, va='bottom')
    ax.text(tx, 0.27, 'disc interior: energy deposited below $\\tau_R=2/3$\ncounts fully (weight 1)', fontsize=8.5,
            va='center', linespacing=1.35)
    ax.text(0.995, 0.985, 'vacuum', fontsize=8, color=INK2, va='top', ha='right')
    ax.text(0.005, 0.02, 'vertical scale schematic (≈ log Σ); beam drawn far steeper than the real θ ≈ 89.7°',
            fontsize=7.5, color=INK2)
    # beam and its fate
    P = (0.27, 0.865)
    arrow(ax, (0.02, 0.975), P, VIOLET, lw=2.4)
    ax.text(0.03, 0.935, 'X-ray beam\n$\\cos\\theta\\approx0.005$', color=VIOLET, fontsize=9, va='top', rotation=0)
    ax.plot(*P, marker='o', ms=6, color=VIOLET)
    arrow(ax, P, (0.36, 0.985), VIOLET, lw=1.6)
    ax.text(0.365, 0.975, '≈ ½ scattered back out\n$A_X \\geq A_{\\rm skin}\\approx0.5$', color=VIOLET, fontsize=8.5, va='top')
    W = (0.36, 0.60)
    arrow(ax, P, W, VIOLET, lw=1.6)
    ax.text(0.155, 0.70, '≈ ½ goes down as\ndiffuse X-rays, $\\langle\\mu\\rangle\\approx\\frac{1}{2}$\n(no longer grazing)',
            color=VIOLET, fontsize=8.5, va='center', ha='left')
    arrow(ax, P, (0.215, 0.20), VIOLET, lw=1.3, ls='--')
    ax.text(0.03, 0.31, 'E ≳ 5 keV reach\n$\\tau_R>2/3$: weight 1', color=VIOLET, fontsize=8.5, va='center')
    ax.plot(*W, marker='*', ms=13, color=YELLOW, mec=INK, mew=0.6)
    ax.text(W[0] + 0.012, W[1] + 0.015, 'absorbed', fontsize=8.5)
    arrow(ax, W, (0.47, 0.985), GREEN, lw=1.6)
    ax.text(0.475, 0.985, 're-emission:\n½ up, escapes', color=GREEN, fontsize=8.5, va='top', ha='left')
    arrow(ax, W, (0.47, 0.30), GREEN, lw=1.6)
    ax.text(0.425, 0.49, '½ down ($d$), absorbed at $\\langle\\tau_d\\rangle$:\n'
            '$g_d=\\frac{1}{2}+\\frac{3}{4}\\langle\\tau_d\\rangle$', color=GREEN, fontsize=8.5, va='center')
    ax.text(0.565, 0.125, '$\\sigma\\Delta T_{\\rm ph}^4=(1-A_X)\\,Q_{\\rm inc}\\,[\\,f_{\\rm below}+w\\,f_{\\rm above}\\,]$,'
            '   $w=d\\,(1-A_d)\\,g_d$\n'
            '$A_X$: albedo for the incident X-rays (violet);  $A_d$: albedo for the re-emitted light (green)\n'
            '$f_{\\rm above}, f_{\\rm below}$: shares of the absorbed X-ray energy deposited above / below $\\tau_R=2/3$',
            fontsize=8.5, va='center', linespacing=1.5,
            bbox=dict(boxstyle='round,pad=0.5', fc='white', ec=GRID))
    ax.set_title('(a) X-ray-heated top of the disc (schematic)', loc='left', fontsize=11)


def profile(ax, m, label):
    S = np.geomspace(1e-6, 3, 600); Xb, Xd = xi(S, m)
    Sb = m['cos'] / KT; Ss = skin_base(m); Sph = m['Sph']
    Slo, Shi = skin_base(m, 30), skin_base(m, 3)
    ax.axvspan(S[0], Ss, color=ORANGE, alpha=0.14, lw=0)
    ax.axvspan(S[0], Sb, facecolor='none', edgecolor=ORANGE, hatch='//', alpha=0.25, lw=0)
    ax.text(np.sqrt(S[0] * Sb), 3e-1, 'beam layer', fontsize=8, color=ORANGE, ha='center')
    ax.axvspan(Ss, Sph, color=YELLOW, alpha=0.14, lw=0)
    ax.axvspan(Sph, S[-1], color=BLUE, alpha=0.08, lw=0)
    ax.axvspan(Slo, Shi, ymin=0.96, ymax=1, color=ORANGE, alpha=0.7, lw=0)
    ax.text(Shi * 1.1, 4e6, '', fontsize=7)
    ax.axhspan(3, 30, color=GRID, alpha=0.5, lw=0)
    ax.axhline(XI_CRIT, color=INK2, lw=0.8)
    ax.axvline(Sph, color=INK, ls='--', lw=1.1)
    ax.loglog(S, Xb, color=VIOLET, lw=2, label='direct beam')
    ax.loglog(S, Xd, color=ORANGE, lw=2, label='diffuse (scattered) X-rays')
    ax.loglog(S, Xb + Xd, color=INK2, lw=0.9, ls=':', label='sum')
    ax.set_ylim(1e-1, 1e7); ax.set_xlim(S[0], S[-1])
    ax.set_xlabel(r'column from the surface $\Sigma$ [g cm$^{-2}$]')
    ax.set_ylabel(r'$\Xi = 4\pi J_X/(c\,P_{\rm gas})$')
    ts, x = KT * Ss, KT * Ss / m['cos']
    ax.text(0.03, 0.97, f"skin base ($\\Xi_{{\\rm crit}}$=10): $\\Sigma$ = {Ss:.3f} g cm$^{{-2}}$,\n$\\tau_T$ = {ts:.3f} vertical, {x:.1f} along the beam\n(bar at top: base for $\\Xi_{{\\rm crit}}$ = 30…3)", transform=ax.transAxes,
            va='top', fontsize=8.5)
    ax.text(1.15e-6, 13, r'$\Xi_{\rm crit}=10$ (band 3–30)', fontsize=8, color=INK2, va='bottom')
    ax.text(Sph * 1.1, 2e6, 'photo-\nsphere', fontsize=8, va='top')
    ax.text(np.sqrt(Ss * Sph), 2e6, 'warm', fontsize=8, va='top', ha='center')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 0.07), fontsize=8, frameon=False)
    sec = ax.secondary_xaxis('top', functions=(lambda s: KT * s, lambda t: t / KT))
    sec.set_xlabel(r'vertical $\tau_T$', fontsize=9); sec.tick_params(labelsize=8)
    ax.set_title(label, loc='left', fontsize=11, pad=24)
    ax.grid(color=GRID, lw=0.4, which='major')
    return dict(Ss=Ss, ts=ts, x=x, xlo=KT * Slo / m['cos'], xhi=KT * Shi / m['cos'])


def albedo_panel(ax, marks):
    xs = np.geomspace(0.05, 30, 22); mu0 = 0.0055
    for Ab, col in [(0.0, VIOLET), (0.1, ORANGE), (0.3, AQUA)]:
        A = [albedo(x * mu0, mu0, Ab, n=100000)[0] for x in xs]
        ax.semilogx(xs, A, color=col, lw=2, label=f'base albedo $A_b$ = {Ab:g}')
    ax.semilogx(xs, 0.5 * -np.expm1(-xs), color=INK2, ls='--', lw=1, label=r'$\frac{1}{2}(1-e^{-\tau_s/\cos\theta})$')
    for (lab, mk), dy in zip(marks, (0.03, -0.06)):
        a = albedo(mk['x'] * mu0, mu0, 0.0)[0]
        ax.errorbar(mk['x'], a, xerr=[[mk['x'] - mk['xlo']], [mk['xhi'] - mk['x']]], fmt='o', color=INK, ms=6,
                    capsize=3, lw=1)
        ax.text(mk['x'] * 1.08, a + dy, lab + f' ({a:.2f})', fontsize=8.5)
    for A0, lab in [(0.04, 'code, cold gas: 1 keV bb'), (0.29, 'code, cold gas: Γ=1.7 PL, 0.1–300 keV')]:
        ax.axhline(A0, color=INK2, lw=0.8, ls=':')
        ax.text(0.055, A0 + 0.01, lab, fontsize=8, color=INK2)
    ax.set_ylim(0, 0.8); ax.set_xlim(xs[0], xs[-1])
    ax.set_xlabel(r'skin optical depth along the beam $\tau_s/\cos\theta$')
    ax.set_ylabel('X-ray albedo for the grazing beam')
    ax.legend(loc='upper left', fontsize=8, frameon=False)
    ax.grid(color=GRID, lw=0.4)
    ax.set_title('(d) albedo of a Thomson skin on an absorbing base\n(Monte Carlo, $\\cos\\theta$ = 0.0055)',
                 loc='left', fontsize=11)


if __name__ == '__main__':
    fig = plt.figure(figsize=(16, 11.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], hspace=0.30, wspace=0.28, left=0.05, right=0.985, top=0.96, bottom=0.06)
    schematic(fig.add_subplot(gs[0, :]))
    marks = []
    for i, (m, lab) in enumerate(zip(MODELS, ['(b) ', '(c) '])):
        res = profile(fig.add_subplot(gs[1, i]), m, lab + m['name'])
        marks.append(('10 $r_g$' if i == 0 else '$10^5\\,r_g$', res))
        print(m['name'], {k: round(v, 4) for k, v in res.items()})
    albedo_panel(fig.add_subplot(gs[1, 2]), marks)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', 'xray', 'skin_illustration.png')
    fig.savefig(out, dpi=130); fig.savefig(out.replace('.png', '.pdf'))
    print(out)
