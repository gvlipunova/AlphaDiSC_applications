"""Schematic of the X-ray-heated top of the disc, marking which processes the AlphaDiSC spectral scheme
(alpha_disc.mesa_vs.ExternalIrradiation, Mescheryakov et al. 2011 two-stream) includes, which it leaves out,
and what irr_analytic.py adds.  Output: output/xray/skin_alphadisc.png"""
import os
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from skin_illustration import arrow, BLUE, ORANGE, AQUA, YELLOW, VIOLET, GREEN, INK, INK2, GRID

DONE, MISS, ADD = 'done', 'miss', 'add'
STYLE = {DONE: dict(marker='o', color=BLUE, label='in AlphaDiSC'),
         MISS: dict(marker='s', color=ORANGE, label='not in AlphaDiSC'),
         ADD: dict(marker='D', color=AQUA, label='added in irr_analytic.py (this branch)')}
ITEMS = [  # number, status, (x, y) of badge on the schematic, text (explicit line breaks)
    (1, DONE, (0.13, 0.955), 'Incident spectrum $F_\\nu$, $Q_{\\rm inc}=C\\cos\\theta\\,\\dot M c^2/4\\pi r^2$; direct beam attenuated\n'
     'as $e^{-\\tau/\\cos\\theta}$ (grazing angle kept, $\\cos\\theta=z_0/12r$).'),
    (2, DONE, (0.33, 0.905), 'Coherent Thomson scattering ($\\kappa_T$ = 0.34) in a two-stream (Eddington) diffuse\n'
     'field: reflection and penetration of the scattered X-rays.'),
    (4, DONE, (0.40, 0.555), 'Photoabsorption, cold Morrison & McCammon (1983) cross-section, 0.03–10 keV\n'
     '(irr_analytic extrapolates above 10 keV).'),
    (8, DONE, (0.75, 0.38), '$\\sigma T_{\\rm ph}^4=\\sigma T_{\\rm eff}^4+Q_{\\rm ph}$, $Q_{\\rm ph}$ = net X-ray flux at $\\tau_R=2/3$;\n'
     'photospheric pressure from $dP/d\\tau=g/\\kappa$.'),
    (9, DONE, (0.75, 0.17), 'Heating below the photosphere, $\\varepsilon=4\\pi\\rho\\int\\kappa_{\\rm abs}J_\\nu\\,d\\nu$, in $dQ/dz$;\n'
     'the slab $\\Sigma_0+2\\Sigma_{\\rm ph}$ is lit from both sides.'),
    (3, MISS, (0.08, 0.80), 'Ionisation by the X-rays, hence no Compton skin. The cold cross-section applies\n'
     'up to the surface, so soft X-rays are absorbed at the first interaction:\n'
     '$A_X\\approx0.04$ (1 keV bb) instead of $\\approx0.5$ for a grazing beam on an ionised skin.'),
    (5, MISS, (0.08, 0.53), 'Temperature of the heated layers (Compton and photoionisation heating against\n'
     'line, bremsstrahlung and Compton cooling); above $\\tau_R=2/3$ the grey $T(\\tau)$ is used.'),
    (6, MISS, (0.445, 0.80), 'Energy absorbed above $\\tau_R=2/3$ is dropped ($w=0$): its re-emission,\n'
     'half up and half down, is not modelled.'),
    (10, MISS, (0.13, 0.25), 'Compton down-scattering of hard X-rays (scattering is coherent); Klein–Nishina.'),
    (7, ADD, (0.505, 0.47), "'grey' coupling in BellLinSpectral: energy absorbed at $\\tau'<2/3$ counts with\n"
     "weight $w=\\frac{1}{2}+\\frac{3}{4}\\tau'$."),
    (11, ADD, (0.21, 0.25), 'Optional Compton recoil heating: extra absorption opacity $\\kappa_T E/m_ec^2$\n'
     '(used for the $\\Gamma$ = 1.7 spectrum).'),
]


def badge(ax, x, y, n, st):
    s = STYLE[st]
    ax.plot(x, y, marker=s['marker'], ms=17 if s['marker'] != 'D' else 15, color=s['color'], mec='white', mew=1.2,
            zorder=5, transform=ax.transAxes)
    ax.text(x, y, str(n), color='white', fontsize=8.5, fontweight='bold', ha='center', va='center', zorder=6,
            transform=ax.transAxes)


def schematic(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    for y0, y1, col, a in [(0.70, 0.90, ORANGE, 0.16), (0.38, 0.70, YELLOW, 0.16), (0.0, 0.38, BLUE, 0.10)]:
        ax.add_patch(Rectangle((0, y0), 1, y1 - y0, color=col, alpha=a, lw=0))
    ax.plot([0, 1], [0.90, 0.90], color=INK2, lw=0.8)
    ax.plot([0, 1], [0.38, 0.38], color=INK, lw=1.2, ls='--')
    kw = dict(fontsize=9.5, ha='right', color=INK)
    ax.text(0.99, 0.875, 'Compton skin (real disc): fully ionised,\nelectron scattering only', va='top', **kw)
    ax.text(0.99, 0.685, 'warm photoionised layer', va='top', **kw)
    ax.text(0.99, 0.39, 'photosphere $\\tau_R=2/3$', va='bottom', **kw)
    ax.text(0.99, 0.355, 'disc interior', va='top', **kw)
    ax.text(0.99, 0.985, 'vacuum', fontsize=8, color=INK2, va='top', ha='right')
    P, W = (0.27, 0.865), (0.36, 0.60)
    arrow(ax, (0.02, 0.975), P, VIOLET, lw=2.4)
    ax.plot(*P, marker='o', ms=6, color=VIOLET)
    arrow(ax, P, (0.36, 0.985), VIOLET, lw=1.6)
    arrow(ax, P, W, VIOLET, lw=1.6)
    arrow(ax, P, (0.215, 0.20), VIOLET, lw=1.3, ls='--')
    ax.plot(*W, marker='*', ms=13, color=YELLOW, mec=INK, mew=0.6)
    arrow(ax, W, (0.47, 0.985), GREEN, lw=1.6)
    arrow(ax, W, (0.47, 0.30), GREEN, lw=1.6)
    ax.text(0.03, 0.935, 'X-ray beam', color=VIOLET, fontsize=9, va='top')
    ax.text(0.375, 0.975, 'reflected', color=VIOLET, fontsize=9, va='top')
    ax.text(0.475, 0.975, 're-emission', color=GREEN, fontsize=9, va='top')
    ax.text(0.03, 0.17, 'hard X-rays', color=VIOLET, fontsize=9)
    ax.text(0.005, 0.015, 'schematic, vertical scale ≈ log Σ; the beam is drawn far steeper than the real θ ≈ 89.7°',
            fontsize=7.5, color=INK2)
    for n, st, (x, y), _ in ITEMS:
        badge(ax, x, y, n, st)
    ax.set_title('(a) where the AlphaDiSC spectral scheme acts', loc='left', fontsize=11)


def legend(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    y = 0.985
    for st in (DONE, MISS, ADD):
        s = STYLE[st]
        ax.plot(0.02, y - 0.012, marker=s['marker'], ms=11, color=s['color'], transform=ax.transAxes)
        ax.text(0.06, y, s['label'], fontsize=10.5, fontweight='bold', va='top')
        y -= 0.05
        for n, st2, _, txt in ITEMS:
            if st2 != st:
                continue
            lines = txt.split('\n')
            badge(ax, 0.02, y - 0.012, n, st)
            ax.text(0.06, y, txt, fontsize=9, va='top', linespacing=1.35)
            y -= 0.026 * len(lines) + 0.014
        y -= 0.025
    ax.set_title('(b) what is and is not included', loc='left', fontsize=11)


if __name__ == '__main__':
    fig = plt.figure(figsize=(17, 9.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.04, left=0.01, right=0.995, top=0.94, bottom=0.02)
    schematic(fig.add_subplot(gs[0]))
    legend(fig.add_subplot(gs[1]))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', 'xray', 'skin_alphadisc.png')
    fig.savefig(out, dpi=130); fig.savefig(out.replace('.png', '.pdf'))
    print(out)
