"""Monte Carlo: reflection of a grazing beam (cos theta = mu0) by a pure Thomson-scattering slab of vertical
optical depth tau_s lying on a diffusely reflecting base of albedo A_b (Lambert)."""
import numpy as np
rng = np.random.default_rng(1)

def thomson_cos(n):
    q = 8 * rng.random(n) - 4
    s = np.sqrt(q * q / 4 + 1)
    return np.cbrt(q / 2 + s) + np.cbrt(q / 2 - s)

def rotate(u, ct):
    st = np.sqrt(1 - ct ** 2); ph = 2 * np.pi * rng.random(len(ct))
    ux, uy, uz = u.T
    a = np.abs(uz) > 0.99999
    out = np.empty_like(u)
    d = np.sqrt(np.maximum(1 - uz ** 2, 1e-30))
    out[:, 0] = st * (ux * uz * np.cos(ph) - uy * np.sin(ph)) / d + ux * ct
    out[:, 1] = st * (uy * uz * np.cos(ph) + ux * np.sin(ph)) / d + uy * ct
    out[:, 2] = -st * np.cos(ph) * d + uz * ct
    out[a, 0] = st[a] * np.cos(ph[a]); out[a, 1] = st[a] * np.sin(ph[a]); out[a, 2] = np.sign(uz[a]) * ct[a]
    return out / np.linalg.norm(out, axis=1)[:, None]

def albedo(tau_s, mu0, A_b=0.0, n=200000):
    """returns (reflected fraction, fraction reflected before ever reaching the base)"""
    u = np.tile([np.sqrt(1 - mu0 ** 2), 0, mu0], (n, 1))  # uz>0 = downward; depth t measured downward
    t = np.zeros(n); alive = np.ones(n, bool); refl = np.zeros(n, bool); touched = np.zeros(n, bool)
    for _ in range(5000):
        idx = np.flatnonzero(alive)
        if idx.size == 0: break
        l = -np.log(rng.random(idx.size)); tn = t[idx] + l * u[idx, 2]
        up = tn < 0; refl[idx[up]] = True; alive[idx[up]] = False
        bot = tn > tau_s; ib = idx[bot]; touched[ib] = True
        keep = rng.random(ib.size) < A_b
        alive[ib[~keep]] = False
        kb = ib[keep]; t[kb] = tau_s
        m = np.sqrt(rng.random(kb.size)); phi = 2 * np.pi * rng.random(kb.size)
        u[kb] = np.c_[np.sqrt(1 - m ** 2) * np.cos(phi), np.sqrt(1 - m ** 2) * np.sin(phi), -m]
        sc = ~up & ~bot; isc = idx[sc]; t[isc] = tn[sc]
        u[isc] = rotate(u[isc], thomson_cos(isc.size))
    return refl.mean(), (refl & ~touched).mean()


def skin_base_s(l, xi_crit, mu, Gam=0.0):
    """Base of the Compton skin, optical depth along the beam s = tau_s/mu, from
    Xi(s) = l [exp(-s)/mu + 2 (1 - exp(-s))] / (12 mu (1 - Gam) s) = xi_crit,  l = L_X/L_Edd,  mu = cos theta = z0/12r."""
    from scipy.optimize import brentq
    f = lambda s: l * (np.exp(-s) / mu + 2 * (1 - np.exp(-s))) / (12 * mu * (1 - Gam) * s) - xi_crit
    return brentq(f, 1e-4, 200)


if __name__ == '__main__':
    # python3 skin_mc.py [run]: 'run' recomputes the albedo grid (cos theta = 0.0055, A_b = 0, 0.1, 0.3; a few minutes)
    # into output/xray/skin_mc.json; then prints the skin base and albedo against L_X/L_Edd (Table O.3 of Paper II).
    import json, os, sys
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', 'xray', 'skin_mc.json')
    if 'run' in sys.argv[1:] or not os.path.exists(fn):
        mu0 = 0.0055
        xs = np.geomspace(0.05, 30, 16)
        res = {str(Ab): [albedo(x * mu0, mu0, Ab) for x in xs] for Ab in (0.0, 0.1, 0.3)}
        json.dump(dict(mu0=mu0, x=xs.tolist(), A=res), open(fn, 'w'))
    d = json.load(open(fn))
    x, A0 = np.array(d['x']), np.array([a[0] for a in d['A']['0.0']])
    A_of = lambda s: np.interp(np.log(s), np.log(x), A0)
    for mu in (0.0053, 0.0025):
        print(f'cos theta = {mu}: L_X/L_Edd  s_s / tau_s / A_skin for Xi_crit = 30, 10, 3')
        for l in (0.01, 0.03, 0.1, 0.3, 0.77):
            cells = []
            for xc in (30, 10, 3):
                s = skin_base_s(l, xc, mu)
                cells.append(f'{s:5.2f}/{s * mu:.4f}/{A_of(s):.2f}')
            print(f'  {l:5.2f}  ' + '   '.join(cells))
