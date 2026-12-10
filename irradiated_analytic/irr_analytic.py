"""
Irradiated alpha-disc vertical structure with ANALYTIC opacities (Bell & Lin 1994 two-component
or Kramers) and ideal-gas EoS, re-using the irradiation machinery of alpha_disc.mesa_vs
(Mescheryakov et al. 2011 two-stream scheme and the simple 'zero assumption' scheme),
without requiring mesa2py.

Irradiation level (user prescription):
    Q_irr_inc = C * cos(theta) * Mdot c^2 / (4 pi r^2),   cos(theta) = f_geom * z0 / r,
i.e. L_X_irr = C * Mdot * c^2 for the advanced (spectral) scheme. In the simple scheme the
whole Q_irr_inc is thermalised at the photosphere: sigma T_irr^4 = Q_irr_inc.

Changes w.r.t. mesa_vs.ExternalIrradiation:
  * photo-absorption cross-section (Morrison & McCammon 1983) cached on the frequency grid;
    above 10 keV the last MM83 segment (8.3-10 keV, beyond the Fe K edge) is extrapolated;
    below 0.03 keV the first segment is used (only matters if the grid goes that low).
  * optional Compton heating: an extra 'absorption' opacity kappa_T * E/(m_e c^2)
    (non-relativistic recoil, 4kT term and Klein-Nishina corrections neglected).
"""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # repo root: alpha_disc

import numpy as np
from astropy import constants as const
from astropy import units

# --- stub out mesa2py so that mesa_vs can be imported for its pure-python mixins -------------
if 'opacity' not in sys.modules:
    _stub = types.ModuleType('opacity')

    class _NoOpac:
        def __init__(self, *args, **kwargs):
            pass

    _stub.Opac = _NoOpac
    sys.modules['opacity'] = _stub

from alpha_disc import vs as _vs  # noqa: E402
from alpha_disc import mesa_vs as _mvs  # noqa: E402

sigmaSB = const.sigma_sb.cgs.value
c = const.c.cgs.value
G = const.G.cgs.value
M_sun = const.M_sun.cgs.value
proton_mass = const.m_p.cgs.value
me_c2_keV = (const.m_e * const.c ** 2).to('keV').value
kappa_T = 0.34

Vars = _vs.Vars


def sigma_MM83(E):
    """Morrison & McCammon (1983) photo-absorption cross-section per H atom [cm^2], E in keV (array).
    Extrapolated with the edge-segments outside 0.03-10 keV."""
    edges = np.array([0.030, 0.100, 0.284, 0.400, 0.532, 0.707, 0.867, 1.303, 1.840, 2.471,
                      3.210, 4.038, 7.111, 8.331, 10.000])
    coef = np.array([[17.3, 608.1, -2150.0], [34.6, 267.9, -476.1], [78.1, 18.8, 4.3],
                     [71.4, 66.8, -51.4], [95.5, 145.8, -61.1], [308.9, -380.6, 294.0],
                     [120.6, 169.3, -47.7], [141.3, 146.8, -31.5], [202.7, 104.7, -17.0],
                     [342.7, 18.7, 0.0], [352.2, 18.7, 0.0], [433.9, -2.4, 0.75],
                     [629.0, 30.9, 0.0], [701.2, 25.2, 0.0]])
    E = np.atleast_1d(E).astype(float)
    # segment index: (edges[i], edges[i+1]] -> i ; clip outside range to first/last segment
    idx = np.searchsorted(edges, E, side='left') - 1
    idx = np.clip(idx, 0, len(coef) - 1)
    c0, c1, c2 = coef[idx].T
    return (c0 + c1 * E + c2 * E ** 2) * E ** (-3) * 1e-24


class AnalyticIrradiationMixin:
    """Overrides cross-section evaluation of mesa_vs.ExternalIrradiation with a cached array version."""
    compton_heating = False

    def _setup_kdnu(self):
        E = (self.nu_irr * units.Hz).to('keV', equivalencies=units.spectral()).value
        self.E_irr_keV = E
        k = sigma_MM83(E) / proton_mass
        if self.compton_heating:
            k = k + kappa_T * E / me_c2_keV
        self._kd = dict(zip(self.nu_irr.tolist(), (k * proton_mass).tolist()))
        self.k_d_nu_arr = k

    def sigma_d_nu(self, nu):  # called by mesa_vs.ExternalIrradiation per frequency
        return self._kd[nu]

    def irr_budget(self):
        """Returns (Q_inc, Q_abs_top, Q_abs_ph): incident flux on the disc surface cos(theta)*int F_nu,
        net X-ray flux entering the atmosphere at tau=0 (=(1-albedo)*Q_inc) and net X-ray flux crossing
        the Rosseland photosphere (this one enters the structure as Q_irr)."""
        from scipy.integrate import simpson
        Pph = self.Sigma_ph * self.z0 * self.omegaK ** 2
        tau_X = (kappa_T + self.k_d_nu_arr) * (self.Sigma0_par + 2 * self.Sigma_ph)
        Q_inc = self.cos_theta_irr * simpson(self.F_nu_irr, x=self.nu_irr)
        Q_top = simpson(self.H_tot(self.F_nu_irr, tau_X, 0.0), x=self.nu_irr)
        Q_ph = simpson(self.H_tot(self.F_nu_irr, tau_X, Pph), x=self.nu_irr)
        return Q_inc, Q_top, Q_ph


class IntegratedPphIrrMixin:
    """Photospheric total pressure for the advanced scheme obtained by integrating
    dP_tot/dtau = g/kappa from tau=0 (P_tot(0) = P_rad(T(0)) + tiny) to tau=2/3 with
    T^4 = Teff^4 (1/2 + 3tau/4) + Q_irr_ph/sigma, as the base (non-irradiated) class does.
    The original mesa_vs version uses P_tot = (2/3) g/kappa(tau=2/3), which gives P_gas<0
    when the local Eddington ratio at the photosphere exceeds ~1/2 (radiation-dominated zone)."""

    def _Pph_integrated(self, Tirr4):
        from scipy.integrate import solve_ivp
        g = self.z0 * self.omegaK ** 2

        def rhs(tau, P):
            T = (self.Teff ** 4 * (0.5 + 0.75 * tau) + Tirr4) ** 0.25
            Pg = P[0] - self.rad_pressure(T)
            if Pg <= 0 or not np.isfinite(Pg):
                return [np.nan]
            rho, eos = self.law_of_rho(Pg, T, True)
            return [g / self.law_of_opacity(rho, T, lnfree_e=eos.lnfree_e)]

        T0 = (0.5 * self.Teff ** 4 + Tirr4) ** 0.25
        sol = solve_ivp(rhs, [0, 2 / 3], [1e-7 * self.P_norm + self.rad_pressure(T0)], rtol=self.eps, method='RK23')
        return sol.y[0][-1]

    def P_ph_irr(self, Pph):  # Pph = P_total_ph (trial); returns P_total at tau=2/3
        return self._Pph_integrated(self.Q_irr_ph(Pph) / sigmaSB)


class RelTolInitialMixin:
    """Copy of mesa_vs.ExternalIrradiation.initial with a RELATIVE tolerance on the photospheric
    pressure equation (the original absolute 1e-7 dyn/cm^2 fails by round-off for large P_ph)."""

    def initial(self):
        from scipy.optimize import brentq

        def fun_P_ph(x):
            return abs(x) - self.P_ph_irr(abs(x))

        if not self.P_ph_key:
            if self.P_ph_0 is None:
                self.P_ph_0 = self._Pph_integrated(0.0)
            sign_P_ph = fun_P_ph(self.P_ph_0)
            if np.isnan(sign_P_ph):
                raise _mvs.PphNotConvergeError(sign_P_ph, self.P_ph_0, self.z0 / self.r, self.Sigma0_par)
            factor = 0.5 if sign_P_ph > 0 else 2.0
            P_ph_a = self.P_ph_0
            while True:
                self.P_ph_0 *= factor
                f = fun_P_ph(self.P_ph_0)
                if sign_P_ph * f < 0:
                    break
                if np.isnan(f):
                    factor = 1.02
                if factor != 1.02:
                    P_ph_a = self.P_ph_0
                if self.P_ph_0 > P_ph_a and factor == 1.02:
                    raise _mvs.PphNotConvergeError(f, self.P_ph_0, self.z0 / self.r, self.Sigma0_par)
            P_ph = brentq(fun_P_ph, self.P_ph_0, P_ph_a, xtol=1e-300, rtol=1e-12)
            P_ph = abs(P_ph)
            if abs(fun_P_ph(P_ph)) > 1e-8 * P_ph:
                raise _mvs.PphNotConvergeError(fun_P_ph(P_ph))
            self.P_ph_0 = P_ph * 1.98
            if self.fitted:
                self.P_ph_parameter = P_ph
                self.P_ph_key = True
        else:
            P_ph = self.P_ph_parameter

        self.Sigma_ph = P_ph / (self.z0 * self.omegaK ** 2)
        Q_initial = self.Q_initial(Pph=P_ph)
        Qirr = (Q_initial - 1) * self.Q_norm
        self.C_irr = Qirr / simpson_(self.F_nu_irr, self.nu_irr)
        self.T_irr = (Qirr / sigmaSB) ** (1 / 4)
        self.Q_irr = Qirr
        P_gas_ph = P_ph - self.rad_pressure((self.Teff ** 4 + self.T_irr ** 4) ** 0.25)
        if P_gas_ph < 0 or np.isnan(P_gas_ph):
            raise _vs.PgasPradNotConvergeError(P_gas=P_gas_ph, P_rad=P_ph - P_gas_ph,
                                               t=0.0, z0r=self.z0 / self.r, Sigma0_par=self.Sigma0_par)
        y = np.empty(4, dtype=np.float64)
        y[Vars.S] = 0
        y[Vars.P] = P_gas_ph / self.P_norm
        y[Vars.Q] = Q_initial
        y[Vars.T] = (Q_initial * self.Q_norm / sigmaSB) ** (1 / 4) / self.T_norm
        return y


def simpson_(y, x):
    from scipy.integrate import simpson
    return simpson(y, x=x)


class BaseAnalyticExternalIrradiation(_mvs.BaseExternalIrradiation):
    def __init__(self, Mx, alpha, r, F, nu_irr, spectrum_irr, L_X_irr, spectrum_irr_par,
                 args_spectrum_irr=(), kwargs_spectrum_irr={}, cos_theta_irr=None, cos_theta_irr_exp=1 / 12,
                 eps=1e-5, compton_heating=False):
        super().__init__(Mx, alpha, r, F, nu_irr, spectrum_irr, L_X_irr, spectrum_irr_par,
                         args_spectrum_irr=args_spectrum_irr, kwargs_spectrum_irr=kwargs_spectrum_irr,
                         cos_theta_irr=cos_theta_irr, cos_theta_irr_exp=cos_theta_irr_exp, eps=eps)
        self.nu_irr = np.asarray(self.nu_irr, dtype=float)
        self.compton_heating = compton_heating
        self._setup_kdnu()


class BellLinExternalIrradiation(_vs.IdealGasMixin, _vs.BellLin1994TwoComponentOpacityMixin,
                                 _vs.RadiativeTempGradient, AnalyticIrradiationMixin, RelTolInitialMixin, IntegratedPphIrrMixin,
                                 _mvs.ExternalIrradiation, BaseAnalyticExternalIrradiation):
    """Bell & Lin (1994) opacities, ideal gas (mu=0.6), radiative transport,
    advanced X-ray irradiation (Mescheryakov et al. 2011)."""
    pass


class KramersExternalIrradiation(_vs.IdealGasMixin, _vs.KramersOpacityMixin,
                                 _vs.RadiativeTempGradient, AnalyticIrradiationMixin, RelTolInitialMixin, IntegratedPphIrrMixin,
                                 _mvs.ExternalIrradiation, BaseAnalyticExternalIrradiation):
    pass


# ----------------------------- simple ('zero assumption') scheme ---------------------------------
class BaseAnalyticIrrZero(_vs.BaseVerticalStructure):
    """sigma T_irr^4 = C * f_geom * (z0/r) * Mdot c^2 / (4 pi r^2), evaluated at the current z0
    (self-consistent incidence angle), or with a fixed cos_theta_irr."""

    def __init__(self, Mx, alpha, r, F, Mdot, C, cos_theta_irr=None, cos_theta_irr_exp=1 / 12, eps=1e-5,
                 Q_irr_fixed=None):
        self.Q_irr_fixed = Q_irr_fixed  # if given [erg/s/cm^2], overrides the C-prescription
        self.Mdot_ = Mdot
        self.C = C
        self.cos_theta_fixed = cos_theta_irr
        self.cos_theta_irr_exp = cos_theta_irr_exp
        super().__init__(Mx, alpha, r, F, eps=eps, mu=0.6)
        self.P_ph_0 = None
        self.P_ph_key = False
        self.P_ph_parameter = None

    @property
    def cos_theta_irr(self):
        if self.cos_theta_fixed is not None:
            return self.cos_theta_fixed
        return self.cos_theta_irr_exp * self.z0 / self.r

    @property
    def Q_irr(self):
        if self.Q_irr_fixed is not None:
            return self.Q_irr_fixed
        return self.C * self.cos_theta_irr * self.Mdot_ * c ** 2 / (4 * np.pi * self.r ** 2)

    @property
    def T_irr(self):
        return (self.Q_irr / sigmaSB) ** 0.25


class IrrZeroMixin(IntegratedPphIrrMixin):
    """Simple scheme: irradiation flux thermalised at the photosphere, T_ph^4 = Teff^4 + T_irr^4,
    Q(z0) = Q_vis; photospheric pressure by integration (see IntegratedPphIrrMixin)."""

    def P_ph(self):
        Ptot = self._Pph_integrated(self.T_irr ** 4)
        Pg = Ptot - self.rad_pressure((self.Teff ** 4 + self.T_irr ** 4) ** 0.25)
        if Pg < 0 or not np.isfinite(Pg):
            raise _vs.PgasPradNotConvergeError(P_gas=Pg, P_rad=Ptot - Pg, t=0.0, z0r=self.z0 / self.r)
        return Pg

    def initial(self):
        y = np.empty(4, dtype=np.float64)
        y[Vars.S] = 0
        y[Vars.P] = self.P_ph() / self.P_norm
        y[Vars.Q] = 1.0
        y[Vars.T] = (self.Teff ** 4 + self.T_irr ** 4) ** 0.25 / self.T_norm
        return y


class BellLinIrrZero(_vs.IdealGasMixin, _vs.BellLin1994TwoComponentOpacityMixin, _vs.RadiativeTempGradient,
                     IrrZeroMixin, BaseAnalyticIrrZero):
    pass


# ----------------------------------------- spectra ----------------------------------------------
def spec_bb(E, kT):
    """Planck B_E shape per keV."""
    return E ** 3 / np.expm1(E / kT)


def spec_cutoffpl(E, Gamma, Ecut):
    """Photon index Gamma with exponential cutoff: energy spectrum F_E ~ E^(1-Gamma) exp(-E/Ecut)."""
    return E ** (1 - Gamma) * np.exp(-E / Ecut)


def spec_bb_plus_pl(E, kT, Gamma, Ecut, f_pl):
    """Soft-state-like: blackbody (fraction 1-f_pl of energy) + cutoff power law (fraction f_pl)."""
    from scipy.integrate import simpson
    b = spec_bb(E, kT)
    p = spec_cutoffpl(E, Gamma, Ecut)
    return (1 - f_pl) * b / simpson(b, x=E) + f_pl * p / simpson(p, x=E)


# ----------------------------------- robust 1D z0 fitting ---------------------------------------
def robust_fit_z0(s, zgrid=None, verbose=False):
    """Fit z0 for structures whose fit() is a 1D root search of Q(z=0)=0 over z0/r
    (non-irradiated and 'zero assumption' irradiated classes). Scans z0/r, skips z0 for which the
    integration fails (P_gas<0, common in radiation-pressure dominated parts) and brackets the root.
    """
    from scipy.optimize import brentq

    def qc(z):
        s.z0 = z * s.r
        if hasattr(s, 'P_ph_key'):
            s.P_ph_0 = None
            s.P_ph_key = False
            s.fitted = False
        try:
            return s.y_c()[Vars.Q]
        except Exception:
            return np.nan

    if zgrid is None:
        zgrid = np.geomspace(2e-3, 0.4, 90)
    for level in range(4):
        q = np.array([qc(z) for z in zgrid])
        ok = np.isfinite(q)
        cand = [i for i in range(len(zgrid) - 1) if ok[i] and ok[i + 1] and q[i] * q[i + 1] < 0]
        if cand:
            i = cand[0]
            z0r = brentq(qc, zgrid[i], zgrid[i + 1], xtol=1e-10, rtol=1e-10)
            qc(z0r)
            s.fitted = True
            if hasattr(s, 'P_ph_key'):  # freeze photospheric pressure as in mesa_vs
                s.P_ph_0 = None
                s.y_c()
            return z0r
        # refine around valid points / around sign-change pairs with an invalid point between
        good = np.where(ok)[0]
        if len(good) == 0:
            raise RuntimeError('no valid z0 found')
        lo = zgrid[max(good[0] - 1, 0)]
        hi = zgrid[min(good[-1] + 1, len(zgrid) - 1)]
        zgrid = np.linspace(lo, hi, 120)
        if verbose:
            print('refine', lo, hi)
    raise RuntimeError('z0 root not bracketed')


# ================= spectral scheme with a consistent photosphere and selectable thermal coupling =================
class NoHydrostaticAtmosphere(Exception):
    def __init__(self, z0r, Sigma0_par):
        self.message = (f'no hydrostatic atmosphere above tau_R=2/3 (P_gas -> 0): radiation force of viscous + '
                        f'reprocessed X-ray flux exceeds gravity; z0r={z0r:g}, Sigma0_par={Sigma0_par:g}')

    def __str__(self):
        return self.message


class SpectralPhotosphereMixin:
    """Photospheric boundary for the Mescheryakov et al. (2011) X-ray scheme.

    * Photospheric column Sigma_ph = column above tau_R = 2/3, from integrating dP/dtau = g/kappa
      (P_tot(0) = P_rad(T(0)) is NOT counted as column; earlier versions took Sigma_ph = P_ph/g).
    * Net X-ray flux F_X(Sigma) = int H_tot dnu (two-stream, with the code's H_tot) tabulated vs column.
      Q_top = F_X(0) = (1-albedo) Q_inc, Q_ph = F_X(Sigma_ph).
    * Thermal coupling at the photosphere, sigma T_ph^4 = Teff^4 sigma + Q_couple:
        coupling='code': Q_couple = Q_ph                                 (as in mesa_vs: energy absorbed above
                                                                          tau_R=2/3 is dropped)
        coupling='grey': Q_couple = Q_top/2 + (3/4) int_0^{2/3} F_X dtau_R  (grey Eddington radiative equilibrium:
                                                                          thermal flux = F_X(tau), J(0) = 2H(0))
      and in the atmosphere tau in [0, 2/3] the same T(tau) law is used. Below the photosphere both couplings
      are identical (Q(z0) = Q_vis + Q_ph, X-ray heating eps(z) inside).
    """
    coupling = 'code'

    def _ph_key(self):
        return (self.z0, self.Sigma0_par)

    def _Fx_table(self, Sigma_ph_guess):
        from scipy.integrate import simpson
        g = self.z0 * self.omegaK ** 2
        tau_X = (kappa_T + self.k_d_nu_arr) * (self.Sigma0_par + 2 * Sigma_ph_guess)
        Smax = min(max(30 * Sigma_ph_guess, 30.0), 0.999 * (self.Sigma0_par / 2 + Sigma_ph_guess))
        Sg = np.concatenate([[0.0], np.geomspace(1e-9, Smax, 90)])
        F = np.array([simpson(self.H_tot(self.F_nu_irr, tau_X, S * g), x=self.nu_irr) for S in Sg])
        return Sg, F

    def _atmosphere(self, Fx, Q_top, Q_couple_code):
        """Integrate tau_R = 0..2/3 for (P_gas, I = int F_X dtau, Sigma).
        dP_gas/dtau = g/kappa - dP_rad/dtau, dP_rad/dtau = (Q_vis + F_X)/c for the grey coupling (the reprocessed
        X-ray energy flows out through the layers above the deposition depth), Q_vis/c otherwise or if
        irr_force=False. Raises NoHydrostaticAtmosphere if P_gas reaches 0 (locally super-Eddington flux).
        Returns (P_tot(2/3), Sigma_ph, I)."""
        from scipy.integrate import solve_ivp
        g = self.z0 * self.omegaK ** 2
        grey = self.coupling == 'grey'
        force = grey and getattr(self, 'irr_force', True)

        def Tirr4(I):
            return (0.5 * Q_top + 0.75 * I) / sigmaSB if grey else Q_couple_code / sigmaSB

        def rhs(tau, y):
            Pg, I, S = y
            if Pg <= 0 or not np.isfinite(Pg):
                return [np.nan] * 3
            T = (self.Teff ** 4 * (0.5 + 0.75 * tau) + Tirr4(I)) ** 0.25
            rho, eos = self.law_of_rho(Pg, T, True)
            kap = self.law_of_opacity(rho, T, lnfree_e=eos.lnfree_e)
            fx = Fx(S)
            return [g / kap - (self.Q0 + (fx if force else 0.0)) / c, fx, 1 / kap]

        def neg(tau, y):
            return y[0]
        neg.terminal = True
        neg.direction = -1
        sol = solve_ivp(rhs, [0, 2 / 3], [1e-7 * self.P_norm, 0.0, 0.0], rtol=self.eps, method='RK23', events=neg)
        if sol.status != 0 or sol.t[-1] < 2 / 3 - 1e-12:
            raise NoHydrostaticAtmosphere(self.z0 / self.r, getattr(self, 'Sigma0_par', np.nan))
        Pg, I, S = sol.y[:, -1]
        T = (self.Teff ** 4 + Tirr4(I)) ** 0.25
        return Pg + self.rad_pressure(T), S, I

    def _photosphere(self):
        from scipy.optimize import brentq
        Sguess = getattr(self, '_Sph_last', None) or (2 / 3) / kappa_T
        Sg, F = self._Fx_table(Sguess)
        lSg = np.log(np.maximum(Sg, 1e-30))

        def Fx(S):
            if S <= Sg[1]:
                return F[0]
            return np.interp(np.log(S), lSg[1:], F[1:])

        Q_top = F[0]

        def resid(lnS):  # code coupling: Q_couple depends on Sigma_ph itself -> 1D root in ln Sigma_ph
            S = np.exp(lnS)
            P, S_out, I = self._atmosphere(Fx, Q_top, Fx(S))
            return np.log(S_out) - lnS

        if self.coupling == 'grey':
            P, Sph, I = self._atmosphere(Fx, Q_top, None)
            Q_couple = 0.5 * Q_top + 0.75 * I
        else:
            a = np.log(Sguess)
            fa = resid(a)
            step = 0.5 if fa > 0 else -0.5
            b = a
            for _ in range(60):
                b = b + step
                fb = resid(b)
                if np.isfinite(fb) and fa * fb < 0:
                    break
                if np.isfinite(fb):
                    a, fa = b, fb
            lnS = brentq(resid, min(a, b), max(a, b), xtol=1e-10)
            Sph = np.exp(lnS)
            P, _, I = self._atmosphere(Fx, Q_top, Fx(Sph))
            Q_couple = Fx(Sph)
        self._Sph_last = Sph
        return dict(P_ph=P, Sigma_ph=Sph, Q_top=Q_top, Q_ph=Fx(Sph), Q_couple=Q_couple, I=I, Sg=Sg, F=F)

    def initial(self):
        key = self._ph_key()
        if getattr(self, '_ph_cache_key', None) != key:
            self._ph = self._photosphere()
            self._ph_cache_key = key
        ph = self._ph
        self.Sigma_ph = ph['Sigma_ph']
        self.Q_irr_net_ph = ph['Q_ph']
        self.Q_irr = ph['Q_couple']
        self.T_irr = (max(ph['Q_couple'], 0.0) / sigmaSB) ** 0.25
        self.C_irr = ph['Q_couple'] / simpson_(self.F_nu_irr, self.nu_irr)
        T_ph = (self.Teff ** 4 + ph['Q_couple'] / sigmaSB) ** 0.25
        P_gas_ph = ph['P_ph'] - self.rad_pressure(T_ph)
        if P_gas_ph < 0 or not np.isfinite(P_gas_ph):
            raise _vs.PgasPradNotConvergeError(P_gas=P_gas_ph, P_rad=self.rad_pressure(T_ph), t=0.0,
                                               z0r=self.z0 / self.r, Sigma0_par=self.Sigma0_par)
        y = np.empty(4, dtype=np.float64)
        y[Vars.S] = 0
        y[Vars.P] = P_gas_ph / self.P_norm
        y[Vars.Q] = 1 + ph['Q_ph'] / self.Q_norm
        y[Vars.T] = T_ph / self.T_norm
        return y

    def irr_budget(self):
        """(Q_inc, Q_top, Q_ph, Q_couple): incident, absorbed (=(1-albedo)Q_inc), net X-ray flux crossing
        tau_R=2/3 (absorbed inside the structure), flux entering the photospheric temperature."""
        self.initial()
        Q_inc = self.cos_theta_irr * simpson_(self.F_nu_irr, self.nu_irr)
        return Q_inc, self._ph['Q_top'], self._ph['Q_ph'], self._ph['Q_couple']

    def Fx_profile(self, nS=200):
        """Net X-ray flux vs column from the surface, total and per frequency (for diagnostics)."""
        self.initial()
        g = self.z0 * self.omegaK ** 2
        tau_X = (kappa_T + self.k_d_nu_arr) * (self.Sigma0_par + 2 * self.Sigma_ph)
        Smax = min(1e3, 0.999 * (self.Sigma0_par / 2 + self.Sigma_ph))
        Sg = np.concatenate([[0.0], np.geomspace(1e-9, Smax, nS)])
        Hnu = np.array([self.H_tot(self.F_nu_irr, tau_X, S * g) for S in Sg])  # [nS+1, nnu]
        return Sg, Hnu


class BellLinSpectral(_vs.IdealGasMixin, _vs.BellLin1994TwoComponentOpacityMixin, _vs.RadiativeTempGradient,
                      SpectralPhotosphereMixin, AnalyticIrradiationMixin, _mvs.ExternalIrradiation,
                      BaseAnalyticExternalIrradiation):
    """Spectral X-ray irradiation with consistent photosphere; set coupling='code' or 'grey'."""

    def __init__(self, *args, coupling='code', irr_force=True, **kwargs):
        self.coupling = coupling
        self.irr_force = irr_force
        super().__init__(*args, **kwargs)
