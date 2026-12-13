import jax
import jax.numpy as jnp
import numpy as np
import pytest
from essos.background_species import BackgroundSpecies, coulomb_logarithm, d_nu_D_ab, nu_D_ab, nu_s_ab
from essos.constants import ELECTRON_MASS, PROTON_MASS, ELEMENTARY_CHARGE, EPSILON_0


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_chandrasekhar_matches_positive_integral_at_zero_and_small_speed(dtype):
    """G(x)=2x/sqrt(pi) int_0^1 t² exp(-x²t²) dt has a regular origin."""
    from scipy.integrate import quad
    from essos.background_species import chandrasekhar, d_chandrasekhar

    tolerance = 3e-5 if dtype == jnp.float32 else 2e-11
    for value in (0., 1e-10, 1e-8, 1e-6, .0999, .1001, .2499, .2501, 1., 10., -1e-8, -.2501):
        x = jnp.asarray(value, dtype=dtype)
        value = float(x)
        reference = 2*value/np.sqrt(np.pi)*quad(lambda t: t*t*np.exp(-value*value*t*t), 0, 1)[0]
        derivative = 2/np.sqrt(np.pi)*quad(lambda t: t*t*(1-2*value*value*t*t)*np.exp(-value*value*t*t), 0, 1)[0]
        assert float(chandrasekhar(x)) == pytest.approx(reference, rel=tolerance, abs=1e-30)
        assert float(d_chandrasekhar(x)) == pytest.approx(derivative, rel=tolerance)
        assert float(jax.grad(chandrasekhar)(x)) == pytest.approx(derivative, rel=tolerance)
    for value in (100., 1e4, 1e8):
        x = jnp.asarray(value, dtype=dtype)
        assert float(chandrasekhar(x)) == pytest.approx(1/(2*value**2), rel=tolerance)
        assert float(d_chandrasekhar(x)) == pytest.approx(-1/value**3, rel=tolerance, abs=1e-30)
        assert float(jax.grad(chandrasekhar)(x)) == pytest.approx(-1/value**3, rel=tolerance, abs=1e-30)

MASS = jnp.array([ELECTRON_MASS / PROTON_MASS, 1.0])
CHARGE = jnp.array([-1.0, 1.0])
S = jnp.linspace(0, 1, 11)
N = jnp.stack([2e19 * (1 - 0.9 * S**2), 1.8e19 * (1 - 0.9 * S**2)])
T = jnp.stack([300 * (1 - 0.95 * S), 150 * (1 - 0.9 * S)])


def local(point):
    """Constant-profile species with the values of the profiles at ``point``."""
    return BackgroundSpecies(2, MASS, CHARGE, jnp.interp(point[0], S, N[0]) * jnp.array([1.0, 0.9]),
                             jnp.array([jnp.interp(point[0], S, T[0]), jnp.interp(point[0], S, T[1])]))


def test_profiles_are_interpolated_in_the_first_coordinate():
    species = BackgroundSpecies(2, MASS, CHARGE, N, T, radial_grid=S)
    point = jnp.array([0.37, 1.0, 2.0])
    assert species.get_density(1, point) == pytest.approx(float(jnp.interp(0.37, S, N[1])))
    assert species.get_temperature(0, point) == pytest.approx(float(jnp.interp(0.37, S, T[0])))
    assert species.get_v_thermal(1, point) == pytest.approx(float(local(point).get_v_thermal(1, point)))
    assert species.get_temperature(0, jnp.array([1.2, 0.0, 0.0])) == pytest.approx(float(T[0, -1]))


def test_collision_frequencies_follow_the_local_profiles():
    species = BackgroundSpecies(2, MASS, CHARGE, N, T, radial_grid=S)
    v = 1.9e6  # 20 keV proton
    for s in (0.05, 0.6):
        point = jnp.array([s, 0.3, 0.1])
        for b in (0, 1):
            for nu in (nu_s_ab, nu_D_ab):
                assert nu(PROTON_MASS, ELEMENTARY_CHARGE, b, v, point, species) == pytest.approx(
                    float(nu(PROTON_MASS, ELEMENTARY_CHARGE, b, v, point, local(point))), rel=1e-12)
    core, edge = (nu_s_ab(PROTON_MASS, ELEMENTARY_CHARGE, 0, v, jnp.array([s, 0.0, 0.0]), species) for s in (0.05, 0.6))
    assert core != pytest.approx(float(edge), rel=0.1)


def test_constant_species_ignore_the_position():
    species = BackgroundSpecies(2, MASS, CHARGE, jnp.array([1e20, 1e20]), jnp.array([1e3, 2e3]))
    for point in (jnp.array([0.1, 0.0, 0.0]), jnp.array([0.9, 1.0, 2.0])):
        assert species.get_density(0, point) == 1e20
        assert species.get_temperature(1, point) == 2e3


@pytest.mark.parametrize("mass,charge", [(ELECTRON_MASS, -1.), (PROTON_MASS, 1.), (2*PROTON_MASS, 2.)])
def test_deflection_rate_matches_rutherford_pitch_decay(mass, charge):
    """Integrate nv 2pi b db (1-cos chi), chi=2 arctan(b90/b), for cold heavy ions."""
    species = BackgroundSpecies(2, MASS.at[1].set(1e6), CHARGE,
                                jnp.array([1e19, 1e19]), jnp.array([100., 1e-8]))
    point = jnp.zeros(3)
    nodes, weights = np.polynomial.legendre.leggauss(64)
    for speed in (2e5, 1e6, 4e6):
        ln = float(coulomb_logarithm(mass, charge*ELEMENTARY_CHARGE, 1, speed, point, species))
        b90 = abs(charge)*ELEMENTARY_CHARGE**2/(4*np.pi*EPSILON_0*mass*speed**2)
        b = 100*b90*np.exp(ln*(nodes+1)/2)
        rate = 1e19*speed*4*np.pi*b90**2*np.sum(weights*ln/2*b*b/(b*b+b90*b90))
        actual = float(nu_D_ab(mass, charge*ELEMENTARY_CHARGE, 1, speed, point, species))
        assert actual == pytest.approx(rate, rel=5e-6)


def test_deflection_rate_matches_maxwellian_flow_decay():
    """NRL Lorentz flow rate, 4 sqrt(2pi)/3 n e^4 lnL / [(4pi eps0)^2 sqrt(m) T^1.5]."""
    from scipy.special import roots_genlaguerre
    species = BackgroundSpecies(2, MASS.at[1].set(1e6), CHARGE,
                                jnp.array([1e19, 1e19]), jnp.array([100., 1e-8]))
    point = jnp.zeros(3)
    ln = float(coulomb_logarithm(ELECTRON_MASS, -ELEMENTARY_CHARGE, 1, 1., point, species))
    temperature = 100*ELEMENTARY_CHARGE
    u, weights = roots_genlaguerre(64, 0.)
    speeds = jnp.asarray(np.sqrt(2*temperature/ELECTRON_MASS*u))
    rates = np.asarray(jax.vmap(lambda v: nu_D_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 1, v, point, species))(speeds))
    flow = 4/(3*np.sqrt(np.pi))*np.sum(weights*u**1.5*rates)
    reference = 4*np.sqrt(2*np.pi)/3*1e19*ELEMENTARY_CHARGE**4*ln/((4*np.pi*EPSILON_0)**2*np.sqrt(ELECTRON_MASS)*temperature**1.5)
    assert flow == pytest.approx(reference, rel=1e-12)


@pytest.mark.parametrize("b", [0, 1])
def test_deflection_derivative_matches_autodiff_and_finite_difference(b):
    species = BackgroundSpecies(2, MASS, CHARGE, jnp.array([1e19, 1e19]), jnp.array([100., 150.]))
    point = jnp.zeros(3)
    rate = lambda v: nu_D_ab(PROTON_MASS, ELEMENTARY_CHARGE, b, v, point, species)
    for speed in (1e4, 2e5, 2e6, 1e7):
        derivative = float(d_nu_D_ab(PROTON_MASS, ELEMENTARY_CHARGE, b, speed, point, species))
        assert derivative == pytest.approx(float(jax.grad(rate)(speed)), rel=1e-8)
        h = speed*1e-4
        finite = float((rate(speed+h)-rate(speed-h))/(2*h))
        assert derivative == pytest.approx(finite, rel=1e-6)


@pytest.mark.parametrize("mass,z,background,T,n", [
    (ELECTRON_MASS, -1., 0, 2., 1e16),
    (PROTON_MASS, 1., 1, 100., 1e19),
    (2*PROTON_MASS, 1., 0, 1e4, 1e21),
    (4*PROTON_MASS, 2., 2, 1e3, 1e18),
])
def test_deflection_matches_maxwellian_integral_across_species_and_speeds(mass, z, background, T, n):
    """Helander et al. (2017): integrate H(x)=2x/sqrt(pi) int_0^1 (1-t²) exp(-x²t²) dt.

    This positive integral independently checks both the warm and cold limits,
    avoiding the implementation's subtraction of erf and Chandrasekhar terms.
    """
    from scipy.integrate import quad
    from essos.background_species import JOULE_PER_EV

    masses = np.array([ELECTRON_MASS, PROTON_MASS, 12*PROTON_MASS])
    charges = np.array([-1., 1., 6.])
    species = BackgroundSpecies(3, jnp.asarray(masses/PROTON_MASS), jnp.asarray(charges),
                                jnp.full(3, n), jnp.full(3, T))
    point = jnp.zeros(3)
    vth = np.sqrt(2*T*JOULE_PER_EV/masses[background])
    for x in (1e-3, .02, .5, 2., 8., 100.):
        lnl = lambda v: float(coulomb_logarithm(mass, z*ELEMENTARY_CHARGE, background, v, point, species))
        ln, dlog = lnl(x*vth), (lnl(x*vth*(1+1e-6)) - lnl(x*vth*(1-1e-6)))/(2e-6*x*vth)/lnl(x*vth)
        prefactor = n*(z*charges[background]*ELEMENTARY_CHARGE**2)**2*ln/(4*np.pi*EPSILON_0**2*mass**2)
        h = 2*x/np.sqrt(np.pi)*quad(lambda t: (1-t*t)*np.exp(-x*x*t*t), 0, 1, epsabs=1e-13)[0]
        dh = 2/np.sqrt(np.pi)*quad(lambda t: (1-t*t)*(1-2*x*x*t*t)*np.exp(-x*x*t*t),
                                 0, 1, epsabs=1e-13)[0]
        v = x*vth
        rate = nu_D_ab(mass, z*ELEMENTARY_CHARGE, background, v, point, species)
        derivative = d_nu_D_ab(mass, z*ELEMENTARY_CHARGE, background, v, point, species)
        assert rate == pytest.approx(prefactor*h/v**3, rel=1e-9)
        assert derivative == pytest.approx(prefactor*(x*dh-3*h)/v**4 + prefactor*h/v**3*dlog, rel=1e-8)
        if mass != masses[background]:  # a like-charge test particle also screens (NRL eq. c)
            assert nu_D_ab(mass, -z*ELEMENTARY_CHARGE, background, v, point, species) == rate


@pytest.mark.parametrize("densities", [(0., 0.), (1e19, 0.), (0., 1e19)])
def test_absent_background_species_have_zero_deflection_and_derivative(densities):
    species = BackgroundSpecies(2, MASS, CHARGE, jnp.asarray(densities), jnp.array([100., 150.]))
    for b, density in enumerate(densities):
        if density == 0:
            assert nu_D_ab(PROTON_MASS, ELEMENTARY_CHARGE, b, 1e6, jnp.zeros(3), species) == 0
            assert d_nu_D_ab(PROTON_MASS, ELEMENTARY_CHARGE, b, 1e6, jnp.zeros(3), species) == 0


def test_coulomb_logarithm_follows_the_nrl_formulary_per_pair():
    """NRL Plasma Formulary (2019) p. 34, eqs. (a)-(d); n in cm^-3, T in eV."""
    from essos.background_species import JOULE_PER_EV
    from essos.constants import ALPHA_PARTICLE_MASS, SPEED_OF_LIGHT
    assert JOULE_PER_EV == ELEMENTARY_CHARGE
    md = 2.01410177811*PROTON_MASS
    species = BackgroundSpecies(3, jnp.array([ELECTRON_MASS, PROTON_MASS, md])/PROTON_MASS, jnp.array([-1., 1., 1.]),
                                jnp.array([1.5e20, 1e20, 5e19]), jnp.array([1e4, 1e3, 2e3]))
    ln = lambda m, z, b, v: float(coulomb_logarithm(m, z*ELEMENTARY_CHARGE, b, v, jnp.zeros(3), species))
    ve = np.sqrt(3e4*ELEMENTARY_CHARGE/ELECTRON_MASS)
    # (a) electron-electron and (b) electron-ion with T_e > 10 Z^2 eV, both ways round
    assert ln(ELECTRON_MASS, -1, 0, ve) == pytest.approx(
        23.5 - np.log(1.5e14**0.5*1e4**-1.25) - np.sqrt(1e-5 + (np.log(1e4) - 2)**2/16), rel=1e-12)
    assert ln(ELECTRON_MASS, -1, 1, ve) == pytest.approx(24 - np.log(1.5e14**0.5/1e4), rel=1e-12)
    assert ln(md, 1, 0, 1e5) == pytest.approx(24 - np.log(1.5e14**0.5/1e4), rel=1e-12)
    # (c) deuteron with T_a = m v^2/3 = 500 eV on protons; the deuteron bath (5e13 at 2000 eV) and the protons screen
    vd = np.sqrt(3*500*ELEMENTARY_CHARGE/md)
    mu = md/PROTON_MASS
    assert ln(md, 1, 1, vd) == pytest.approx(
        23 - np.log((mu + 1)/(mu*1e3 + 500)*np.sqrt(5e13/2e3 + 1e14/1e3)), rel=1e-9)
    # (d) 3.5 MeV alpha beam on deuterons, screened by electrons, at 24 rms speeds of the deuterons: the continuity
    # term is (v_rms/v)^2 = 1.7e-3 of the mismatch of eqs. (c) and (d) at v_rms
    va = np.sqrt(2*3.5e6*ELEMENTARY_CHARGE/ALPHA_PARTICLE_MASS)
    mua = ALPHA_PARTICLE_MASS/PROTON_MASS
    assert ln(ALPHA_PARTICLE_MASS, 2, 2, va) == pytest.approx(
        43 - np.log(2*(mua + mu)/(mua*mu*(va/SPEED_OF_LIGHT)**2)*np.sqrt(1.5e14/1e4)), abs=2e-3)
    # (b) cold electrons, T_e < 10 Z^2 eV
    cold = BackgroundSpecies(2, jnp.array([ELECTRON_MASS/PROTON_MASS, 1.]), jnp.array([-1., 1.]),
                             jnp.array([1e20, 1e20]), jnp.array([5., 5.]))
    assert float(coulomb_logarithm(PROTON_MASS, ELEMENTARY_CHARGE, 0, 1e4, jnp.zeros(3), cold)) == pytest.approx(
        23 - np.log(1e7*5**-1.5), rel=1e-12)


def test_argon_ramsauer_townsend_minimum_and_neutral_splines():
    """Electron-Ar momentum transfer drops below 1e-21 m^2 at the ~0.23 eV
    Ramsauer-Townsend minimum and rises by >200x near 12 eV."""
    from essos.background_species import d_nu_par_ab, nu_par_ab

    n_ar = 1e24  # ~700 mbar at 6000 K
    ar_only = BackgroundSpecies(
        1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([n_ar]), jnp.array([1e-4]), cross_sections=["Ar"]
    )
    pt = jnp.zeros(3)

    def sigma_eff(energy_ev):
        v = np.sqrt(2.0 * energy_ev * ELEMENTARY_CHARGE / ELECTRON_MASS)
        nu_m = float(nu_D_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, v, pt, ar_only)
                     + nu_s_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, v, pt, ar_only)
                     - nu_par_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, v, pt, ar_only))
        m_ar = 39.948 * PROTON_MASS
        return nu_m * (ELECTRON_MASS + m_ar) / (m_ar * n_ar * v)

    s_low, s_rt, s_peak = sigma_eff(0.01), sigma_eff(0.23), sigma_eff(12.0)
    assert s_rt == pytest.approx(0.0791e-20, rel=2e-2)
    assert s_rt < 0.03 * s_low and s_rt < 0.005 * s_peak

    # Scalar hard-sphere and custom Maxwell-molecule power-law spline (sigma ~ E^-1/2).
    e_grid = np.geomspace(0.01, 1e4, 17)
    sigma_0 = 4.0e-19
    maxwell_mol = BackgroundSpecies(
        1, jnp.array([40.0]), jnp.array([0.0]), jnp.array([1e23]), jnp.array([0.5]),
        cross_sections=[(e_grid, sigma_0 * (e_grid / 1.0) ** (-0.5))],
    )
    rates = [
        float(nu_D_ab(40.0 * PROTON_MASS, ELEMENTARY_CHARGE, 0, v, pt, maxwell_mol)
              + nu_s_ab(40.0 * PROTON_MASS, ELEMENTARY_CHARGE, 0, v, pt, maxwell_mol)
              - nu_par_ab(40.0 * PROTON_MASS, ELEMENTARY_CHARGE, 0, v, pt, maxwell_mol))
        for v in (5e2, 2e3, 1e4, 5e4)
    ]
    # Polarization / Maxwell-molecule collision rate n * sigma(E) * v_rel is strictly speed-independent.
    np.testing.assert_allclose(rates, rates[0], rtol=1e-12)

    # Validation of invalid cross-section inputs.
    with pytest.raises(ValueError, match="Unknown neutral gas"):
        BackgroundSpecies(1, jnp.array([40.0]), jnp.array([0.0]), jnp.array([1e20]), jnp.array([0.1]), cross_sections=["Xe"])
    with pytest.raises(ValueError, match="length"):
        BackgroundSpecies(1, jnp.array([40.0]), jnp.array([0.0]), jnp.array([1e20]), jnp.array([0.1]), cross_sections=["Ar", "Ar"])
    assert float(d_nu_par_ab(40.0 * PROTON_MASS, ELEMENTARY_CHARGE, 0, 2e3, pt, maxwell_mol)) < 0.0


def test_neutral_einstein_detailed_balance_and_mixed_plasma_vmap():
    """Neutral Fokker-Planck moments satisfy Einstein detailed balance nu_par / nu_s = 2 T_n / (m_a v^2),
    exact autodiff speed derivatives, traced species_b vmap, and leave charged-pair lnLambda untouched."""
    from essos.background_species import d_nu_par_ab, nu_par_ab

    m_ar = 39.948 * PROTON_MASS
    mixed = BackgroundSpecies(
        3,
        jnp.array([ELECTRON_MASS / PROTON_MASS, 39.948, 39.948]),
        jnp.array([-1.0, 1.0, 0.0]),
        jnp.array([1e21, 1e21, 5e23]),
        jnp.array([1.5, 1.0, 0.4]),
        cross_sections=[None, None, "Ar"],
    )
    charged_only = BackgroundSpecies(
        2,
        jnp.array([ELECTRON_MASS / PROTON_MASS, 39.948]),
        jnp.array([-1.0, 1.0]),
        jnp.array([1e21, 1e21]),
        jnp.array([1.5, 1.0]),
    )
    pt = jnp.zeros(3)
    for ma, qa, speeds in ((ELECTRON_MASS, -ELEMENTARY_CHARGE, (2e5, 8e5, 2e6)), (m_ar, ELEMENTARY_CHARGE, (1e3, 4e3, 1.5e4))):
        for v in speeds:
            nu_d = float(nu_D_ab(ma, qa, 2, v, pt, mixed))
            nu_s = float(nu_s_ab(ma, qa, 2, v, pt, mixed))
            nu_p = float(nu_par_ab(ma, qa, 2, v, pt, mixed))
            # Einstein detailed balance: D_vv / (m_a v nu_s) = k_B T_n / m_a => nu_par / nu_s = 2 T_n / (m_a v^2).
            assert nu_p / nu_s == pytest.approx(2.0 * 0.4 * ELEMENTARY_CHARGE / (ma * v**2), rel=1e-13)
            # Cold pitch-scattering excess (nu_D - nu_par) / nu_s = m_n / m_a (isotropic thermal bath at v -> 0).
            assert (nu_d - nu_p) / nu_s == pytest.approx(m_ar / ma, rel=1e-12)
            # Speed derivatives match jax.grad and central differences.
            assert float(d_nu_D_ab(ma, qa, 2, v, pt, mixed)) == pytest.approx(
                float(jax.grad(lambda u: nu_D_ab(ma, qa, 2, u, pt, mixed))(v)), rel=1e-10
            )
            assert float(d_nu_par_ab(ma, qa, 2, v, pt, mixed)) == pytest.approx(
                float(jax.grad(lambda u: nu_par_ab(ma, qa, 2, u, pt, mixed))(v)), rel=1e-10
            )
        # Traced species_b vmap sums charged + neutral contributions cleanly; charged rates match charged_only.
        v0 = speeds[1]
        vmapped = jax.jit(lambda u: jax.vmap(nu_D_ab, in_axes=(None, None, 0, None, None, None))(
            ma, qa, mixed.species_indeces, u, pt, mixed
        ))(v0)
        assert vmapped.shape == (3,) and bool(jnp.all(vmapped > 0))
        for b in (0, 1):
            assert float(vmapped[b]) == pytest.approx(float(nu_D_ab(ma, qa, b, v0, pt, charged_only)), rel=1e-12)
            # Autodiff wrt speed through charged species in a mixed plasma must stay finite (alpha == 0 branch)
            assert np.isfinite(float(jax.grad(lambda u: nu_D_ab(ma, qa, b, u, pt, mixed))(v0)))
    # Multiply charged ions in Ar scatter via Z-scaled polarization rather than singly-charged Ar+-Ar charge exchange;
    # and non-parent ions (Li+, D+) use CRC polarizability Langevin.
    ar_cold = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([1e22]), jnp.array([1e-6]), cross_sections=["Ar"])
    nu_ar2 = float(nu_s_ab(39.948 * PROTON_MASS, 2 * ELEMENTARY_CHARGE, 0, 1e4, pt, ar_cold))
    nu_ar1 = float(nu_s_ab(39.948 * PROTON_MASS, ELEMENTARY_CHARGE, 0, 1e4, pt, ar_cold))
    assert nu_ar2 != pytest.approx(nu_ar1, rel=0.1) and nu_ar2 != pytest.approx(2.0 * nu_ar1, rel=0.1)
    nu_li2 = float(nu_s_ab(7.016 * PROTON_MASS, 2 * ELEMENTARY_CHARGE, 0, 1e4, pt, ar_cold))
    nu_li1 = float(nu_s_ab(7.016 * PROTON_MASS, ELEMENTARY_CHARGE, 0, 1e4, pt, ar_cold))
    assert nu_li2 == pytest.approx(2.0 * nu_li1, rel=1e-12)
    ar_gas = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([1e22]), jnp.array([1e-8]), cross_sections=["Ar"])
    m_d, m_ar_gas = 2.014102 * PROTON_MASS, 39.948 * PROTON_MASS
    mu_dar = m_d * m_ar_gas / (m_d + m_ar_gas)
    e_cm = 0.5 * mu_dar * 1e4**2 / ELEMENTARY_CHARGE
    alpha_ar = 11.08 * (5.29177210903e-11) ** 3
    sigma_lang = 1.105 * np.pi * np.sqrt(2 * alpha_ar * ELEMENTARY_CHARGE / (4 * np.pi * EPSILON_0 * e_cm))
    from essos.background_species import _neutral_nu_mt
    assert float(_neutral_nu_mt(m_d, 0, 1e4, pt, ar_gas, ea=ELEMENTARY_CHARGE)) == pytest.approx(1e22 * sigma_lang * 1e4, rel=1e-6)
    # Zero-speed and neutral-projectile autodiff stays finite across charged and neutral species.
    for b in range(3):
        for qa in (ELEMENTARY_CHARGE, 0.0):
            assert np.isfinite(float(nu_D_ab(m_ar, qa, b, 0.0, pt, mixed)))
            assert np.isfinite(float(jax.grad(lambda u: nu_D_ab(m_ar, qa, b, u, pt, mixed))(0.0)))


def test_ion_neutral_cross_sections_follow_phelps():
    """Phelps (1991) J. Phys. Chem. Ref. Data 20, 557, Table 7: Ar+-Ar Q_m at lab energies 1, 10, 100 eV;
    Phelps (1992) J. Phys. Chem. Ref. Data 21, 883, Table 1: H+-Ar Q_m at 0.1 and 1 eV, where the Langevin
    cross section is 11% and 15% above it."""
    from essos.background_species import _neutral_nu_mt
    ar = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([1.0]), jnp.array([1e-8]), cross_sections=["Ar"])
    # Ar+: the table itself, to its spline error; H+: the Langevin cross section, 11% and 15% above Phelps.
    for ma, energies, reference in ((39.948, (1.0, 10.0, 100.0), (113e-20, 94.2e-20, 75e-20)),
                                    (1.00728, (0.1, 1.0), (1.11 * 69e-20, 1.15 * 21e-20))):
        for e_lab, q_m in zip(energies, reference):
            g = np.sqrt(2 * e_lab * ELEMENTARY_CHARGE / (ma * PROTON_MASS))  # relative speed, Ar at rest
            sigma = float(_neutral_nu_mt(ma * PROTON_MASS, 0, g, jnp.zeros(3), ar)) / g
            assert sigma == pytest.approx(q_m, rel=0.02)
    with pytest.raises(ValueError, match="needs cross_sections"):
        BackgroundSpecies(1, jnp.array([40.0]), jnp.array([0.0]), jnp.array([1e20]), jnp.array([0.1]))


@pytest.mark.parametrize("ma", [39.948 * PROTON_MASS, ELECTRON_MASS, 63.5 * PROTON_MASS])
def test_neutral_operator_has_a_maxwellian_null_space_at_the_gas_temperature(ma):
    """For Ar+, electrons and Cu+ in Ar, the Fokker-Planck flux -nu_s v f + D grad f of the full-orbit SDE
    vanishes on a Maxwellian at T_n, so collisions with the gas relax any distribution to T_n."""
    from essos.dynamics import LorentzCollisionsDiffusion
    T_n = 0.05
    gas = BackgroundSpecies(1, jnp.array([39.948]), jnp.array([0.0]), jnp.array([2e22]), jnp.array([T_n]), cross_sections=["Ar"])
    particles = type("P", (), {"mass": ma, "charge": ELEMENTARY_CHARGE})()
    for speed in np.sqrt(T_n * ELEMENTARY_CHARGE / ma) * np.array([0.3, 1.0, 3.0]):
        v = jnp.array([0.6, -0.48, 0.64]) * speed
        sigma = LorentzCollisionsDiffusion(0.0, jnp.concatenate([jnp.zeros(3), v]), (None, particles, gas))[3:, 3:]
        nu_s = float(nu_s_ab(ma, ELEMENTARY_CHARGE, 0, speed, jnp.zeros(3), gas))
        flux = -nu_s * v + 0.5 * sigma @ sigma.T @ (ma * v / (T_n * ELEMENTARY_CHARGE))
        assert float(jnp.linalg.norm(flux)) < 1e-10 * nu_s * speed


@pytest.mark.parametrize("ma, qa", [(ELECTRON_MASS, -ELEMENTARY_CHARGE), (PROTON_MASS, ELEMENTARY_CHARGE),
                                    (39.948 * PROTON_MASS, ELEMENTARY_CHARGE), (4.0026 * PROTON_MASS, 2 * ELEMENTARY_CHARGE)])
def test_lorentz_charged_bath_matches_cartesian_maxwellian_coefficients(ma, qa):
    """The Lorentz SDE built from nu_D, nu_par and nu_s and essos.collisions.maxwellian_cartesian_coefficients
    describe one operator: D_par = v^2 nu_par / 2, D_perp = v^2 nu_D / 2, and the Ito drift
    -nu_s v + div D equals the Cartesian Ito drift, for the same speed-dependent Coulomb logarithms."""
    from essos.collisions import maxwellian_cartesian_coefficients
    from essos.dynamics import LorentzCollisionsDiffusion

    species = BackgroundSpecies(
        3, jnp.array([ELECTRON_MASS / PROTON_MASS, 1.0, 39.948]), jnp.array([-1.0, 1.0, 1.0]),
        jnp.array([1e20, 6e19, 4e19]), jnp.array([30.0, 20.0, 10.0]),
    )
    particles = type("P", (), {"mass": ma, "charge": qa})()
    pt = jnp.zeros(3)
    all_species = species.species_indeces

    def logs(s2):
        return jax.vmap(lambda b: coulomb_logarithm(ma, qa, b, jnp.sqrt(s2), pt, species))(all_species)

    def coefficients(v):
        return maxwellian_cartesian_coefficients(
            v, ma, qa, species.mass, species.charge, species.density, species.temperature, coulomb_logs=logs)

    def diffusion(v):
        sigma = LorentzCollisionsDiffusion(0.0, jnp.concatenate([pt, v]), (None, particles, species))[3:, 3:]
        return 0.5 * sigma @ sigma.T

    vt = np.sqrt(2 * 20.0 * ELEMENTARY_CHARGE / ma)
    direction = jnp.array([0.36, -0.48, 0.8])
    for factor in (0.3, 1.0, 2.5):
        v = factor * vt * direction
        speed = float(jnp.linalg.norm(v))
        coeff = coefficients(v)
        D = diffusion(v)
        np.testing.assert_allclose(D, coeff.diffusion, rtol=1e-12, atol=1e-12 * float(jnp.max(jnp.abs(D))))
        nu_s = sum(float(nu_s_ab(ma, qa, b, speed, pt, species)) for b in range(3))
        div_d = jnp.einsum("ijj->i", jax.jacfwd(diffusion)(v))
        np.testing.assert_allclose(-nu_s * v + div_d, coeff.ito_drift, rtol=1e-12,
                                   atol=1e-12 * float(jnp.max(jnp.abs(coeff.ito_drift))))
@pytest.mark.parametrize("density", [1e19, 1e20, 1e21])
def test_like_ion_coulomb_logarithm_is_finite_and_positive_down_to_rest(density):
    """Proton test particle in a proton and electron bath at 1 keV. In NRL eq. (c) the test speed enters the relative
    energy through T_a = m v^2/3; the one proton population screens once, at its bath temperature. At rest
    T_a = 0 and the logarithm is 23 - ln[2/T_b sqrt(n_b/T_b)], the v -> 0 limit of eq. (c), and it is approached
    continuously; D = v^2 nu_par / 2 tends to the positive constant gamma n G'(0)/v_tb with G'(0) = 2/(3 sqrt(pi))."""
    from essos.background_species import gamma_ab, nu_par_ab
    species = BackgroundSpecies(2, jnp.array([1.0, ELECTRON_MASS / PROTON_MASS]), jnp.array([1.0, -1.0]),
                                jnp.array([density, density]), jnp.array([1e3, 1e3]))
    point, n_cc = jnp.zeros(3), density * 1e-6
    v_tb = float(species.get_v_thermal(0, point))
    rest = 23 - np.log(2 / 1e3 * np.sqrt(n_cc / 1e3))
    ln = lambda v: float(coulomb_logarithm(PROTON_MASS, ELEMENTARY_CHARGE, 0, v, point, species))
    assert ln(0.0) == pytest.approx(rest, rel=1e-12) and rest > 0
    slope = jax.grad(lambda v: coulomb_logarithm(PROTON_MASS, ELEMENTARY_CHARGE, 0, v, point, species))
    assert float(slope(0.0)) == 0.0 and np.isfinite(float(slope(1e-6 * v_tb)))  # even in v
    for x in (1e-12, 1e-8, 1e-4):
        assert ln(x * v_tb) == pytest.approx(rest, rel=max(x * x, 1e-14))
    D0 = float(gamma_ab(PROTON_MASS, ELEMENTARY_CHARGE, 0, 0.0, point, species)) * density * 2 / (3 * np.sqrt(np.pi)) / v_tb
    for x in (1e-8, 1e-6, 1e-4):
        v = x * v_tb
        D = 0.5 * v * v * float(nu_par_ab(PROTON_MASS, ELEMENTARY_CHARGE, 0, v, point, species))
        assert D == pytest.approx(D0, rel=max(x * x, 1e-14)) and D > 0


def test_like_ion_logarithm_without_electrons_has_finite_derivatives_at_rest():
    """Protons in a proton bath with no electrons: Te stands for the test temperature, which is 0 at rest, yet the
    ion-ion logarithm does not use it there; value and forward and reverse derivatives are finite at v = 0."""
    species = BackgroundSpecies(1, jnp.array([1.0]), jnp.array([1.0]), jnp.array([1e20]), jnp.array([1e3]))
    f = lambda v: coulomb_logarithm(PROTON_MASS, ELEMENTARY_CHARGE, 0, v, jnp.zeros(3), species)
    assert float(f(0.0)) == pytest.approx(23 - np.log(2 / 1e3 * np.sqrt(1e14 / 1e3)), rel=1e-12)
    assert float(jax.grad(f)(0.0)) == 0.0 and float(jax.jvp(f, (0.0,), (1.0,))[1]) == 0.0


@pytest.mark.parametrize("mass, z, b, masses, charges, n, T", [
    (PROTON_MASS, 1, 0, [1.0, ELECTRON_MASS / PROTON_MASS], [1.0, -1.0], [1e20, 1e20], [1e3, 1e3]),
    (PROTON_MASS, 1, 0, [1.0, ELECTRON_MASS / PROTON_MASS], [1.0, -1.0], [1e20, 1e20], [1e3, 1e4]),
    (PROTON_MASS, 1, 0, [1.0, ELECTRON_MASS / PROTON_MASS], [1.0, -1.0], [1e20, 1e20], [1e4, 1e3]),
    (4.0015 * 1.66053906892e-27, 2, 0, [2.014, 3.016, ELECTRON_MASS / PROTON_MASS], [1.0, 1.0, -1.0],
     [5e19, 5e19, 1e20], [1e4, 1e4, 1e4])])
def test_ion_ion_logarithm_is_continuous_from_the_thermal_to_the_beam_form(mass, z, b, masses, charges, n, T):
    """NRL (2019) eq. (c) below the rms speed of b, eq. (d) above it less the mismatch of the two at the rms speed
    times (v_rms/v)^2, at T_i = T_e, T_e = 10 T_i and T_i = 10 T_e. Across v_rms (1 +- 1e-9) the logarithm changes by
    less than 1e-6; switching without the mismatch it jumped by 0.09 for protons on protons and 0.60 for alphas on
    deuterons."""
    species = BackgroundSpecies(len(masses), jnp.array(masses), jnp.array(charges), jnp.array(n), jnp.array(T))
    v_rms = np.sqrt(3 * T[b] * ELEMENTARY_CHARGE / (masses[b] * PROTON_MASS))
    ln = lambda u: float(coulomb_logarithm(mass, z * ELEMENTARY_CHARGE, b, u, jnp.zeros(3), species))
    assert abs(ln(v_rms * (1 + 1e-9)) - ln(v_rms * (1 - 1e-9))) < 1e-6
    grad = jax.grad(lambda u: coulomb_logarithm(mass, z * ELEMENTARY_CHARGE, b, u, jnp.zeros(3), species))
    assert all(np.isfinite(float(grad(x * v_rms))) for x in (0.0, 0.5, 1.0, 2.0, 100.0))


def test_electron_in_an_ion_bath_keeps_a_positive_logarithm_down_to_rest():
    """Electron test particle in a 1 keV proton bath at 1e20 m^-3 with no electron species. The electron temperature
    of NRL (2019) eq. (b) is that of the mean-square speed relative to the bath ions, m_e (v^2 + 3 T_b/m_b)/3; at rest
    T_b m_e/m_b = 0.545 eV, the lower limit of eq. (b), and ln Lambda = 23 - ln(n^1/2 T^-3/2) = 5.97. It was -inf at
    rest and negative below 0.005 v_te; at v_te it changes by 6e-5 relative. The kick from rest leaves zero speed."""
    from types import SimpleNamespace
    from essos.dynamics import _collision_velocity_kick
    ions = BackgroundSpecies(1, jnp.array([1.0]), jnp.array([1.0]), jnp.array([1e20]), jnp.array([1e3]))
    point, vte = jnp.zeros(3), np.sqrt(2e3 * ELEMENTARY_CHARGE / ELECTRON_MASS)
    ln = lambda v: coulomb_logarithm(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, v, point, ions)
    T_rest = 1e3 * ELECTRON_MASS / PROTON_MASS
    assert float(ln(0.0)) == pytest.approx(23 - np.log(1e7 * T_rest**-1.5), rel=1e-12)
    for x in (1e-6, 1e-3, 3e-3, 1e-2, 1.0):
        assert 5.9 < float(ln(x * vte)) < 15 and float(nu_D_ab(ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, x * vte, point, ions)) > 0
    assert float(ln(vte)) == pytest.approx(24 - np.log(1e7 / (2e3 / 3 + T_rest)), rel=1e-12)
    assert float(jax.grad(ln)(0.0)) == 0.0
    v, _, _ = _collision_velocity_kick(0.0, 0.5, point, SimpleNamespace(mass=ELECTRON_MASS, charge=-ELEMENTARY_CHARGE),
                                       ions, 1e-9, jnp.array([0.1, 0.2, 0.3, 0.4, 0.5]) * np.sqrt(1e-9))
    assert float(v) > 0


@pytest.mark.parametrize("z, mass", [(1, 1.0), (2, 3.9726)])
def test_like_ion_logarithm_at_equal_temperatures_screens_one_population(z, mass):
    """Like ions at T_a = T_b: NRL (2019) eq. (c) with the Debye length of one population, 23 - ln(Z^3 n^1/2 T^-3/2)
    with n in cm^-3 and T in eV (17.24 for protons at 1e20 m^-3 and 1 keV). Counting the population twice gives 0.35
    less."""
    T, n = 1e3, 1e20
    species = BackgroundSpecies(2, jnp.array([mass, ELECTRON_MASS / PROTON_MASS]), jnp.array([z, -z]),
                                jnp.array([n, z * n]), jnp.array([T, T]))
    v = np.sqrt(3 * T * ELEMENTARY_CHARGE / (mass * PROTON_MASS)) * (1 - 1e-12)  # T_a = T_b, thermal branch
    ln = float(coulomb_logarithm(mass * PROTON_MASS, z * ELEMENTARY_CHARGE, 0, v, jnp.zeros(3), species))
    assert ln == pytest.approx(23 - np.log(z**3 * np.sqrt(n * 1e-6) * T**-1.5), rel=1e-10)


# Relativistic reference for the non-relativistic rates: tests/relativistic_rates.py.
def _relativistic():
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    import relativistic_rates
    return relativistic_rates


def test_relativistic_kernel_annihilates_the_relative_velocity_and_the_bath_is_normalised():
    rel = _relativistic()
    rng = np.random.default_rng(1)
    p, q = rng.normal(size=(2, 3, 1))*.3
    p, q = p[:, None], q[:, None]
    gp, gq = np.sqrt(1 + np.sum(p**2)), np.sqrt(1 + np.sum(q**2))
    u, residual = rel.kernel(p, gp, q, gq)
    assert np.abs(residual).max() < 1e-14*np.abs(u).max()
    assert np.allclose(u, np.swapaxes(u, 0, 1))
    uzz, uxx, norm = rel.bath_kernel_averages(0.3, 0.02)
    assert norm == pytest.approx(1, abs=1e-10) and uzz > 0 and uxx > 0


@pytest.mark.parametrize("energy", [50., 100.])
def test_nonrelativistic_rates_match_the_relativistic_quadrature_at_100_eV(energy):
    """T/mc^2 = 2e-4 and 2E/mc^2 <= 4e-4: the relative corrections are a few times that, below 1e-3."""
    ratios = _relativistic().rates_over_essos(energy, 100.)
    assert ratios == pytest.approx((1., 1., 1.), abs=1e-3)


def test_relativistic_gap_scales_with_temperature_at_fixed_speed_over_thermal_speed():
    """At E = T the leading correction is proportional to T/mc^2: ten times the temperature, ten times the gap."""
    rel = _relativistic()
    low, high = (np.array(rel.rates_over_essos(T, T)) - 1 for T in (100., 1000.))
    assert np.all(low < 0) or np.all(np.abs(low) < 1e-3)  # sign of the 100 eV gaps is set by kinematics
    assert high/low == pytest.approx(10., rel=0.1)


def test_relativistic_signs_and_the_cold_ion_deflection_rate():
    """Electrons at or above the bath energy scatter less than the non-relativistic rates say (momentum p = gamma m v
    grows), and on cold ions the deflection rate is exactly 1/gamma^2 of the non-relativistic one."""
    rel = _relativistic()
    from essos.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, SPEED_OF_LIGHT
    mc2 = ELECTRON_MASS*SPEED_OF_LIGHT**2/ELEMENTARY_CHARGE
    for energy in (1e3, 1e4, 2e4):
        par, deflect, slow = rel.rates_over_essos(energy, 1e3)
        assert par < 1 and deflect < 1 and slow < 1
        assert rel.rates_over_essos(energy, 1e4, "ion")[1] == pytest.approx(1/(1 + energy/mc2)**2, rel=1e-6)
    assert rel.rates_over_essos(2e4, 1e4)[0] < rel.rates_over_essos(1e4, 1e4)[0] < 1  # grows with energy


def test_documented_error_table_matches_the_quadrature():
    import pathlib
    rel = _relativistic()
    text = (pathlib.Path(__file__).parents[1]/"docs/explanation/collisions.md").read_text()
    for row in rel.error_table():
        assert row in text


def test_constant_neutral_cross_section_and_invalid_tables():
    from essos._cross_sections import _neutral_tables
    from solvax import cubic_spline_evaluate

    sigma = 1.3e-20
    electron, ion, _, parent = _neutral_tables(1, [0], [sigma])
    assert not parent[0]
    for table in (electron, ion):
        samples = cubic_spline_evaluate(table, jnp.log(jnp.array([0.02, 1., 11.])))
        np.testing.assert_allclose(jnp.exp(samples), sigma, rtol=1e-12, atol=0.)
    for invalid in (-1., np.inf, np.nan):
        with pytest.raises(ValueError, match="finite and non-negative"):
            _neutral_tables(1, [0], [invalid])
    with pytest.raises(ValueError, match="positive"):
        _neutral_tables(1, [0], [([0., 1.], [sigma, sigma])])
