"""Relativistic test-particle collision rates of an electron on a Maxwell-Juttner bath.

This is a reference for bounding the error of the non-relativistic rates in
``essos.background_species``; it is not part of the package. Momenta are in
units of m c, velocities in units of c, and the Coulomb logarithm is a common
factor that the ratios cancel.

Formulation. The Beliaev-Budker (relativistic Landau) collision operator in the
form of Braams and Karney, Phys. Rev. Lett. 59, 1817 (1987) and Phys. Fluids B 1,
1355 (1989) (see also Pike and Rose, Phys. Rev. E 89, 053107 (2014)) is
    C = div_p int d^3p' U(p, p') . (f_b(p') grad f - f grad' f_b(p')),
    U = gr^2/(g g') (gr^2 - 1)^(-3/2) [(gr^2 - 1) I - p p - p' p' + gr (p p' + p' p)],
with gr = g g' - p.p' the Lorentz factor of the relative motion. For a test
particle the diffusion tensor is D = Gamma int U f_b d^3p' and, for a
Maxwell-Juttner bath, U . (v - v') = 0 turns the friction into the exact
relativistic Einstein relation A = -D . v / T. The constant Gamma is fixed by
the non-relativistic limit U -> (u^2 I - u u)/u^3, where D = m^2 (e_a^2 e_b^2
ln(L)/(8 pi eps0^2 m^2)) int (u^2 I - u u)/u^3 f_b d^3v'.

Mapping to the ESSOS rates (p = gamma m v, p along z):
    nu_par = 2 D_zz / p^2        (ESSOS: D_par = p^2 nu_par / 2),
    nu_D   = 2 D_xx / p^2        (ESSOS: D_perp = p^2 nu_D / 2; the pitch-angle
                                  diffusion rate <dtheta^2>/dt),
    nu_s   = |A| / p = D_zz v / (T p)   (ESSOS: nu_s v = m D_vv v / T, the
                                  Einstein friction term of the operator, with D_par = p^2 nu_par/2).
The non-relativistic ESSOS rates are evaluated at the speed v of the particle.
"""
import numpy as np
from scipy.special import kve

C = 299792458.0


def bath_kernel_averages(beta, theta, n_r=320, n_mu=96, n_phi=24):
    """Averages of U_zz and U_xx over a Maxwell-Juttner bath, for a test particle of speed ``beta`` c along z.

    ``theta`` = T/(m c^2) of the bath. The integral is done on rays from the test
    momentum, p' = p + r n, where the 1/r singularity of U is cancelled by r^2 dr.
    """
    gamma = 1/np.sqrt(1 - beta**2)
    p = np.array([0., 0., gamma*beta])
    reach = np.sqrt((1 + 50*theta)**2 - 1)
    r, wr = np.polynomial.legendre.leggauss(n_r)
    r, wr = (r + 1)*(gamma*beta + reach)/2, wr*(gamma*beta + reach)/2
    mu, wmu = np.polynomial.legendre.leggauss(n_mu)
    phi = (np.arange(n_phi) + .5)*2*np.pi/n_phi
    R, MU, PHI = np.meshgrid(r, mu, phi, indexing="ij")
    W = wr[:, None, None]*wmu[None, :, None]*(2*np.pi/n_phi)*R**2
    s = np.sqrt(1 - MU**2)
    pp = np.stack([R*s*np.cos(PHI), R*s*np.sin(PHI), gamma*beta + R*MU])
    g1 = np.sqrt(1 + np.sum(pp**2, axis=0))
    norm = 4*np.pi*theta*kve(2, 1/theta)  # int exp(-(g - 1)/theta) d^3p
    f = np.exp(-(g1 - 1)/theta)/norm
    u, ud = kernel(p[:, None, None, None], gamma, pp, g1)
    return np.sum(W*f*u[2, 2]), np.sum(W*f*(u[0, 0] + u[1, 1])/2), np.sum(W*f)


def kernel(p, g, pp, g1):
    """Beliaev-Budker kernel U_ij(p, p') and its contraction with the velocity difference (zero in exact arithmetic)."""
    gr = g*g1 - np.sum(p*pp, axis=0)
    x = gr**2 - 1
    pref = gr**2/(g*g1)*x**-1.5
    shape = np.broadcast(p, pp).shape
    p, pp = np.broadcast_to(p, shape), np.broadcast_to(pp, shape)
    eye = np.eye(3).reshape(3, 3, *([1]*(len(shape) - 1)))
    u = pref*(x*eye - p[:, None]*p[None] - pp[:, None]*pp[None] + gr*(p[:, None]*pp[None] + pp[:, None]*p[None]))
    dv = p/g - pp/g1
    return u, np.einsum("ij...,j...->i...", u, dv)


def rates_over_essos(energy, bath_temperature, bath="electron"):
    """Relativistic over ESSOS ratios (nu_par, nu_D, nu_s) for an electron of kinetic energy ``energy`` [eV].

    The bath is Maxwell-Juttner electrons at ``bath_temperature`` [eV], or cold protons
    (at rest in the kernel, ESSOS evaluated at 1 eV, where erf(v/v_ti) - G = 1 to 1e-6),
    for which only nu_D is returned.
    ESSOS rates are divided by its Coulomb logarithm, so both sides have lnL = 1, and
    the relativistic ones are in units of g n/c^3, g = e^4/(4 pi eps0^2 m^2).
    """
    import jax.numpy as jnp
    from essos.background_species import BackgroundSpecies, coulomb_logarithm, nu_D_ab, nu_par_ab, nu_s_ab
    from essos.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, EPSILON_0, PROTON_MASS
    mc2 = ELECTRON_MASS*C**2/ELEMENTARY_CHARGE
    gamma = 1 + energy/mc2
    beta = np.sqrt(1 - 1/gamma**2)
    n = 1e19
    unit = ELEMENTARY_CHARGE**4/(4*np.pi*EPSILON_0**2*ELECTRON_MASS**2)*n/C**3
    mass, charge = (ELECTRON_MASS, -1.) if bath == "electron" else (PROTON_MASS, 1.)
    species = BackgroundSpecies(1, jnp.array([mass/PROTON_MASS]), jnp.array([charge]), jnp.array([n]), jnp.array([bath_temperature if bath == "electron" else 1.]))
    args = (ELECTRON_MASS, -ELEMENTARY_CHARGE, 0, beta*C, jnp.zeros(3), species)
    essos = [float(rate(*args))/float(coulomb_logarithm(*args))/unit for rate in (nu_par_ab, nu_D_ab, nu_s_ab)]
    if bath == "ion":
        p = np.array([[0.], [0.], [gamma*beta]]).reshape(3, 1, 1, 1)
        u, _ = kernel(p, gamma, np.zeros((3, 1, 1, 1)), 1.)
        return None, u[0, 0].item()/(gamma*beta)**2/essos[1], None
    uzz, uxx, _ = bath_kernel_averages(beta, bath_temperature/mc2)
    theta = bath_temperature/mc2
    return (uzz/(gamma*beta)**2/essos[0], uxx/(gamma*beta)**2/essos[1], uzz/(2*theta*gamma)/essos[2])


def error_table(energies=(1e3, 1e4, 2e4), temperatures=(1e3, 1e4, 2e4)):
    """Markdown rows: bath T, test energy, electron-bath ratios (nu_s, nu_D, nu_par), to three decimals."""
    rows = []
    for temperature in temperatures:
        for energy in energies:
            par, deflect, slow = rates_over_essos(energy, temperature)
            rows.append(f"| {temperature/1e3:g} | {energy/1e3:g} | {slow:.3f} | {deflect:.3f} | {par:.3f} |")
    return rows
