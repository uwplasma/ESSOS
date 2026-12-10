import math
import jax

# from build.lib.essos import coils
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax import jit, vmap
from functools import partial
from essos.dynamics import Tracing
from essos.fields import BiotSavart,BiotSavart_from_gamma
from essos.surfaces import BdotN_over_B, B_on_surface, B_contravariant_theta_phi_on_surface, iota_approx_on_surface, _surface_mean
from essos.coils import Curves, Coils
from essos.constants import mu_0
from essos.coil_perturbation import perturb_curves_systematic, perturb_curves_statistic





########################## NEAR-AXIS FIELD LOSSES ##########################
def near_axis_field_quantities(field_nearaxis):
    Raxis = field_nearaxis.R0
    Zaxis = field_nearaxis.Z0
    phi = field_nearaxis.phi
    Xaxis = Raxis*jnp.cos(phi)
    Yaxis = Raxis*jnp.sin(phi)
    points = jnp.array([Xaxis, Yaxis, Zaxis])
    B_nearaxis = field_nearaxis.B_axis.T
    gradB_nearaxis = field_nearaxis.grad_B_axis.T
    return points, B_nearaxis, gradB_nearaxis



def loss_B_difference_coils_near_axis(field, field_nearaxis):
    points, B_nearaxis, _ = near_axis_field_quantities(field_nearaxis)
    B_coils = vmap(field.B)(points.T)
    B_difference_loss = jnp.sum(jnp.abs(jnp.array(B_coils)-jnp.array(B_nearaxis)))
    return B_difference_loss

def loss_gradB_difference_coils_near_axis(field, field_nearaxis):
    points, _, gradB_nearaxis = near_axis_field_quantities(field_nearaxis)
    gradB_coils = vmap(field.dB_by_dX)(points.T)
    gradB_difference_loss = jnp.sum(jnp.abs(jnp.array(gradB_coils)-jnp.array(gradB_nearaxis)))
    return gradB_difference_loss

def loss_iota_near_axis(field_nearaxis,iota_target=0.41):
    return jnp.abs((field_nearaxis.iota - iota_target))

def loss_r0_near_axis(field_nearaxis, r0_target=1.0):
    return jnp.abs((field_nearaxis.R0[0] - r0_target))


##############################Particle confinement losses ##############################
def _guiding_centre(field, particles, states, half_step=0.0):
    """Guiding centre X = x - b x v / Omega, with Omega = q |B| / m, of full-orbit states (x, v).

    The Boris pusher stores x_n with v_{n-1/2}, which differ in phase by half a step: ``half_step`` = dt / 2 moves x back
    to x_{n-1/2}, where it is synchronous with v to second order (without it the guiding centre is off by
    rho Omega dt / 2, 7 mm at 20 steps per gyration, in a direction that turns with the gyrophase).
    """
    def one(state):
        x = state[:3] - half_step * state[3:]
        B = field.B_contravariant(x)
        return x - jnp.cross(B, state[3:]) * particles.mass / (particles.charge * jnp.dot(B, B))
    return vmap(vmap(one))(states)

def _orbit(field, particles, timestep=1.e-8, maxtime=1e-5, num_steps=300, trace_tolerance=1e-5,
           model='GuidingCenterAdaptative', boundary=None):
    """Trace and return xyz, the cylindrical radius and the offsets (R, Z) from the axis.

    A full-orbit model returns the guiding centres of its states: the gyration of the particle, a gyroradius
    (4.7 cm for 3.5 MeV alphas in 5.7 T) that depends on the gyrophase and the step, is not a drift.
    """
    states = Tracing(field=field, model=model, particles=particles, maxtime=maxtime, timestep=timestep,
                     times_to_trace=num_steps, atol=trace_tolerance, rtol=trace_tolerance,
                     boundary=boundary).trajectories
    xyz = states[:, :, :3]
    if model.startswith('FullOrbit'):
        half_step = 0.0
        if model == 'FullOrbit_Boris':  # Tracing shortens the step so that a whole number of steps fits between saves
            half_step = maxtime / (num_steps - 1) / max(1, math.ceil(maxtime / ((num_steps - 1) * timestep) - 1e-9)) / 2
        xyz = _guiding_centre(field, particles, states, half_step)
        # The Boris pusher reads the launch velocity as v_{-1/2}, which moves the guiding centre of the orbit off the
        # launch point by rho Omega dt / 2 (7 mm at 20 steps per gyration), in a gyrophase-dependent direction: that
        # offset is not a drift, and a distance to the axis would count it. The drift is the displacement from the start.
        xyz = xyz - xyz[:, :1] + particles.initial_xyz[:, None]
    fac_xy = jnp.sqrt(jnp.square(xyz[:, :, 0]) + jnp.square(xyz[:, :, 1]))
    return xyz, fac_xy, fac_xy - field.r_axis + 1.e-12, xyz[:, :, 2] - field.z_axis + 1.e-12

def _r_cross(dR, dZ):
    return jnp.sqrt(jnp.square(dR) + jnp.square(dZ))

def _mean_step(x):
    return jnp.average(jnp.diff(x, axis=1), axis=1)  # TODO: differentiate in time through diffrax

def loss_particle_radial_drift(field, particles, **trace):
    _, _, dR, dZ = _orbit(field, particles, **trace)
    return jnp.sum(jnp.square(_mean_step(_r_cross(dR, dZ))))

def loss_particle_radial_drift_fullorbit(field, particles, **trace):
    particles.to_full_orbit(field)
    return loss_particle_radial_drift(field, particles, **trace)

def _poloidal_angle(dR, dZ):
    """Angle about the axis point, unwrapped along each orbit: a step has no 2 pi jump where atan2 wraps, provided
    the orbit turns by less than pi between saved states."""
    return jnp.unwrap(jnp.arctan2(dZ, dR), axis=1)

def loss_particle_alpha_drift(field, particles, **trace):
    _, _, dR, dZ = _orbit(field, particles, **trace)
    return jnp.sum(jnp.square(_mean_step(_poloidal_angle(dR, dZ))))

def loss_particle_drift_angle(field, particles, **trace):
    """Largest angle, in units of pi/2, between a guiding centre's mean drift in the (R, Z) plane about the
    axis and the poloidal direction: 0 for a closed poloidal orbit turning either way, 1 for a purely radial
    drift. The mean radial step and the mean poloidal arc ``r dalpha`` are both lengths, so the value does not
    depend on units, and it is in [0, 1]. An orbit that neither drifts nor turns, such as a trapped orbit whose
    angle returns to its start, has both means near zero and no defined angle; an orbit with both exactly zero
    scores 0 with a zero gradient."""
    _, _, dR, dZ = _orbit(field, particles, **trace)
    r = _r_cross(dR, dZ)
    arc = jnp.absolute(jnp.average(0.5 * (r[:, 1:] + r[:, :-1]) * jnp.diff(_poloidal_angle(dR, dZ), axis=1), axis=1))
    drift = jnp.absolute(_mean_step(r))
    moving = drift + arc > 0  # atan2(0, 0) has no derivative
    angle = jnp.arctan2(jnp.where(moving, drift, 0.0), jnp.where(moving, arc, 1.0))
    return jnp.max(2. / jnp.pi * angle)

def loss_particle_rcross_final(field, particles, **trace):
    _, _, dR, dZ = _orbit(field, particles, **trace)
    return jnp.linalg.norm(jnp.average(_r_cross(dR, dZ), axis=1))

def loss_particle_Br(field, particles, **trace):
    xyz, fac_xy, dR, dZ = _orbit(field, particles, **trace)
    r_cross = _r_cross(dR, dZ)
    B = jax.vmap(jax.vmap(field.B_covariant))(xyz)
    B_r = (B[:, :, 0] * (dR * xyz[:, :, 0] / (r_cross * fac_xy + 1.e-12))
           + B[:, :, 1] * (dR * xyz[:, :, 1] / (r_cross * fac_xy + 1.e-12)) + B[:, :, 2] * (dZ / (r_cross + 1.e-12)))
    return jnp.sum(jnp.abs(B_r))

def alpha_loss_objective(loss_times, tmax=0.1, tau=0.1, target=0.02, eps=1 / 25000):
    """Alpha-loss objective of Landreman et al., Nucl. Fusion (2026), arXiv:2606.19523, Eqs. (8)-(9).

    A particle lost at ``t`` (``loss_times``: ``-1`` confined, ``NaN`` failed, both not lost) removes
    ``exp(-t / tau)`` of its birth energy; ``L(t)`` is the sum over all particles divided by their number.
    Returns ``-log10(t_M)`` if ``L`` reaches ``target`` at ``t_M <= tmax``, otherwise
    ``log10(L(tmax) + eps) - log10(tmax) - log10(target + eps)``; the two agree at ``L(tmax) = target``.
    Differentiable in ``loss_times`` only: loss times read off saved states carry no gradient with respect to
    the field, so this objective suits derivative-free optimization. A loss at ``t = 0`` gives ``inf``.
    """
    t = jnp.asarray(loss_times, dtype=float)
    t = jnp.sort(jnp.where((t >= 0) & (t <= tmax), t, jnp.inf))
    L = jnp.cumsum(jnp.where(jnp.isfinite(t), jnp.exp(-t / tau), 0.0)) / t.size
    t_M = t[jnp.argmax(L >= target)]
    return jnp.where(L[-1] >= target, -jnp.log10(jnp.where(L[-1] >= target, t_M, 1.0)),
                     jnp.log10(L[-1] + eps) - jnp.log10(tmax) - jnp.log10(target + eps))


def loss_particle_iota(field, particles, target_iota=0.41, **trace):
    xyz, fac_xy, dR, dZ = _orbit(field, particles, **trace)
    den = jnp.square(dR) + jnp.square(dZ) + 1.e-12
    B = jax.vmap(jax.vmap(field.B_covariant))(xyz)
    B_theta = (B[:, :, 0] * (-dZ * xyz[:, :, 0] / (fac_xy + 1.e-12) / den)
               + B[:, :, 1] * (-dZ * xyz[:, :, 1] / (fac_xy + 1.e-12) / den) + B[:, :, 2] * (dR / den))
    B_phi = B[:, :, 0] * (-xyz[:, :, 1] / (fac_xy**2 + 1.e-12)) + B[:, :, 1] * (xyz[:, :, 0] / (fac_xy**2 + 1.e-12))
    return jnp.sum(jnp.maximum(target_iota - B_theta / B_phi, 0.0))


###################  B ON SURAFCE LOSSES ##########################
@partial(jit, static_argnames=['npoints'])
def normB_axis(field, npoints=15):
    R_axis=field.r_axis
    phi_array = jnp.linspace(0, 2 * jnp.pi, npoints, endpoint=False)
    B_axis = vmap(lambda phi: field.AbsB(jnp.array([R_axis * jnp.cos(phi), R_axis * jnp.sin(phi), 0])))(phi_array)
    return B_axis

@partial(jit, static_argnames=['npoints', 'target_B'])
def loss_normB_axis_average(field,npoints=15, target_B=5.7):
    B_axis = normB_axis(field, npoints)
    return jnp.abs(jnp.average(B_axis)-target_B)


def loss_BdotN_sum(field,surface):
    return jnp.sum(jnp.abs(BdotN_over_B(surface, field)))
    # return jnp.mean(jnp.abs(BdotN_over_B(surface, field)))

def loss_BdotN_mean(field,surface):
    return jnp.mean(jnp.abs(BdotN_over_B(surface, field)))

def _sqrt_sum_positive(u):
    """sqrt(sum(max(u, 0))) with a zero (not NaN) gradient where the constraint is met."""
    total = jnp.sum(jnp.maximum(u, 0.0))
    return jnp.where(total > 0, jnp.sqrt(jnp.where(total > 0, total, 1.0)), 0.0)

def loss_BdotN_mean_squared(field, surface):
    """Mean squared normal field, with periodic endpoint quadrature."""
    return _surface_mean(surface, jnp.square(BdotN_over_B(surface, field)))


@partial(jit, static_argnames=['target_tol'])
def loss_BdotN_constraint(field,surface,target_tol=1.e-6):
    bdotn_over_b = BdotN_over_B(surface, field)
    return _sqrt_sum_positive(jnp.square(bdotn_over_b)-target_tol)


########################### QUASI-SYMMETRY LOSS ########################### gftd13@gmail.com

def quasi_symmetry_residual_on_surface(field, surface):
    r"""Dimensionless surface triple-product residual, shape ``(nphi, ntheta)``.

    The numerator is ``(n x grad|B|).grad(B.grad|B|)``. On a flux surface,
    replacing grad(psi) by its unit direction preserves the QS zero condition
    (Rodriguez, Paul & Bhattacharjee, JPP 88, 905880109, 2022, section 2.3).
    It does not select a helicity or prove QS when the supplied surface is not
    a flux surface, so this objective must accompany a normal-field constraint.

    Normalize by the major radius and RMS field, rather than an optimized
    local field gradient. This preserves field-amplitude and length scaling.
    The RMS field and surface must be nonzero.
    """
    points = surface.gamma.reshape(-1, 3)
    normals = surface.unitnormal.reshape(-1, 3)
    grad_magnitude = jax.vmap(field.dAbsB_by_dX)(points)
    grad_parallel_derivative = jax.vmap(jax.grad(
        lambda x: jnp.dot(field.B(x), field.dAbsB_by_dX(x))))(points)
    triple_product = jnp.sum(jnp.cross(normals, grad_magnitude)
                             * grad_parallel_derivative, axis=-1)

    field_squared = _surface_mean(surface, jnp.sum(B_on_surface(surface, field)**2, axis=-1))
    residual = surface.rc[0]**3 * triple_product / field_squared**1.5
    return residual.reshape(surface.gamma.shape[:-1])


def loss_quasi_symmetry(field, surface):
    """Mean squared normalized triple product, independent of grid-point count.

    This replaces the former sum of absolute residuals. Existing optimization
    weights for that objective need to be retuned.
    """
    residual = quasi_symmetry_residual_on_surface(field, surface)
    return _surface_mean(surface, residual**2)


def loss_quasi_symmetry_two_term(field, surface, helicity_m=1, helicity_n=0, *,
                                lambda_mpol=None, lambda_ntor=None):
    r"""Vacuum two-term QS loss for helicity ``(M, N) = (m, n*nfp)``.

    Reconstruct signed grad(psi) from the fitted straight-field-line angle.
    The helicity integers are static targets, not differentiation variables.
    ``field.B(xyz)`` and ``field.dAbsB_by_dX(xyz)`` must return Cartesian B
    and the Cartesian gradient of its magnitude. A flux-coordinate ``Vmec``
    field needs a Cartesian adapter before using this loss.
    This assumes a vacuum field with zero enclosed toroidal current (I=0),
    a regular flux surface, nonzero B^phi, and a positive fitted angle Jacobian.
    The fit does not enforce
    these conditions: accompany the loss with B.n and inspect its diagnostics.
    Use independent lambda cutoffs when the boundary basis is too small.
    """
    if helicity_m == 0 and helicity_n == 0:
        raise ValueError('The quasisymmetry helicity cannot be (0, 0)')
    fit = iota_approx_on_surface(surface, field, lambda_mpol=lambda_mpol,
                                 lambda_ntor=lambda_ntor, return_diagnostics=True)
    at = 1 + fit['lambda_theta']
    ap = fit['lambda_phi'] - fit['iota']
    et, ep = surface.gammadash_theta, surface.gammadash_phi
    gtt, gpp = jnp.sum(et*et, axis=-1), jnp.sum(ep*ep, axis=-1)
    gtp = jnp.sum(et*ep, axis=-1)
    det = gtt*gpp - gtp**2
    grad_alpha = ((gpp*at - gtp*ap)[..., None]*et
                  + (gtt*ap - gtp*at)[..., None]*ep) / det[..., None]
    b = B_on_surface(surface, field)
    bn = jnp.sum(b*surface.unitnormal, axis=-1)
    tangent_b = b - bn[..., None]*surface.unitnormal
    grad_psi = jnp.cross(grad_alpha, tangent_b) / jnp.sum(grad_alpha**2, axis=-1)[..., None]
    G = _surface_mean(surface, jnp.sum(b*ep, axis=-1))
    grad_b = jax.vmap(field.dAbsB_by_dX)(surface.gamma.reshape(-1, 3)).reshape(b.shape)
    M, N = helicity_m, helicity_n*surface.nfp
    residual = ((N - M*fit['iota'])*jnp.sum(jnp.cross(b, grad_b)*grad_psi, axis=-1)
                - M*G*jnp.sum(b*grad_b, axis=-1)) / jnp.linalg.norm(b, axis=-1)**3
    weight = jnp.linalg.norm(jnp.cross(et, ep), axis=-1) / jnp.linalg.norm(grad_psi, axis=-1)
    return _surface_mean(surface, weight*residual**2) / _surface_mean(surface, weight)


def loss_iota_approx(field, surface, iota_target, *, lambda_mpol=None, lambda_ntor=None):
    """
    Penalize the distance between the surface rotational transform and a target.
    iota is dimensionless, so no normalization is needed.
    """
    # Rotational transform from the straight-field-line fit on the surface.
    iota = iota_approx_on_surface(surface, field, lambda_mpol=lambda_mpol, lambda_ntor=lambda_ntor)

    # Quadratic penalty: smooth, with gradient -> 0 only at the target.
    return jnp.square(iota - iota_target)


def loss_poloidal_slope_min(field, surface, slope_min, B_phi_reference, phi_floor_fraction):
    """Penalize insufficient positive poloidal slope and small B^phi."""
    # Components are ordered (B^theta, B^phi).
    B_contra = B_contravariant_theta_phi_on_surface(surface, field)
    B_theta = B_contra[..., 0]
    B_phi = B_contra[..., 1]

    # For B^phi > 0, a positive value means B^theta / B^phi < slope_min.
    slope_deficit = jnp.maximum(slope_min * B_phi - B_theta, 0.0)

    # Penalize B^phi if it falls below the positive floor.
    B_phi_floor = phi_floor_fraction * B_phi_reference
    phi_deficit = jnp.maximum(B_phi_floor - B_phi, 0.0)

    # Normalize with a fixed scale, not the changing B^phi.
    return jnp.mean(
        jnp.square(slope_deficit / B_phi_reference)
        + jnp.square(phi_deficit / B_phi_reference)
    )

####################################### SURAFACE CONSTRAINTS ###########################################
def _average_over_phi(surface, values_by_phi):
    # Average of a per-section quantity over the toroidal angle phi. Shape of values_by_phi: (nphi,).
    if surface.close:
        # The endpoints are present, so the trapezoidal rule avoids counting the duplicated endpoint twice.
        if surface.nphi == 1:
            return values_by_phi[0]
        phi = surface.phi2d[:, 0]
        return jnp.trapezoid(values_by_phi, x=phi) / (phi[-1] - phi[0])

    # Without the endpoint, the uniform periodic trapezoidal rule reduces to the plain mean.
    return jnp.mean(values_by_phi)


@partial(jit, static_argnames=["target_major_radius"])
def loss_major_radius(surface, target_major_radius):
    # Penalize changes of the major radius R0 relative to a target.
    # R0 is the (m=0, n=0) Fourier coefficient of R, i.e. surface.rc[0].
    major_radius = surface.rc[0]
    relative_radius_change = ( major_radius - target_major_radius ) / target_major_radius
    return jnp.square(relative_radius_change)

@partial(jit, static_argnames=["target_area"])
def loss_cross_sectional_area_mean(surface, target_area):
    # Penalize the relative change of the phi-averaged cross-sectional area with respect to a target.
    # Only the mean is constrained: individual cross sections may grow or shrink.
    mean_area = _average_over_phi(surface, surface.area_section_by_phi())
    relative_area_change = ( mean_area - target_area ) / target_area
    return jnp.square(relative_area_change)


@partial(jit, static_argnames=["tolerance"])
def loss_cross_sectional_area_uniformity(surface, tolerance=0.05):
    # Penalize cross sections whose area departs from the phi-averaged area by more than a relative tolerance.
    # Controls the mirror ratio A_max/A_min; the overall size is left to loss_cross_sectional_area_mean.

    # Area of every poloidal cross section and its phi-average. Shapes: (nphi,) and scalar.
    area_by_phi = surface.area_section_by_phi()
    mean_area = _average_over_phi(surface, area_by_phi)

    # Relative deviation of every section from the mean, |A(phi)/<A> - 1|.
    relative_deviation = jnp.abs( area_by_phi / mean_area - 1.0 )

    # Only the part outside the tolerance band is penalized (squared hinge: zero inside, smooth outside).
    relative_excess = jnp.maximum( relative_deviation - tolerance, 0.0 )

    return _average_over_phi(surface, jnp.square(relative_excess))


@jit
def loss_surface_normal_displacement(surface, surface_gamma_reference, unitnormal_reference, length_scale):
    # Compute the displacement of the surface points from the reference surface along the reference normal direction,
    #  normalized by the length scale.
    rr_xyz = surface.gamma - surface_gamma_reference
    rr_dot_unitnormal = jnp.sum( rr_xyz * unitnormal_reference , axis=2 )
    rr_dot_unitnormal_normalized = rr_dot_unitnormal / length_scale

    return jnp.mean(jnp.square(rr_dot_unitnormal_normalized))

def loss_surface_poloidal_derivative( surface , qq_reference , alpha_qq ):
    # Compute the norm of the poloidal derivative of the surface (qq)
    # and penalize if it is below a certain fraction of a reference value (alpha_qq * qq_reference).
    # \(q_{\mathrm{ref}} = \min_{\phi,\theta} \left\| \frac{\partial\mathbf{c}_{\phi,\mathrm{init}}}{\partial\theta} \right\|.\)

    # Compute the norm of the poloidal derivative of the surface.
    qq = jnp.linalg.norm( surface.gammadash_theta , axis=2 )

    qq_minimum_allowed = alpha_qq * qq_reference
    qq_relative_deficit = jnp.maximum( qq_minimum_allowed - qq , 0.0 ) / qq_minimum_allowed

    return jnp.mean(jnp.square(qq_relative_deficit))

def loss_surface_curvature_section(surface, kappa_max):
    # Compute the curvature of the surface along a poloidal section (kappa_section)
    # and penalize if it exceeds a maximum value (kappa_max).
    kappa_section = surface.curvature_section_by_phi()
    kappa_relative_excess = jnp.maximum( kappa_section - kappa_max, 0.0 ) / kappa_max
    return jnp.mean(jnp.square(kappa_relative_excess))

def loss_surface_non_axisymmetric_amplitude(surface, A3D_min):
    # It calculates the amplitude of the non-axisymmetric modes (A3D)
    # and penalize if it did not reach a minimum.

    # Measure the combined amplitude of all toroidally varying modes.
    A3D = surface.non_axisymmetric_amplitude()
    # Penalize only the amount below the requested minimum.
    relative_deficit = jnp.maximum( A3D_min - A3D, 0.0) / A3D_min
    return jnp.square(relative_deficit)

###########################  B ON SURAFACE LOSSES FOR STOCHASTIC OPTIMIZATION ##########################
def copy_coils_from_field(field):
    return field.coils.copy()

@partial(jit, static_argnames=['sampler'])
def perturbed_field_from_field(field, key, sampler):
    coils = copy_coils_from_field(field)
    base_key = jax.random.key(key)
    split_keys = jax.random.split(base_key, 2)
    coils = perturb_curves_systematic(coils, sampler, key=split_keys[0])
    coils = perturb_curves_statistic(coils, sampler, key=split_keys[1])
    return BiotSavart(coils)


@partial(jit, static_argnames=['sampler'])
def loss_bdotn_stochastic(field, surface, sampler, keys):
    def perturbed_loss(key):
        perturbed_field = perturbed_field_from_field(field, key, sampler)
        bdotn_over_b = BdotN_over_B(surface, perturbed_field)
        return jnp.sum(jnp.abs(bdotn_over_b))

    return jnp.mean(jax.vmap(perturbed_loss)(keys))


@partial(jit, static_argnames=['sampler', 'target_tol'])
def constraint_bdotn_stochastic(field, surface, sampler, keys, target_tol=1.0e-6):
    def perturbed_square(key):
        perturbed_field = perturbed_field_from_field(field, key, sampler)
        return jnp.square(BdotN_over_B(surface, perturbed_field))

    expected_square = jnp.mean(jax.vmap(perturbed_square)(keys), axis=0)
    return _sqrt_sum_positive(expected_square - target_tol)


######################### COIL GEOMETRY LOSSES #################################

# Penalize if the coil is shorter or larger than the target.
@partial(jit, static_argnames=['max_coil_length'])
def loss_coil_length(coils, max_coil_length=0):
    """Two-sided target sum((L/L0 - 1)^2). L0 <= 0 disables it."""
    if max_coil_length <= 0:
        return jnp.zeros(())
    return jnp.sum(jnp.square(coils.length/max_coil_length - 1))

# Penalize only if the coil is longer than the target.
@partial(jit, static_argnames=["max_coil_length", "squared"])
def loss_coil_length_max(field, max_coil_length=0, *, squared=False):
    excess = jnp.maximum(0.0, field.coils.length - max_coil_length)
    return jnp.mean(excess**2 if squared else excess)


@partial(jit, static_argnames=['max_coil_curvature'])
def loss_coil_curvature(coils, max_coil_curvature=0):
    pointwise_curvature_loss = jnp.square(jnp.maximum(coils.curvature-max_coil_curvature, 0))
    return jnp.sum(jnp.mean(pointwise_curvature_loss*jnp.linalg.norm(coils.gamma_dash, axis=-1), axis=1))

def _n_base(coils):
    """Number of base coils: the others are their images under the nfp rotations and the stellarator flip."""
    return max(1, len(coils.gamma) // (getattr(coils, "nfp", 1) * (1 + getattr(coils, "stellsym", False))))

def _symmetry_pairs(coils):
    """Pairs (i, j != i) with i a base coil, and the factor that turns their sum into the sum over all pairs i < j.

    The coils are the images of the base coils under the nfp rotations and the stellarator flip, which act
    freely on the coils and preserve distances, so every pair term of a base coil repeats 2 nfp times."""
    n, n_base = len(coils.gamma), _n_base(coils)
    if 2 * n_base >= n:  # nfp (1 + stellsym) <= 2: (base, any) would be as many pairs as i < j, or more
        return jnp.triu_indices(n, k=1), 1.0
    i, j = np.repeat(np.arange(n_base), n), np.tile(np.arange(n), n_base)
    keep = i != j
    return (i[keep], j[keep]), 0.5 * n / n_base

# Adapter for optimization losses that use "field" as their dependency.
@partial(jit, static_argnames=["max_coil_curvature", "n_segments"])
def loss_coil_curvature_from_field(field, max_coil_curvature=0, *, n_segments=None):
    """Curvature penalty; Fourier coils can use independent curvature sampling."""
    geometry = field.coils
    if n_segments is not None:
        geometry = field.coils.curves.copy()
        geometry.n_segments = n_segments
    return jnp.mean(loss_coil_curvature(geometry, max_coil_curvature=max_coil_curvature))

def compute_candidates(coils, min_separation):
    centers = coils.curves.curves[:, :, 0]
    a_n = coils.curves.curves[:, :, 2 : 2*coils.order+1 : 2]
    b_n = coils.curves.curves[:, :, 1 : 2*coils.order : 2]
    radii = jnp.sum(jnp.linalg.norm(a_n, axis=1)+jnp.linalg.norm(b_n, axis=1), axis=1)

    i_vals, j_vals = jnp.triu_indices(len(coils), k=1)
    centers_dists = jnp.linalg.norm(centers[i_vals] - centers[j_vals], axis=1)
    mask = centers_dists <= min_separation + radii[i_vals] + radii[j_vals]

    return i_vals[mask], j_vals[mask]


def _map_blocks(fn, *blocks):
    """``fn`` over the leading axis of ``blocks``, 64 at a time and checkpointed, so reverse mode keeps no per-block residuals."""
    return jax.lax.map(jax.checkpoint(lambda xs: fn(*xs), prevent_cse=False), blocks, batch_size=64)


# Blockwise, memory-efficient coil separation loss
@partial(jit, static_argnames=["min_separation", "block_size"])
def loss_coil_separation(coils, min_separation, candidates=None, block_size=None):
    """
    Memory-efficient coil separation loss using blockwise vmap.
    Args:
        coils: Coils object
        min_separation: Minimum allowed separation
        candidates: Optional tuple of (i, j) coil index arrays
        block_size: Block size for memory efficiency. If None, uses full vmap (no chunking)
    Returns:
        Scalar loss (sum over all coil pairs)
    """
    weight = 1.0
    if candidates is None:
        candidates, weight = _symmetry_pairs(coils)

    def pair_loss(i, j):
        gamma_i = coils.gamma[i]
        gamma_dash_i = jnp.linalg.norm(coils.gamma_dash[i], axis=-1)
        gamma_j = coils.gamma[j]
        gamma_dash_j = jnp.linalg.norm(coils.gamma_dash[j], axis=-1)
        n_points = gamma_i.shape[0]

        # If block_size is None, use full vmap (no chunking)
        use_block_size = min(n_points, n_points if block_size is None else block_size)
        n_blocks = (n_points + use_block_size - 1) // use_block_size
        padded_points = n_blocks * use_block_size
        pad_width = padded_points - n_points

        gamma_j_blocks = jnp.pad(gamma_j, ((0, pad_width), (0, 0))).reshape(n_blocks, use_block_size, 3)
        gamma_dash_j_blocks = jnp.pad(gamma_dash_j, (0, pad_width)).reshape(n_blocks, use_block_size)
        valid_blocks = (jnp.arange(padded_points) < n_points).reshape(n_blocks, use_block_size)

        def block_sum(block_gamma_j, block_gamma_dash_j, block_valid):
            dists_block = jnp.linalg.norm(gamma_i[:, None, :] - block_gamma_j[None, :, :], axis=2)
            penalty_block = jnp.maximum(0, min_separation - dists_block)
            weighted_penalty = (
                jnp.square(penalty_block)
                * gamma_dash_i[:, None]
                * block_gamma_dash_j[None, :]
                * block_valid[None, :]
            )
            return jnp.sum(weighted_penalty)

        total = jnp.sum(_map_blocks(block_sum, gamma_j_blocks, gamma_dash_j_blocks, valid_blocks))
        norm = gamma_i.shape[0] * gamma_j.shape[0]
        return total / norm

    losses = _map_blocks(pair_loss, *candidates)
    return weight * jnp.sum(losses)

# Blockwise, memory-efficient coil-surface distance loss
@partial(jit, static_argnames=["min_distance", "block_size"])
def loss_coil_surface_distance(coils, surface, min_distance, block_size=None):
    """
    Memory-efficient coil-surface distance loss using blockwise vmap and symmetry reduction.
    Args:
        coils: Coils object
        surface: Surface object (with gamma, unitnormal)
        min_distance: Minimum allowed coil-surface distance
        block_size: Block size for memory efficiency. If None, uses full vmap (no chunking)
        nfp: Number of field periods
        stellsym: Whether stellarator symmetry is present
    Returns:
        Scalar loss (sum over all relevant coil-surface pairs)
    """
    n_coils = coils.gamma.shape[0]
    surface_points = surface.gamma.reshape(-1, 3)
    n_points_surface = surface_points.shape[0]

    # Only check unique coils for symmetry
    if coils.stellsym:
        n_unique_coils = n_coils // (2 * coils.nfp)
    else:
        n_unique_coils = n_coils // coils.nfp
    n_unique_coils = max(1, n_unique_coils)
    unique_coil_indices = jnp.arange(n_unique_coils)

    def single_coil_loss(idx):
        gamma_i = coils.gamma[idx]
        gamma_dash_i = coils.gamma_dash[idx]
        gamma_dash_norm = jnp.linalg.norm(gamma_dash_i, axis=1)

        # If block_size is None, use full vmap (no chunking)
        use_block_size = min(n_points_surface, n_points_surface if block_size is None else block_size)
        n_blocks = (n_points_surface + use_block_size - 1) // use_block_size
        padded_points = n_blocks * use_block_size
        pad_width = padded_points - n_points_surface

        surface_point_blocks = jnp.pad(surface_points, ((0, pad_width), (0, 0))).reshape(n_blocks, use_block_size, 3)
        valid_blocks = (jnp.arange(padded_points) < n_points_surface).reshape(n_blocks, use_block_size)

        def block_sum(block_surface_points, block_valid):
            dists_block = jnp.linalg.norm(gamma_i[:, None, :] - block_surface_points[None, :, :], axis=2)
            penalty_block = jnp.maximum(0, min_distance - dists_block)
            weighted_penalty = jnp.square(penalty_block) * gamma_dash_norm[:, None] * block_valid[None, :]
            return jnp.sum(weighted_penalty)

        total = jnp.sum(_map_blocks(block_sum, surface_point_blocks, valid_blocks))
        norm = gamma_i.shape[0] * n_points_surface
        return total / norm

    losses = _map_blocks(single_coil_loss, unique_coil_indices)
    return jnp.sum(losses)


def _polyline_pairs(kernel, reduce, neutral, gamma, candidates, block_size):
    """``reduce`` of ``kernel(p0, p1, q0, q1)`` over the segments of the closed polylines through gamma,
    for each candidate pair (i, j); the segments of j are taken ``block_size`` at a time."""
    ends = jnp.roll(gamma, -1, axis=1)
    n = gamma.shape[1]
    size = n if block_size is None else min(n, block_size)
    n_blocks = -(-n // size)
    blocks = lambda x: jnp.pad(x, ((0, n_blocks * size - n), (0, 0))).reshape(n_blocks, size, 3)
    valid = (jnp.arange(n_blocks * size) < n).reshape(n_blocks, size)

    def pair(i, j):
        p0, p1 = gamma[i][:, None], ends[i][:, None]
        block = lambda q0, q1, ok: reduce(jnp.where(ok, kernel(p0, p1, q0, q1), neutral))
        return reduce(_map_blocks(block, blocks(gamma[j]), blocks(ends[j]), valid))

    return _map_blocks(pair, *candidates)


def _dot(a, b):
    return jnp.sum(a * b, axis=-1)


def _segment_distance_squared(p0, p1, q0, q1):
    """Squared distance between the segments p0-p1 and q0-q1 (Ericson, Real-Time Collision Detection, 5.1.9)."""
    u, v, w = p1 - p0, q1 - q0, p0 - q0
    a, b, c, d, e = _dot(u, u), _dot(u, v), _dot(v, v), _dot(u, w), _dot(v, w)
    a_, c_ = jnp.where(a > 0, a, 1.0), jnp.where(c > 0, c, 1.0)
    den = a * c - b * b
    skew = den > 1e-14 * a * c  # else parallel: start from s = 0, or a point q0 = q1: closest s directly
    s = jnp.where(skew, jnp.clip((b * e - c * d) / jnp.where(skew, den, 1.0), 0, 1), jnp.where(c > 0, 0.0, jnp.clip(-d / a_, 0, 1)))
    t = (b * s + e) / c_
    s = jnp.where(t < 0, jnp.clip(-d / a_, 0, 1), jnp.where(t > 1, jnp.clip((b - d) / a_, 0, 1), s))
    t = jnp.clip(t, 0, 1)
    return _dot(*(2 * [w + s[..., None] * u - t[..., None] * v]))


def _segment_linking(p0, p1, q0, q1):
    """Gauss integral of segment k of p with segment l of q, for p0 the whole polyline p (axis 0): the solid angle
    of the difference quadrilateral a, b, c, d over 4 pi (Klenin and Langowski 2000), exact at any separation.
    Each triangle's half angle is the argument of its Van Oosterom-Strackee (1983) number den + i num; the
    quadrilateral's is the argument of their product, in (-pi, pi) for two skew segments."""
    a, b = q0 - p0, q1 - p0  # from vertex k to the ends of segment l; rolled along k, from vertex k + 1
    na, nb = jnp.linalg.norm(a, axis=-1), jnp.linalg.norm(b, axis=-1)
    d, c, nd, nc, ba_next = (jnp.roll(x, -1, axis=0) for x in (a, b, na, nb, _dot(a, b)))
    ac = _dot(a, c)
    num1, num2 = _dot(a, jnp.cross(b, c)), _dot(a, jnp.cross(c, d))
    den1 = na * nb * nc + _dot(a, b) * nc + ac * nb + _dot(b, c) * na
    den2 = na * nc * nd + ac * nd + _dot(a, d) * nc + ba_next * na
    return jnp.arctan2(num1 * den2 + num2 * den1, den1 * den2 - num1 * num2) / (2 * jnp.pi)


@partial(jit, static_argnames=["block_size"])
def coil_separation(coils, candidates=None, block_size=None):
    """Minimum distance between two coils, exact between the closed polylines through coils.gamma, so a
    crossing between quadrature points gives 0. Differentiable almost everywhere."""
    if candidates is None:
        candidates, _ = _symmetry_pairs(coils)
    d2 = jnp.min(_polyline_pairs(_segment_distance_squared, jnp.min, jnp.inf, coils.gamma, candidates, block_size))
    return jnp.where(d2 > 0, jnp.sqrt(jnp.where(d2 > 0, d2, 1.0)), 0.0)  # gradient 0, not NaN, where coils touch


# Sum over coil pairs of |linking number|, exact for the closed polylines through coils.gamma at any separation
# (the Gauss integral of each segment pair is a solid angle), rounded per pair; topological, so its gradient is zero.
@partial(jit, static_argnames=["block_size"])
def loss_linkingnumber(coils, candidates=None, block_size=None):
    weight = 1.0
    if candidates is None:
        candidates, weight = _symmetry_pairs(coils)
    links = _polyline_pairs(_segment_linking, jnp.sum, 0.0, jax.lax.stop_gradient(coils.gamma), candidates, block_size)
    return weight * jnp.sum(jnp.round(jnp.abs(links)))


@partial(jit, static_argnames=["block_size"])
def coil_force_density(coils, conductor_radius=None, block_size=None):
    """Lorentz force per unit length I t x B (N/m) on the base coils, shape (base coils, points, 3).

    B is the field of the other coils plus, if ``conductor_radius`` (m) is given, the self field of a circular
    conductor of that radius, regularized with delta = a^2 / sqrt(e) (Hurwitz, Landreman and Antonsen,
    arXiv:2310.09313). Every other coil carries a rotated or flipped copy of a base coil's force."""
    n_coils, n_base = coils.gamma.shape[0], _n_base(coils)
    others = jnp.array([[j for j in range(n_coils) if j != i] for i in range(n_base)], dtype=jnp.int32)
    def one(i):
        gamma, dash, current = coils.gamma[i], coils.gamma_dash[i], coils.currents[i]
        o = others[i]
        mutual = BiotSavart_from_gamma(coils.gamma[o], coils.gamma_dash[o], coils.gamma_dashdash[o], coils.currents[o])
        n = gamma.shape[0]
        size = n if block_size is None else min(n, block_size)
        n_blocks = -(-n // size)
        blocks = jnp.pad(gamma, ((0, n_blocks * size - n), (0, 0))).reshape(n_blocks, size, 3)
        B = _map_blocks(jax.vmap(mutual.B), blocks).reshape(-1, 3)[:n]
        if conductor_radius is not None:
            B = B + B_regularized_pure(gamma, dash, coils.gamma_dashdash[i], coils.curves.quadpoints, current,
                                       regularization_circ(conductor_radius))
        return jnp.cross(current * dash / jnp.linalg.norm(dash, axis=1)[:, None], B)

    return jax.vmap(one)(jnp.arange(n_base))


@partial(jit, static_argnames=["p", "threshold", "block_size"])
def loss_lorentz_force_coils(coils, p=1, threshold=0.5e6, block_size=None, conductor_radius=None):
    """Pointwise force penalty summed over all coils (units (N/m)^p)::

        J = (1/p) sum_i (1/L_i) int max(|dF_i/dl| - F_0, 0)^p dl_i

    with the force per unit length of :func:`coil_force_density`; ``threshold`` F_0 is in N/m and
    ``conductor_radius`` in m (required: the self-force depends logarithmically on it)."""
    if conductor_radius is None:
        raise ValueError("loss_lorentz_force_coils needs conductor_radius (the coil cross-section radius in m)")
    force = jnp.linalg.norm(coil_force_density(coils, conductor_radius, block_size), axis=-1)
    dl = jnp.linalg.norm(coils.gamma_dash[:_n_base(coils)], axis=-1)
    # Uniform quadrature on [0, 1): int f dl = mean(f |gamma'|), L = mean(|gamma'|).
    penalties = jnp.mean(jnp.maximum(force - threshold, 0) ** p * dl, axis=1) / jnp.mean(dl, axis=1) / p
    return coils.gamma.shape[0] / _n_base(coils) * jnp.sum(penalties)


@partial(jit, static_argnames=["block_size"])
def coil_net_force_torque(coils, block_size=None):
    """Net force (N) and net torque about the coil centroid (N m) on each base coil, each of shape (base coils, 3):
    the integrals of dF/dl and (x - x_c) x dF/dl along the coil. Only the other coils contribute because a coil's
    self force integrates to zero."""
    f = coil_force_density(coils, block_size=block_size)
    gamma, dl = coils.gamma[:f.shape[0]], jnp.linalg.norm(coils.gamma_dash[:f.shape[0]], axis=-1)[..., None]
    center = jnp.sum(gamma * dl, axis=1, keepdims=True) / jnp.sum(dl, axis=1, keepdims=True)
    return jnp.mean(f * dl, axis=1), jnp.mean(jnp.cross(gamma - center, f) * dl, axis=1)


@jit
def loss_arclength_variation(coils):
    """Sum over coils of the variance of ``|gamma'|`` along the coil (m^2).

    Uniform parametrization spaces the quadrature points evenly and gives zero variance."""
    return jnp.sum(jnp.var(jnp.linalg.norm(coils.gamma_dash, axis=-1), axis=1))


@partial(jit, static_argnames=["threshold"])
def loss_mean_squared_curvature(coils, threshold=0.0):
    """Sum over coils of max(<kappa^2> - threshold, 0)^2 / 2, with <kappa^2> = int kappa^2 dl / L (1/m^2) the mean
    squared curvature."""
    dl = jnp.linalg.norm(coils.gamma_dash, axis=-1)
    msc = jnp.mean(coils.curvature ** 2 * dl, axis=1) / jnp.mean(dl, axis=1)
    return 0.5 * jnp.sum(jnp.maximum(msc - threshold, 0) ** 2)


def coil_surface_distance(coils, surface):
    """Minimum distance (m) between the coil quadrature points and the surface points."""
    points = surface.gamma.reshape(-1, 3)
    d2 = jax.lax.map(lambda c: jnp.min(jnp.sum((c[:, None] - points[None]) ** 2, axis=-1)), coils.gamma)
    return jnp.sqrt(jnp.min(d2))


def B_regularized_singularity_term(rc_prime, rc_prime_prime, regularization):
    """The term in the regularized Biot-Savart law in which the near-singularity
    has been integrated analytically.

    regularization corresponds to delta * a * b for rectangular x-section, or to
    a²/√e for circular x-section.

    A prefactor of μ₀ I / (4π) is not included.

    The derivatives rc_prime, rc_prime_prime refer to an angle that goes up to
    2π, not up to 1.
    """
    norm_rc_prime = jnp.linalg.norm(rc_prime, axis=1)
    return jnp.cross(rc_prime, rc_prime_prime) * (0.5 * (-2 + jnp.log(64 * norm_rc_prime * norm_rc_prime / regularization)) / (norm_rc_prime**3))[:, None]


def B_regularized_pure(gamma, gammadash, gammadashdash, quadpoints, current, regularization):
    # The factors of 2π in the next few lines come from the fact that simsopt
    # uses a curve parameter that goes up to 1 rather than 2π.
    phi = quadpoints * 2 * jnp.pi
    rc = gamma
    rc_prime = gammadash / 2 / jnp.pi
    rc_prime_prime = gammadashdash / 4 / jnp.pi**2
    n_quad = phi.shape[0]
    dphi = 2 * jnp.pi / n_quad
    analytic_term = B_regularized_singularity_term(rc_prime, rc_prime_prime, regularization)
    dr = rc[:, None] - rc[None, :]
    first_term = jnp.cross(rc_prime[None, :], dr) / ((jnp.sum(dr * dr, axis=2) + regularization) ** 1.5)[:, :, None]
    cos_fac = 2 - 2 * jnp.cos(phi[None, :] - phi[:, None])
    denominator2 = cos_fac * jnp.sum(rc_prime * rc_prime, axis=1)[:, None] + regularization
    factor2 = 0.5 * cos_fac / denominator2**1.5
    second_term = jnp.cross(rc_prime_prime, rc_prime)[:, None, :] * factor2[:, :, None]
    integral_term = dphi * jnp.sum(first_term + second_term, 1)
    return current * mu_0 / (4 * jnp.pi) * (analytic_term + integral_term)



def regularization_circ(a):
    """Regularization for a circular conductor"""
    return a**2 / jnp.sqrt(jnp.e)


def regularization_rect(a, b):
    """Regularization for a rectangular conductor"""
    return a * b * rectangular_xsection_delta(a, b)

def rectangular_xsection_k(a, b):
    """Auxiliary function for field in rectangular conductor"""
    return (4 * b) / (3 * a) * jnp.arctan(a/b) + (4*a)/(3*b)*jnp.arctan(b/a)+ (b**2)/(6*a**2)*jnp.log(b/a) + (a**2)/(6*b**2)*jnp.log(a/b) -  (a**4 - 6*a**2*b**2 + b**4)/(6*a**2*b**2)*jnp.log(a/b+b/a)


def rectangular_xsection_delta(a, b):
    """Auxiliary function for field in rectangular conductor"""
    return jnp.exp(-25/6 + rectangular_xsection_k(a, b))


#def loss_BdotN_only_with_perturbation(x, vmec, dofs_curves, currents_scale, nfp,n_segments=60, stellsym=True, N_stells=10):
#    """
#    Compute the loss function for BdotN with a perturbation applied to the BdotN value.):
#    field=field_from_dofs(x,dofs_curves, currents_scale, nfp,n_segments, stellsym)
#    
#    bdotn_over_b = BdotN_over_B(vmec.surface, field)
#    
#    # Apply perturbation to the BdotN value
#    bdotn_over_b += perturbation
#    
#    bdotn_over_b_loss = jnp.sum(jnp.abs(bdotn_over_b))

#    return bdotn_over_b_loss



#######################  SURFACE GEOMETRY LOSSES ##########################


####################### COILS FOR A VMEC BOUNDARY ##########################
def _wout_axis(vmec, n=16):
    phi = jnp.linspace(0, 2 * jnp.pi / vmec.nfp, n, endpoint=False)
    return jnp.stack([0 * phi, 0 * phi, phi], axis=1)  # (s, theta, phi) on the magnetic axis


def currents_for_wout(coils, vmec):
    """``coils`` with their currents scaled so that the toroidal mean of ``|B|`` on the wout axis is the equilibrium's.
    The normal field on the boundary does not depend on this scale, the forces do (quadratically)."""
    from essos.coils import Coils
    axis = _wout_axis(vmec)
    B_axis = jnp.mean(vmap(vmec.AbsB)(axis))
    B_coils = jnp.mean(vmap(BiotSavart(coils).AbsB)(vmap(vmec.to_xyz)(axis)))
    return Coils(curves=coils.curves, currents=coils.dofs_currents_raw * B_axis / B_coils)


def coil_summary(coils, vmec, conductor_radius):
    """Figures of merit of ``coils`` for the boundary of ``vmec``: mean and max ``|B.n|/|B|`` on a 48 x 48 nfp grid of
    the boundary, the on-axis ``|B|``, and per base coil the length, maximum curvature, current, maximum force per unit
    length (circular conductor of radius ``conductor_radius``), net force and net torque, then the exact minimum
    coil-coil distance, the minimum coil-boundary distance and the linking number. SI units throughout."""
    from essos.surfaces import SurfaceRZFourier
    boundary = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=48, nphi=48 * vmec.nfp)
    bn = np.abs(np.asarray(BdotN_over_B(boundary, BiotSavart(coils))))
    n = len(coils.dofs_currents)  # the first n coils are the base coils
    force, torque = coil_net_force_torque(coils)
    return {"mean_abs_B_dot_n_over_B": float(bn.mean()), "max_abs_B_dot_n_over_B": float(bn.max()),
            "on_axis_B_T": float(jnp.mean(vmap(vmec.AbsB)(_wout_axis(vmec)))),
            "lengths_m": np.asarray(coils.length)[:n].tolist(),
            "max_curvatures_per_m": np.max(np.asarray(coils.curvature), axis=1)[:n].tolist(),
            "currents_A": np.asarray(coils.currents)[:n].tolist(),
            "max_forces_per_m": np.max(np.linalg.norm(coil_force_density(coils, conductor_radius), axis=-1),
                                       axis=1).tolist(),
            "net_forces_N": np.linalg.norm(force, axis=-1).tolist(),
            "net_torques_N_m": np.linalg.norm(torque, axis=-1).tolist(),
            "min_coil_coil_distance_m": float(coil_separation(coils)),
            "min_coil_boundary_distance_m": float(coil_surface_distance(coils, boundary)),
            "linking_number": int(round(float(loss_linkingnumber(coils))))}


def print_coil_summary(summary):
    """The figures of merit of :func:`coil_summary`, one per line."""
    s, M = summary, 1e6
    print(f"|B.n|/|B| on the boundary: mean {s['mean_abs_B_dot_n_over_B']:.2e}, max {s['max_abs_B_dot_n_over_B']:.2e}")
    print(f"coil lengths: {', '.join(f'{x:.2f}' for x in s['lengths_m'])} m")
    print(f"max curvature: {max(s['max_curvatures_per_m']):.3f} 1/m")
    print(f"coil-coil distance (exact): {s['min_coil_coil_distance_m']:.3f} m")
    print(f"coil-boundary distance: {s['min_coil_boundary_distance_m']:.3f} m")
    print(f"linking number: {s['linking_number']}")
    print(f"max force: {max(s['max_forces_per_m']) / M:.3f} MN/m, max net force {max(s['net_forces_N']) / M:.2f} MN, "
          f"max net torque {max(s['net_torques_N_m']) / M:.2f} MN m, currents up to "
          f"{max(map(abs, s['currents_A'])) / M:.2f} MA for on-axis |B| {s['on_axis_B_T']:.3g} T")


def optimize_coils_for_wout(wout, *, coils_per_half_period=4, order=5, segments=100, major_radius_m=None,
                            minor_radius_m=None, max_length_m=None, max_curvature_per_m=None,
                            min_coil_distance_m=None, min_surface_distance_m=None, max_force_per_m=None,
                            max_net_force_N=None, max_net_torque_N_m=None, conductor_radius_m=None,
                            length_weight=1.0, curvature_weight=1.0, coil_distance_weight=1.0,
                            surface_distance_weight=1.0, arclength_weight=0.0, force_weight=0.0,
                            net_force_weight=0.0, net_torque_weight=0.0, max_evaluations=200):
    """Coils that minimize the mean ``|B.n|/|B|`` on the boundary of a VMEC equilibrium: ``(coils, summary)``.

    ``wout`` is a wout file or a ``Vmec``. ``coils_per_half_period`` base coils of ``order`` Fourier modes and
    ``segments`` points start as circles of ``major_radius_m`` and ``minor_radius_m`` and are repeated by the field
    periods and stellarator symmetry; their currents are those of :func:`currents_for_wout`. Length above
    ``max_length_m``, curvature above ``max_curvature_per_m``, coil-coil distance below ``min_coil_distance_m``,
    coil-boundary distance below ``min_surface_distance_m``, the variance of the arclength element ``|gamma'|`` along
    each coil, the force per unit length above ``max_force_per_m`` (with the self force of a circular conductor of
    radius ``conductor_radius_m``) and the net force and torque on a coil above ``max_net_force_N`` and
    ``max_net_torque_N_m`` are penalized, each dimensionless and zero once met and weighted by its
    ``*_weight`` (0 turns it off); each penalty acts 5% inside its limit, since a quadratic penalty leaves a small
    violation. L-BFGS-B takes at most ``max_evaluations`` evaluations of the objective and its
    gradient. Unset sizes follow the major radius R and the on-axis field B of the equilibrium: minor radius R / 2,
    length 3 pi times the minor radius, curvature 5 / R, distances R / 10 and 3 R / 10, conductor radius R / 20, and
    with the magnetic pressure P = B^2 / (2 mu_0) force P R, net force P R^2 and net torque P R^3 / 10.

    ``summary`` holds ``inputs`` with every default resolved, ``evaluations`` and ``iterations``, the objective at the
    start and end (``loss_initial``, ``loss_final``, ``loss_terms_final``), the figures of merit of
    :func:`coil_summary` and ``history``: the terms at every iteration. Raises RuntimeError if the objective or the
    dofs become non-finite.
    """
    import os

    from scipy.optimize import minimize

    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import Vmec
    from essos.losses import custom_loss
    from essos.surfaces import SurfaceRZFourier

    vmec = Vmec(wout) if isinstance(wout, (str, os.PathLike)) else wout
    R = float(vmec.rmnc[-1, 0])
    B_axis = float(jnp.mean(vmap(vmec.AbsB)(_wout_axis(vmec))))
    minor = R / 2 if minor_radius_m is None else minor_radius_m
    length, curvature = (3 * np.pi * minor if max_length_m is None else max_length_m,
                         5 / R if max_curvature_per_m is None else max_curvature_per_m)
    d_coils, d_surface = (R / 10 if min_coil_distance_m is None else min_coil_distance_m,
                          0.3 * R if min_surface_distance_m is None else min_surface_distance_m)
    radius = R / 20 if conductor_radius_m is None else conductor_radius_m
    P = B_axis**2 / (2 * mu_0)
    force = P * R if max_force_per_m is None else max_force_per_m
    net_force = P * R**2 if max_net_force_N is None else max_net_force_N
    net_torque = P * R**3 / 10 if max_net_torque_N_m is None else max_net_torque_N_m
    major = R if major_radius_m is None else major_radius_m
    surface = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=30, nphi=30, range_torus="half period")
    torus = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=30, nphi=30 * vmec.nfp)
    curves = CreateEquallySpacedCurves(coils_per_half_period, order, major, minor, n_segments=segments,
                                       nfp=vmec.nfp, stellsym=True)

    # A quadratic penalty leaves a small violation at its optimum: each acts 5% inside its limit so the limit holds.
    lo, hi = 0.95, 1.05
    L0, k0, dc, ds, f0, F0, T0 = (lo * length, lo * curvature, hi * d_coils, hi * d_surface, lo * force, lo * net_force,
                                  lo * net_torque)

    def terms(field, surface, torus):
        c = field.coils
        mean = jnp.mean(c.length)
        on = lambda weight, term: weight * term() if weight else jnp.zeros(())  # skip the terms turned off
        out = [jnp.mean(jnp.abs(BdotN_over_B(surface, field))),
               on(length_weight, lambda: jnp.mean(jnp.maximum(0, c.length / L0 - 1) ** 2)),
               on(curvature_weight, lambda: loss_coil_curvature(c, k0) / (k0**2 * mean * len(c.length))),
               on(coil_distance_weight, lambda: loss_coil_separation(c, dc) / (dc * mean) ** 2),
               on(surface_distance_weight, lambda: loss_coil_surface_distance(c, torus, ds) / (ds**2 * mean)),
               on(arclength_weight, lambda: loss_arclength_variation(c) / (mean**2 * len(c.length))),
               *[jnp.zeros(())] * 3]
        if force_weight > 0:  # the forces need the physical currents
            f = jnp.linalg.norm(coil_force_density(currents_for_wout(c, vmec), radius), axis=-1) / f0
            dl = jnp.linalg.norm(c.gamma_dash[:f.shape[0]], axis=-1)
            out[-3] = force_weight * jnp.mean(jnp.mean(jnp.maximum(f - 1, 0) ** 2 * dl, axis=1) / jnp.mean(dl, axis=1))
        if net_force_weight > 0 or net_torque_weight > 0:
            F, T = coil_net_force_torque(currents_for_wout(c, vmec))
            hinge = lambda x, x0: jnp.mean(jnp.maximum(jnp.linalg.norm(x, axis=-1) / x0 - 1, 0) ** 2)
            out[-2], out[-1] = net_force_weight * hinge(F, F0), net_torque_weight * hinge(T, T0)
        return jnp.stack(out)

    loss = custom_loss(lambda field, surface, torus: jnp.sum(terms(field, surface, torus)), "field", surface=surface,
                       torus=torus)
    loss.dependencies = {"field": BiotSavart(Coils(curves=curves, currents=[1.0] * coils_per_half_period))}

    def total(x):
        t = terms(loss.dofs_to_pytree(x)["field"], surface, torus)
        return jnp.sum(t), t

    value_and_grad, last = jax.jit(jax.value_and_grad(total, has_aux=True)), {}

    def fun(x):  # the terms of the last evaluation are those of the accepted point when the callback runs
        (value, last["terms"]), grad = value_and_grad(jnp.asarray(x))
        return float(value), np.asarray(grad)

    fun(loss.starting_dofs)
    history = [np.asarray(last["terms"])]
    result = minimize(fun, loss.starting_dofs, jac=True, method="L-BFGS-B", options={"maxfun": max_evaluations},
                      callback=lambda x: history.append(np.asarray(last["terms"])))
    if not (np.isfinite(result.fun) and np.all(np.isfinite(result.x))):
        raise RuntimeError(f"coil optimization failed after {result.nfev} evaluations: loss {result.fun}, "
                           f"{result.message}")
    coils = currents_for_wout(loss.dofs_to_pytree(result.x)["field"].coils, vmec)
    history = np.asarray(history)
    names = ("normal field", "length", "curvature", "coil-coil distance", "coil-boundary distance",
             "arclength variation", "force", "net force", "net torque")
    return coils, {
        "inputs": {"coils_per_half_period": coils_per_half_period, "order": order, "segments": segments,
                   "major_radius_m": major, "minor_radius_m": minor, "max_length_m": length,
                   "max_curvature_per_m": curvature, "min_coil_distance_m": d_coils,
                   "min_surface_distance_m": d_surface, "max_force_per_m": force, "max_net_force_N": net_force,
                   "max_net_torque_N_m": net_torque, "conductor_radius_m": radius,
                   "length_weight": length_weight, "curvature_weight": curvature_weight,
                   "coil_distance_weight": coil_distance_weight, "surface_distance_weight": surface_distance_weight,
                   "arclength_weight": arclength_weight, "force_weight": force_weight,
                   "net_force_weight": net_force_weight, "net_torque_weight": net_torque_weight,
                   "max_evaluations": max_evaluations},
        "evaluations": int(result.nfev), "iterations": len(history) - 1, "loss_initial": float(history[0].sum()),
        "loss_final": float(result.fun), "loss_terms_final": dict(zip(names, history[-1].tolist())),
        **coil_summary(coils, vmec, radius), "history": history}
