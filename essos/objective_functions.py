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
from essos.surfaces import BdotN_over_B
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

def loss_particle_alpha_drift(field, particles, **trace):
    _, _, dR, dZ = _orbit(field, particles, **trace)
    return jnp.sum(jnp.square(_mean_step(jnp.arctan2(dZ, dR))))

def loss_particle_gammac(field, particles, **trace):
    _, _, dR, dZ = _orbit(field, particles, **trace)
    return jnp.max(2. / jnp.pi * jnp.absolute(jnp.arctan2(_mean_step(_r_cross(dR, dZ)), _mean_step(jnp.arctan2(dZ, dR)))))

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


def loss_BdotN(field,surface):
    return jnp.sum(jnp.abs(BdotN_over_B(surface, field)))

def _sqrt_sum_positive(u):
    """sqrt(sum(max(u, 0))) with a zero (not NaN) gradient where the constraint is met."""
    total = jnp.sum(jnp.maximum(u, 0.0))
    return jnp.where(total > 0, jnp.sqrt(jnp.where(total > 0, total, 1.0)), 0.0)

@partial(jit, static_argnames=['target_tol'])
def loss_BdotN_constraint(field,surface,target_tol=1.e-6):
    bdotn_over_b = BdotN_over_B(surface, field)
    return _sqrt_sum_positive(jnp.square(bdotn_over_b)-target_tol)


###########################  B ON SURAFCE LOSSES FOR STOCHASTIC OPTIMIZATION ##########################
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

@partial(jit, static_argnames=['max_coil_length'])
def loss_coil_length(coils, max_coil_length=0):
    """Two-sided target sum((L/L0 - 1)^2), as in SIMSOPT; L0 <= 0 disables it."""
    if max_coil_length <= 0:
        return jnp.zeros(())
    return jnp.sum(jnp.square(coils.length/max_coil_length - 1))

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


#  Lorentz force loss: accepts Coils object, keyword args, JAX-friendly
@partial(jit, static_argnames=["p", "threshold", "block_size"])
def loss_lorentz_force_coils(coils, p=1, threshold=0.5e6, block_size=None, conductor_radius=None):
    """
    Loss function penalizing Lorentz force on coils using Landreman-Hurwitz method.

    Matches SIMSOPT's ``LpCurveForce``::

        J = (1/p) sum_i (1/L_i) int max(|dF_i/dl| - F_0, 0)^p dl_i

    so it is independent of the quadrature resolution. The self-force uses the
    regularized self field of a circular conductor of radius ``a``
    (``delta = a**2 / sqrt(e)``; Hurwitz, Landreman & Antonsen,
    arXiv:2310.09313).

    Args:
        coils: Coils object (with gamma, gamma_dash, gamma_dashdash, currents, quadpoints)
        p: Power for penalty (default 1)
        threshold: Force threshold F_0 in N/m (default 0.5e6)
        block_size: Block size for memory efficiency. If None, uses full vmap (no chunking)
        conductor_radius: Radius of the conductor cross-section in meters
            (required: the self-force depends logarithmically on it).
    Returns:
        Scalar loss (sum over all coils)
    """
    if conductor_radius is None:
        raise ValueError("loss_lorentz_force_coils needs conductor_radius (the coil cross-section radius in m)")
    n_coils = coils.gamma.shape[0]
    n_base = _n_base(coils)  # every other coil carries a copy of a base coil's force
    indices = jnp.arange(n_base)
    other_indices = jnp.array([
        [j for j in range(n_coils) if j != i]
        for i in range(n_base)
    ], dtype=jnp.int32)

    def single_coil_loss(idx):
        gamma_i = coils.gamma[idx]
        gamma_dash_i = coils.gamma_dash[idx]
        gamma_dashdash_i = coils.gamma_dashdash[idx]
        current_i = coils.currents[idx]
        quadpoints = coils.curves.quadpoints
        regularization = regularization_circ(conductor_radius)
        other_idx = other_indices[idx]
        gamma_others = coils.gamma[other_idx]
        gamma_dash_others = coils.gamma_dash[other_idx]
        gamma_dashdash_others = coils.gamma_dashdash[other_idx]
        currents_others = coils.currents[other_idx]
        biot_savart = BiotSavart_from_gamma(gamma_others, gamma_dash_others, gamma_dashdash_others, currents_others)
        n_points = gamma_i.shape[0]
        use_block_size = min(n_points, n_points if block_size is None else block_size)
        n_blocks = (n_points + use_block_size - 1) // use_block_size
        padded_points = n_blocks * use_block_size
        pad_width = padded_points - n_points

        gamma_i_blocks = jnp.pad(gamma_i, ((0, pad_width), (0, 0))).reshape(n_blocks, use_block_size, 3)
        valid_blocks = (jnp.arange(padded_points) < n_points).reshape(n_blocks, use_block_size)

        def block_field(block_gamma_i, block_valid):
            block_B = jax.vmap(biot_savart.B)(block_gamma_i)
            return block_B * block_valid[:, None]

        block_B_mutual = _map_blocks(block_field, gamma_i_blocks, valid_blocks).reshape(padded_points, 3)[:n_points]
        block_gammadash_norm = jnp.linalg.norm(gamma_dash_i, axis=1)
        block_tangent = gamma_dash_i / block_gammadash_norm[:, None]
        block_B_self = B_regularized_pure(
            gamma_i, gamma_dash_i, gamma_dashdash_i,
            quadpoints, current_i, regularization
        )
        block_force = jnp.cross(current_i * block_tangent, block_B_self + block_B_mutual)
        block_force_norm = jnp.linalg.norm(block_force, axis=1)
        # Uniform quadrature on [0, 1): int f dl = mean(f |gamma'|), L = mean(|gamma'|).
        integral = jnp.mean(jnp.maximum(block_force_norm - threshold, 0) ** p * block_gammadash_norm)
        return integral / jnp.mean(block_gammadash_norm) / p

    penalties = jax.vmap(single_coil_loss)(indices)
    return n_coils / n_base * jnp.sum(penalties)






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
def optimize_coils_for_wout(wout, *, coils_per_half_period=4, order=5, segments=100, major_radius_m=None,
                            minor_radius_m=None, max_length_m=None, max_curvature_per_m=None,
                            min_coil_distance_m=None, min_surface_distance_m=None, length_weight=1.0,
                            curvature_weight=1.0, coil_distance_weight=1.0, surface_distance_weight=1.0,
                            max_evaluations=200):
    """Coils that minimize the mean ``|B.n|/|B|`` on the boundary of a VMEC equilibrium: ``(coils, summary)``.

    ``wout`` is a wout file or a ``Vmec``. ``coils_per_half_period`` base coils of ``order`` Fourier modes and
    ``segments`` points start as circles of ``major_radius_m`` and
    ``minor_radius_m`` and are repeated by the field periods and stellarator symmetry. Length above
    ``max_length_m``, curvature above ``max_curvature_per_m``, coil-coil distance below ``min_coil_distance_m`` and
    coil-boundary distance below ``min_surface_distance_m`` are penalized, each dimensionless and zero once met and
    weighted by its ``*_weight`` (0 turns it off). L-BFGS-B takes at most ``max_evaluations`` evaluations of the
    objective and its gradient. The currents are then scaled so that the toroidal mean of ``|B|`` on the axis is that of
    the equilibrium. Unset sizes follow the major radius R of the boundary: minor radius R / 2, length 3 pi times
    the minor radius, curvature 5 / R, distances R / 10 and 3 R / 10.

    ``summary`` holds ``inputs`` with every default resolved, ``evaluations`` and ``iterations``, the objective at the
    start and end (``loss_initial``, ``loss_final``, ``loss_terms_final``: normal field, length, curvature, coil-coil
    and coil-boundary distance), ``mean_abs_B_dot_n_over_B`` and ``max_abs_B_dot_n_over_B`` on a 48 x 48 nfp grid of
    the boundary, ``on_axis_B_T``, per-coil ``lengths_m``, ``max_curvatures_per_m`` and ``currents_A``, the smallest
    ``min_coil_coil_distance_m`` and ``min_coil_boundary_distance_m``, and ``history``: the terms at every iteration.
    Raises RuntimeError if the objective or the dofs become non-finite.
    """
    import os

    from scipy.optimize import minimize
    from scipy.spatial.distance import cdist

    from essos.coils import Coils, CreateEquallySpacedCurves
    from essos.fields import Vmec
    from essos.losses import custom_loss
    from essos.surfaces import SurfaceRZFourier

    vmec = Vmec(wout) if isinstance(wout, (str, os.PathLike)) else wout
    R = float(vmec.rmnc[-1, 0])
    minor = R / 2 if minor_radius_m is None else minor_radius_m
    length, curvature = (3 * np.pi * minor if max_length_m is None else max_length_m,
                         5 / R if max_curvature_per_m is None else max_curvature_per_m)
    d_coils, d_surface = (R / 10 if min_coil_distance_m is None else min_coil_distance_m,
                          0.3 * R if min_surface_distance_m is None else min_surface_distance_m)
    major = R if major_radius_m is None else major_radius_m
    surface = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=30, nphi=30, range_torus="half period")
    torus = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=30, nphi=30 * vmec.nfp)
    curves = CreateEquallySpacedCurves(coils_per_half_period, order, major, minor, n_segments=segments,
                                       nfp=vmec.nfp, stellsym=True)

    def terms(field, surface, torus):
        c = field.coils
        mean = jnp.mean(c.length)
        return jnp.stack([jnp.mean(jnp.abs(BdotN_over_B(surface, field))),
                          length_weight * jnp.mean(jnp.maximum(0, c.length / length - 1) ** 2),
                          curvature_weight * loss_coil_curvature(c, curvature) / (curvature**2 * mean * len(c.length)),
                          coil_distance_weight * loss_coil_separation(c, d_coils) / (d_coils * mean) ** 2,
                          surface_distance_weight * loss_coil_surface_distance(c, torus, d_surface)
                          / (d_surface**2 * mean)])

    loss = custom_loss(lambda field, surface, torus: jnp.sum(terms(field, surface, torus)), "field", surface=surface,
                       torus=torus)
    loss.dependencies = {"field": BiotSavart(Coils(curves=curves, currents=[1.0] * coils_per_half_period))}
    each = jax.jit(lambda x: terms(loss.dofs_to_pytree(x)["field"], surface, torus))
    history = [np.asarray(each(loss.starting_dofs))]
    result = minimize(loss.value_and_grad, loss.starting_dofs, jac=True, method="L-BFGS-B",
                      options={"maxfun": max_evaluations}, callback=lambda x: history.append(np.asarray(each(x))))
    if not (np.isfinite(result.fun) and np.all(np.isfinite(result.x))):
        raise RuntimeError(f"coil optimization failed after {result.nfev} evaluations: loss {result.fun}, "
                           f"{result.message}")
    coils = loss.dofs_to_pytree(result.x)["field"].coils
    # The loss does not depend on the current scale: fix it by the toroidal mean of |B| on the wout axis (s = 0).
    phi = jnp.linspace(0, 2 * jnp.pi / vmec.nfp, 16, endpoint=False)
    axis = jnp.stack([0 * phi, 0 * phi, phi], axis=1)
    B_axis = float(jnp.mean(vmap(vmec.AbsB)(axis)))
    coils = Coils(curves=coils.curves, currents=coils.dofs_currents_raw * B_axis
                  / jnp.mean(vmap(BiotSavart(coils).AbsB)(vmap(vmec.to_xyz)(axis))))
    boundary = SurfaceRZFourier.from_vmec(vmec, s=1, ntheta=48, nphi=48 * vmec.nfp)
    bn = np.asarray(BdotN_over_B(boundary, BiotSavart(coils)))
    gamma, n = np.asarray(coils.gamma), len(coils.dofs_currents)  # the first n coils are the base coils
    pairs = [cdist(gamma[i], gamma[j]).min() for i in range(n) for j in range(len(gamma)) if j != i]
    history = np.asarray(history)
    names = ("normal field", "length", "curvature", "coil-coil distance", "coil-boundary distance")
    return coils, {
        "inputs": {"coils_per_half_period": coils_per_half_period, "order": order, "segments": segments,
                   "major_radius_m": major, "minor_radius_m": minor, "max_length_m": length,
                   "max_curvature_per_m": curvature, "min_coil_distance_m": d_coils,
                   "min_surface_distance_m": d_surface, "length_weight": length_weight,
                   "curvature_weight": curvature_weight, "coil_distance_weight": coil_distance_weight,
                   "surface_distance_weight": surface_distance_weight, "max_evaluations": max_evaluations},
        "evaluations": int(result.nfev), "iterations": len(history) - 1, "loss_initial": float(history[0].sum()),
        "loss_final": float(result.fun), "loss_terms_final": dict(zip(names, history[-1].tolist())),
        "mean_abs_B_dot_n_over_B": float(np.mean(np.abs(bn))), "max_abs_B_dot_n_over_B": float(np.max(np.abs(bn))),
        "on_axis_B_T": B_axis, "lengths_m": np.asarray(coils.length)[:n].tolist(),
        "max_curvatures_per_m": np.max(np.asarray(coils.curvature), axis=1)[:n].tolist(),
        "currents_A": np.asarray(coils.currents)[:n].tolist(),
        "min_coil_coil_distance_m": min(pairs, default=float("nan")),
        "min_coil_boundary_distance_m": float(cdist(gamma.reshape(-1, 3), np.asarray(boundary.gamma).reshape(-1, 3)).min()),
        "history": history}
