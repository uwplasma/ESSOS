"""An optional CUDA backend for coil-field orbits: one Pallas program per particle.

``Tracing(..., gpu_kernel=True)`` traces guiding centres (``GuidingCenterAdaptative``) and full orbits
(``FullOrbitAdaptative``) in a ``BiotSavart`` field with one persistent GPU program per orbit, which sums the coil
quadrature and takes Dormand-Prince 8(7) steps in registers. Without a CUDA device, with a Pallas lowering that
fails, or for any other trace (events, many saves, VMEC, an electric field) ``Tracing`` uses the slot pool.
"""
import sys
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

# Prince--Dormand (1981) 8(7) with the final FSAL derivative, and the Bogacki--Shampine (1990) continuous extension.
# Prince--Dormand (1981) 8(7), including the final FSAL derivative.
_A8 = (
    (1/18,),
    (1/48, 1/16),
    (1/32, 0., 3/32),
    (5/16, 0., -75/64, 75/64),
    (3/80, 0., 0., 3/16, 3/20),
    (29443841/614563906, 0., 0., 77736538/692538347, -28693883/1125000000, 23124283/1800000000),
    (16016141/946692911, 0., 0., 61564180/158732637, 22789713/633445777,
     545815736/2771057229, -180193667/1043307555),
    (39632708/573591083, 0., 0., -433636366/683701615, -421739975/2616292301,
     100302831/723423059, 790204164/839813087, 800635310/3783071287),
    (246121993/1340847787, 0., 0., -37695042795/15268766246, -309121744/1061227803,
     -12992083/490766935, 6005943493/2108947869, 393006217/1396673457, 123872331/1001029789),
    (-1028468189/846180014, 0., 0., 8478235783/508512852, 1311729495/1432422823,
     -10304129995/1701304382, -48777925059/3047939560, 15336726248/1032824649,
     -45442868181/3398467696, 3065993473/597172653),
    (185892177/718116043, 0., 0., -3185094517/667107341, -477755414/1098053517,
     -703635378/230739211, 5731566787/1027545527, 5232866602/850066563,
     -4093664535/808688257, 3962137247/1805957418, 65686358/487910083),
    (403863854/491063109, 0., 0., -5068492393/434740067, -411421997/543043805,
     652783627/914296604, 11173962825/925320556, -13158990841/6184727034,
     3936647629/1978049680, -160528059/685178525, 248638103/1413531060, 0.),
    (14005451/335480064, 0., 0., 0., 0., -59238493/1068277825, 181606767/758867731,
     561292985/797845732, -1041891430/1371343529, 760417239/1151165299,
     118820643/751138087, -528747749/2220607170, 1/4),
)
_ERROR8 = (14005451/335480064 - 13451932/455176623, 0., 0., 0., 0.,
           -59238493/1068277825 + 808719846/976000145,
           181606767/758867731 - 1757004468/5645159321,
           561292985/797845732 - 656045339/265891186,
           -1041891430/1371343529 + 3867574721/1518517206,
           760417239/1151165299 - 465885868/322736535,
           118820643/751138087 - 53011238/667516719, -528747749/2220607170 - 2/45, 1/4, 0.)
# Bogacki--Shampine (1990) continuous extension, in descending powers, followed
# by an overall factor s. These mathematical coefficients match Dopri8.
_DENSE8 = (
    (-6.3448349392860401388, 22.1396504998094068976, -30.0610568289666450593,
     19.9990069333683970610, -6.6910181737837595697, 1.),
    (0., 0., 0., 0., 0., 0.),
    (0., 0., 0., 0., 0., 0.),
    (0., 0., 0., 0., 0., 0.),
    (0., 0., 0., 0., 0., 0.),
    (-39.6107919852202505218, 116.4422149550342161651, -121.4999627731334642623,
     52.2273532792945524050, -7.6142658045872677172, 0.),
    (20.3761213808791436958, -67.1451318825957197185, 83.1721004639847717481,
     -46.8919164181093621583, 10.7281392630428866124, 0.),
    (7.3347098826795362023, -16.5672243527496524646, 9.5724507555993664382,
     -.1890893225010595467, .5526637063753648783, 0.),
    (32.8801774352459155182, -89.9916014847245016028, 87.8406057677205645007,
     -35.7075975946222072821, 4.2186562625665153803, 0.),
    (-10.1588990526426760954, 22.6237489648532849093, -17.4152107770762969005,
     6.2736448083240352160, -.6627209125361597559, 0.),
    (-12.5401268098782561200, 32.2362340167355370113, -28.5903289514790976966,
     10.3160881272450748458, -1.2636789001135462218, 0.),
    (29.5553001484516038033, -82.1020315488359848644, 81.6630950584341412934,
     -34.7650769866611817349, 5.4106037898590422230, 0.),
    (-41.7923486424390588923, 116.2662185791119533462, -114.9375291377009418170,
     47.7457971078225540396, -7.0321379067945741781, 0.),
    (20.3006925822100825485, -53.9020777466385396792, 50.2558364226176017553,
     -19.0082099341608028453, 2.3537586759714983486, 0.),
)


def _select_one(value, index, axis):
    """Bit-preserving scalar/slice selection on a kernel-local array."""
    shape = [1]*value.ndim
    shape[axis] = value.shape[axis]
    mask = jnp.arange(value.shape[axis]).reshape(shape) == index
    dtype = {8: jnp.uint64, 4: jnp.uint32, 2: jnp.uint16, 1: jnp.uint8}[value.dtype.itemsize]
    bits = jax.lax.bitcast_convert_type(value, dtype)
    selected = jnp.max(jnp.where(mask, bits, jnp.zeros_like(bits)), axis=axis, keepdims=True)
    return jax.lax.bitcast_convert_type(selected, value.dtype)


def _kernel_is_finite(value):
    """Exact IEEE finite test using primitives supported by older Pallas.

    JAX 0.7.2's Triton backend cannot lower lax.is_finite. Inspecting the
    exponent preserves NaN/infinity rejection without changing the RHS guard.
    Integer bit operations also avoid assumptions about fast float comparisons.
    """
    if value.dtype == jnp.float64:
        unsigned, exponent = jnp.uint64, 0x7ff0000000000000
    elif value.dtype == jnp.float32:
        unsigned, exponent = jnp.uint32, 0x7f800000
    else:
        raise TypeError("The fused trial finite guard supports float32/float64")
    bits = jax.lax.bitcast_convert_type(value, unsigned)
    mask = jnp.asarray(exponent, dtype=unsigned)
    return jax.lax.bitwise_and(bits, mask) != mask


def _cross(a,b):
    return a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]

def _dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def _pack(values):
    result = jnp.zeros((len(values),),values[0].dtype)
    index = jnp.arange(len(values))
    for i,value in enumerate(values):
        result = jnp.where(index==i,value,result)
    return result

def _coil_geometry(field):
    gamma,tangent,current = field.coils.gamma,field.coils.gamma_dash,field.coils.currents
    nc,nq,_ = gamma.shape
    pc,pq = (1<<(size-1).bit_length() for size in (nc,nq))
    weight = current*1e-7
    arrays = tuple(jnp.pad(value[:,:,i].T,((0,pq-nq),(0,pc-nc))).reshape(-1)
        for value in (gamma,tangent*weight[:,None,None]) for i in range(3))
    return arrays,nc,nq

def _coil_field_values(refs,point,nc,nq,jacobian):
    gamma,tangent = tuple(ref[...] for ref in refs[:3]),tuple(ref[...] for ref in refs[3:6])
    pc = 1<<(nc-1).bit_length()
    index = jnp.arange(gamma[0].size)
    mask = (index//pc<nq)&(index%pc<nc)
    r = tuple(point[i]-gamma[i] for i in range(3))
    radius2 = jnp.where(mask,_dot(r,r),1.)
    inverse3 = 1./jnp.sqrt(radius2)**3
    contribution = tuple(jnp.where(mask,value*inverse3,0.) for value in _cross(tangent,r))
    mean = lambda value:jnp.sum(value)/nq
    B = tuple(mean(value) for value in contribution)
    if not jacobian:
        return B,None
    tx,ty,tz = (mean(jnp.where(mask,value*inverse3,0.)) for value in tangent)
    zero = jnp.asarray(0.,point[0].dtype)
    skew = ((zero,-tz,ty),(tz,zero,-tx),(-ty,tx,zero))
    J = tuple(tuple(skew[i][j]-3*mean(contribution[i]*r[j]/radius2)
                    for j in range(3)) for i in range(3))
    return B,J

def _coil_rhs_values(refs,y,nc,nq,model,energy,mass,charge):
    scalar = lambda i:_select_one(y,i,0).reshape(())
    point = tuple(scalar(i) for i in range(3))
    B,J = _coil_field_values(refs,point,nc,nq,model=='gc')
    if model=='lorentz':
        velocity = tuple(scalar(i) for i in range(3,6))
        force = _cross(velocity,B)
        return _pack((*velocity,*(charge/mass*value for value in force),
                          jnp.asarray(0.,y.dtype),jnp.asarray(0.,y.dtype)))
    magnitude = jnp.sqrt(_dot(B,B))
    grad = tuple(sum(J[i][j]*B[i]/magnitude for i in range(3)) for j in range(3))
    curl = (J[2][1]-J[1][2],J[0][2]-J[2][0],J[1][0]-J[0][1])
    bg = _cross(B,grad)
    curl_b = tuple(curl[i]/magnitude+bg[i]/magnitude**2 for i in range(3))
    bx = _cross(B,curl_b)
    curvature = tuple(-value/magnitude for value in bx)
    vpar = scalar(3)
    moment = (energy-mass*vpar**2/2)/magnitude
    star = tuple(B[i]+vpar*mass/charge*curl_b[i] for i in range(3))
    force = tuple(moment*grad[i]+mass*vpar**2*curvature[i] for i in range(3))
    denominator = _dot(B,star)
    perpendicular = _cross(B,force)
    velocity = tuple(vpar*B[i]/magnitude+perpendicular[i]/denominator/charge for i in range(3))
    acceleration = -_dot(star,force)/denominator*magnitude/mass
    return _pack((*velocity,acceleration))



# Status of a kernel orbit: 0 running, 1 event, 2 step budget spent, 3 step too small, 4 non-finite.
FAILED = 2
_PADDED = {"gc": 4, "lorentz": 8}
MAX_SAVES = 256  # each program writes its saves from registers
_INTERPRET = False  # run the kernels through the Pallas interpreter (tests on CPU)


def _coil_solver(field, mass, charge, energy, times, dt0, rtol, atol, max_steps, *, model, event=None):
    """``solve(y0) -> (saves, end time, end state, status)`` of one orbit; ``jit(vmap(solve))`` for a batch.

    ``y0`` is (x, y, z, vpar) or (x, y, z, vx, vy, vz) in float64. ``event(y)`` is an optional level function: the orbit
    ends at its first sign change, found by bisection on the dense output. A step with a non-finite state, error or
    level is rejected, and an orbit that cannot take a step is reported as non-finite: never as an event.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plt
    arrays, nc, nq = _coil_geometry(field)
    size = _PADDED[model]
    speed = float(np.sqrt(2 * energy / mass))
    times = np.asarray(times, dtype=np.float64)
    tmax, nsave, stages = float(times[-1]), len(times), 14
    bank_size = 16
    matrix = np.zeros((bank_size, bank_size))
    for i, row in enumerate(_A8, 1):
        matrix[i, :len(row)] = row
    dense_matrix = np.zeros((len(_DENSE8[0]), bank_size))
    dense_matrix[:, :stages] = np.asarray(_DENSE8).T
    error_weights = jnp.asarray(tuple(_ERROR8) + (0.,) * (bank_size - len(_ERROR8)))
    scalars = jnp.asarray([0., dt0, tmax, 8 * np.finfo(np.float64).eps * tmax, speed, rtol + atol], jnp.float64)
    inputs = (*arrays, jnp.asarray(matrix), error_weights, jnp.asarray(dense_matrix), jnp.asarray(times), scalars)
    scalar = lambda y, i: _select_one(y, i, 0).reshape(())

    def solve(y0):
        def kernel(yref, *refs):
            (*field_refs, aref, eref, dref, tsref, paramsref, ysout, tsout, yout, tout, statusout) = refs
            point = yref[...]
            zero, initial_h, final_t, roundoff, particle_speed, budget = (paramsref[i] for i in range(6))
            evaluate = lambda y: _coil_rhs_values(field_refs, y, nc, nq, model, energy, mass, charge)
            level = (lambda y: scalar(y, 0) * 0 + 1.) if event is None else event

            def finite(value):
                return jnp.min(_kernel_is_finite(value).astype(jnp.int32)) > 0

            def save_loop(condition, write, index):
                # JAX 0.6 cannot discharge Pallas ref reads in while conditions.
                def advance(carry):
                    index = write(carry[0])
                    return index, condition(index)
                return jax.lax.while_loop(lambda c: c[1], advance, (index, condition(index)))[0]

            def dense(y, bank, fraction):
                weights = jnp.zeros((bank_size,), point.dtype)
                for power in range(dense_matrix.shape[0]):
                    weights = weights * fraction + dref[power, :]
                value = y + jnp.sum((weights * fraction)[:, None] * bank, axis=0)
                return jnp.where(fraction == 0, y, value)

            def clear(i, _):
                ysout[i, :] = jnp.full((size,), jnp.inf, point.dtype)
                tsout[i] = tsref[0] + jnp.inf
                return ()

            jax.lax.fori_loop(0, nsave, clear, ())
            initial_level = level(point)
            status = jnp.where(finite(point) & _kernel_is_finite(initial_level),
                               jnp.where(initial_level == 0, 1, 0), 4).astype(jnp.int32)

            def initial_save(i):
                ysout[i, :] = point
                tsout[i] = zero
                return i + 1

            index = save_loop(lambda i: (status == 0) & (i < nsave) & (tsref[jnp.minimum(i, nsave - 1)] == 0),
                              initial_save, jnp.asarray(0, jnp.int32))
            indexbank = jnp.arange(bank_size)[:, None]
            # Time, state, FSAL derivative, proposed step, level, status, next save, trials.
            initial = (zero, point, jnp.zeros_like(point), initial_h, initial_level, status, index,
                       jnp.asarray(0, jnp.int32))

            def advance(carry):
                t, y, f0, next_h, old_value, status, index, trials = carry
                remaining = final_t - t
                h = jnp.minimum(next_h, remaining)
                h = jnp.where(remaining - h <= roundoff, remaining, h)
                end_t = jnp.where(h == remaining, final_t, t + h)
                bank = jnp.where(indexbank == 0, h * f0[None, :], jnp.zeros((bank_size, size), point.dtype))

                def stage(i, stage_carry):
                    bank, _, first = stage_carry
                    yi = y + jnp.sum(aref[i, :][:, None] * bank, axis=0)
                    fi = evaluate(yi)
                    return jnp.where(indexbank == i, h * fi[None, :], bank), fi, jnp.where(i == 0, fi, first)

                bank, f1, f0 = jax.lax.fori_loop((trials != 0).astype(jnp.int32), np.int32(stages), stage,
                                                 (bank, f0, f0))
                endpoint = y + jnp.sum(aref[stages - 1, :][:, None] * bank, axis=0)
                embedded = jnp.sum(eref[...][:, None] * bank, axis=0)
                position = jnp.sqrt(sum(scalar(embedded, i) ** 2 for i in range(3)))
                velocity = (jnp.abs(scalar(embedded, 3)) if model == "gc"
                            else jnp.sqrt(sum(scalar(embedded, i) ** 2 for i in range(3, 6)))) / particle_speed
                error = jnp.maximum(position, velocity) / budget
                new_value = level(endpoint)
                valid = (finite(endpoint) & finite(bank) & finite(f1) & finite(embedded) &
                         _kernel_is_finite(error) & _kernel_is_finite(new_value))
                accept = valid & (error <= 1) & (end_t > t)
                crossing = accept & (((old_value > 0) != (new_value > 0)) | (new_value == 0))
                factor = jnp.where(valid, jnp.clip(.9 * jnp.maximum(error, 1e-16) ** (-1 / 8), .2, 5.), .2)
                proposed = h * jnp.where(accept, factor, jnp.minimum(factor, .9))
                stuck = (end_t <= t) | (~accept & ((h <= 0) | (t + proposed <= t)))
                new_status = jnp.where(stuck, jnp.where(valid, 3, 4), 0).astype(jnp.int32)

                def bisect(root_carry):
                    lo, hi, i, valid_root = root_carry
                    mid = (lo + hi) / 2
                    value = level(dense(y, bank, mid))
                    same = (value > 0) == (old_value > 0)
                    return (jnp.where(same, mid, lo), jnp.where(same, hi, mid), i + 1,
                            valid_root & _kernel_is_finite(value))

                lo, hi, _, valid_root = jax.lax.while_loop(
                    lambda c: crossing & c[3] & (c[2] < 52), bisect,
                    (zero, zero + 1., jnp.asarray(0, jnp.int32), jnp.asarray(True)))
                fraction = (lo + hi) / 2
                stop_t = jnp.where(crossing, t + fraction * h, end_t)
                stop_y = jax.lax.cond(crossing, lambda _: dense(y, bank, fraction), lambda _: endpoint, None)
                # A non-finite interpolant rejects the crossing and retries from the previous state with .2 h.
                root_invalid = crossing & ~valid_root
                accept = accept & ~root_invalid
                proposed = jnp.where(root_invalid, .2 * h, proposed)
                root_stuck = (h <= 0) | (t + proposed <= t)
                new_status = jnp.where(crossing & valid_root, 1,
                                       jnp.where(root_invalid, jnp.where(root_stuck, 4, 0), new_status)).astype(jnp.int32)

                def save(i):
                    ysout[i, :] = jnp.where(tsref[i] == end_t, endpoint, dense(y, bank, (tsref[i] - t) / h))
                    tsout[i] = tsref[i]
                    return i + 1

                index = save_loop(lambda i: accept & (i < nsave) & (tsref[jnp.minimum(i, nsave - 1)] <= stop_t),
                                  save, index)
                return (jnp.where(accept, stop_t, t), jnp.where(accept, stop_y, y), jnp.where(accept, f1, f0),
                        proposed, jnp.where(accept, new_value, old_value), new_status, index, trials + 1)

            result = jax.lax.while_loop(lambda c: (c[0] < final_t) & (c[5] == 0) & (c[7] < max_steps), advance, initial)
            t, y, _, _, _, status, _, _ = result
            yout[...], tout[...] = y, t
            statusout[...] = jnp.where((t < final_t) & (status == 0), 2, status)

        shapes = (jax.ShapeDtypeStruct((nsave, size), y0.dtype), jax.ShapeDtypeStruct((nsave,), y0.dtype),
                  jax.ShapeDtypeStruct((size,), y0.dtype), jax.ShapeDtypeStruct((), y0.dtype),
                  jax.ShapeDtypeStruct((), jnp.int32))
        ys, _, y, t, status = pl.pallas_call(kernel, out_shape=shapes, grid=(), interpret=_INTERPRET,
                                             compiler_params=plt.CompilerParams(num_warps=2))(y0, *inputs)
        return ys, t, y, status
    return solve


def trace(field, mass, charge, energy, model, y0, times, dt0, rtol, atol, max_steps, event=None):
    """Saves, event hits, end times, end states and failures of every row of ``y0``, as ``essos.pool.trace`` gives them.

    A failed orbit (step budget spent, a step that cannot advance, or a non-finite state or level) has hit False and a
    non-finite end state when its last trial was non-finite.
    """
    n = y0.shape[1]
    size = _PADDED[model]
    solve = jax.jit(jax.vmap(_coil_solver(field, mass, charge, energy, times, dt0, rtol, atol, max_steps,
                                          model=model, event=event)))
    ys, t, y, status = solve(jnp.pad(y0, ((0, 0), (0, size - n))))
    y = jnp.where((status == 4)[:, None], jnp.nan, y)[:, :n]
    return ys[..., :n], t, y, status == 1, (status >= FAILED)


@lru_cache(maxsize=1)
def _lowers():
    """Whether Pallas lowers and runs the kernels on this device; probed once with one circular coil."""
    from .coils import Coils, CreateEquallySpacedCurves
    from .fields import BiotSavart
    try:
        curves = CreateEquallySpacedCurves(n_curves=1, order=1, R=1.0, r=0.0, n_segments=16, nfp=1, stellsym=False)
        field = BiotSavart(Coils(curves=curves, currents=jnp.array([1e6])))
        for model, y in (("gc", [1.5, 0., 0., 1e5]), ("lorentz", [1.5, 0., 0., 1e5, 0., 1e5])):
            out = trace(field, 1.67e-27, 1.6e-19, 1e-15, model, jnp.asarray([y], jnp.float64),
                        np.linspace(0, 1e-9, 2), 1e-10, 1e-8, 1e-8, 100)
            jax.block_until_ready(out)
        return True
    except Exception:
        return False


def unusable(devices):
    """Why the kernels cannot run on ``devices`` (one CUDA GPU), or None if they can."""
    if _INTERPRET:
        return None
    if len(devices) != 1 or devices[0].platform != "gpu" or "cuda" not in devices[0].client.platform_version.lower():
        return "it needs one CUDA device"
    return None if _lowers() else "Pallas does not lower the kernel on this JAX and device"


def notice(reason):
    print(f"gpu_kernel=True is not used: {reason}. Tracing with the slot pool.", file=sys.stderr, flush=True)
