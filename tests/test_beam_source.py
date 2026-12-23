import jax.numpy as jnp
import numpy as np
import pytest

from essos.constants import ELEMENTARY_CHARGE, PROTON_MASS
from essos.dynamics import gc_to_fullorbit
from essos.neutral_beam import beam_births, neutral_beam_source


class Slab:
    def boundary_distance(self, xyz):
        x, y, _ = xyz
        return jnp.minimum(jnp.minimum(x - 1.0, 3.0 - x), 1.0 - jnp.abs(y))

    def flux_coordinates(self, xyz):
        return jnp.array([(xyz[0] - 1.0) / 2.0, 0.0, 0.0]), jnp.abs(xyz[2])

    def B(self, points):
        return jnp.array([1.0, 0.0, 0.0])


def test_weighted_slab_power_balance():
    energy = 20_000
    rows, path, budget = neutral_beam_source(
        Slab(), [[0, 0, 0], [0, 2, 0]], [2, 0, 0], 4, 4, energy, 80,
        [0, 1], [0.2, 0.2], [0.3, 0.3], ray_weights=[3, 1],
    )
    transmitted = 20 + 60 * np.exp(-1)
    removed = 80 - transmitted
    assert budget == pytest.approx(dict(
        injected_W=80, transmitted_W=transmitted, ion_birth_W=0.4 * removed,
        other_removed_W=0.6 * removed,
    ))
    np.testing.assert_allclose(path["distance_m"], [0.5, 1.5, 2.5, 3.5])
    np.testing.assert_allclose(path["s"][0], [np.nan, 0.25, 0.75, np.nan])
    assert np.isnan(path["s"][1]).all()
    np.testing.assert_allclose(path["neutral_W"][0], 60 * np.exp(-np.array([0, 0.25, 0.75, 1])))
    np.testing.assert_allclose(path["neutral_W"][1], 20)
    np.testing.assert_allclose(rows[:, :3], [[1.5, 0, 0], [2.5, 0, 0]])
    np.testing.assert_allclose(rows[:, 3:6], [[1, 0, 0], [1, 0, 0]])
    np.testing.assert_allclose(
        rows[:, 6] * energy * ELEMENTARY_CHARGE,
        60 * np.exp(-np.array([0, 0.5])) * (-np.expm1(-0.5)) * 0.4,
    )
    q, pitch, rates, indices, edge = beam_births(Slab(), rows[:, :3], rows[:, 3:6], rows[:, 6], 0.02)
    assert not edge.any()
    np.testing.assert_allclose(q[:, 0], [0.25, 0.75])
    np.testing.assert_allclose(pitch, 1)
    np.testing.assert_allclose(rates, rows[:, 6])
    np.testing.assert_array_equal(indices, [0, 1])


class Box:
    """Uniform oblique field in the unit cube, whose flux coordinates are the Cartesian ones."""
    vector = jnp.array([0.3, 0.4, 1.2])
    B = B_contravariant = lambda self, x: self.vector
    boundary_distance = lambda self, x: jnp.minimum(x, 1 - x).min()
    flux_coordinates = lambda self, x: (x, 0.0 * x[0])


@pytest.mark.parametrize("charge", [ELEMENTARY_CHARGE, -2 * ELEMENTARY_CHARGE])
def test_births_start_at_the_center_of_their_gyro_orbit(charge):
    speed = np.sqrt(2 * 2e4 * ELEMENTARY_CHARGE / PROTON_MASS)
    center, vpar = jnp.full((1, 3), 0.5), jnp.array([0.6 * speed])
    for phase in (0.0, 1.0, 2.5, 4.0):
        x, v = gc_to_fullorbit(Box(), center, vpar, speed, PROTON_MASS, charge, phase)
        assert np.linalg.norm(x - center) == pytest.approx(0.8 * speed * PROTON_MASS / abs(charge) / 1.3)
        q, pitch, *_ = beam_births(Box(), x, v, [1.0], PROTON_MASS * speed / charge)
        np.testing.assert_allclose(q, center, rtol=1e-12)
        np.testing.assert_allclose(pitch, 0.6, rtol=1e-12)


@pytest.mark.parametrize("padded", [False, True])
def test_ions_with_their_center_outside_are_counted_at_the_edge(padded):
    # v along y and B mostly along z move the center of a positive ion by 0.0145 m in +x.
    x = [[0.99, 0.5, 0.5], [0.5, 0.5, 0.5], [1.5, 0.5, 0.5]]
    rates, across = [2.0, 3.0, 5.0], [[0.0, 1.0, 0.0]] * 3
    q, _, rate, index, edge = beam_births(Box(), x, across, rates, 0.0204, padded=padded)
    np.testing.assert_array_equal(edge, [2, 0, 0])
    np.testing.assert_array_equal(rate[rate > 0], [3])
    np.testing.assert_array_equal(np.asarray(index)[np.asarray(rate) > 0], [1])
    np.testing.assert_allclose(q[rate > 0][0, 0], 0.5 + 0.0204 * 1.2 / 1.3**2)
    assert beam_births(Box(), x, across, rates, -0.0204)[4].sum() == 0
    with pytest.raises(ValueError, match="guiding center outside"):
        beam_births(Box(), x[:1], across[:1], [1.0], 0.0204)
    with pytest.raises(ValueError, match="no births to trace"):
        beam_births(Box(), np.empty((0, 3)), np.empty((0, 3)), [], 0.0204)


@pytest.mark.parametrize("ion, other, power", [(0, 0, 10), (0, 1e6, 10), (1, 0, 0)])
def test_empty_births_close_the_budget(ion, other, power):
    rows, path, budget = neutral_beam_source(
        Slab(), [0, 0, 0], [1, 0, 0], 4, 4, 10_000, power,
        [0, 1], [ion, ion], [other, other],
    )
    assert rows.shape == (0, 7)
    assert budget["transmitted_W"] == (0 if other else power)
    assert budget["other_removed_W"] == (power if other else 0)
    assert budget["ion_birth_W"] == 0
    assert np.isfinite(path["neutral_W"]).all()


def test_optically_thin_cells_use_interpolated_rates():
    rows, _, budget = neutral_beam_source(
        Slab(), [0, 0, 0], [1, 0, 0], 4, 4, 12_000, 1,
        [0, 0.5, 1], [0, 2e-20, 8e-20],
    )
    power = rows[:, 6] * 12_000 * ELEMENTARY_CHARGE
    np.testing.assert_allclose(power, [1e-20, 5e-20], atol=0, rtol=1e-14)
    assert budget["ion_birth_W"] == pytest.approx(6e-20, rel=1e-14, abs=0)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"origins_m": [1.7e308, 0, 0], "length_m": 1e308}, "ray cell centers"),
        ({"origins_m": np.empty((0, 3))}, "origins_m"),
        ({"direction": [[1, 0, 0]]}, "direction"),
        ({"ray_weights": [1, 2]}, "ray_weights"),
        ({"s": [0]}, "increase from 0 to 1"),
        ({"ion_birth_m_inv": [0.2]}, "one value per s"),
        ({"other_removal_m_inv": [[0.1, 0.1]]}, "one value per s"),
        ({"steps": 1.5}, "steps"),
        ({"steps": 0}, "steps"),
        ({"length_m": 0}, "length_m"),
        ({"origins_m": [np.nan, 0, 0]}, "origins_m"),
        ({"ion_birth_m_inv": [1e308, 0], "other_removal_m_inv": [1e308, 0]}, "total removal"),
        ({"power_W": -1}, "power_W"),
        ({"energy_eV": 0}, "energy_eV"),
        ({"direction": [0, 0, 0]}, "direction"),
        ({"ray_weights": [0]}, "ray_weights"),
        ({"s": [0.1, 1]}, "increase from 0 to 1"),
        ({"ion_birth_m_inv": [0, -1]}, "coefficient"),
        ({"origins_m": [0, 0, 1]}, "cannot resolve 2 interior"),
    ],
)
def test_invalid_beam_source(changes, message):
    arguments = dict(
        field=Slab(), origins_m=[0, 0, 0], direction=[1, 0, 0], length_m=4,
        steps=4, energy_eV=20_000, power_W=80, s=[0, 1], ion_birth_m_inv=[0.2, 0.2],
    )
    with np.errstate(over='ignore'), pytest.raises(ValueError, match=message):
        neutral_beam_source(**(arguments | changes))


def test_unresolved_boundary_cannot_be_counted_as_transmission():
    class MissingBoundary(Slab):
        def boundary_distance(self, xyz):
            return jnp.where(xyz[0] > 2, jnp.nan, super().boundary_distance(xyz))

    with pytest.raises(ValueError, match="nonfinite distance"):
        neutral_beam_source(MissingBoundary(), [0, 0, 0], [1, 0, 0], 4, 4, 20_000, 80, [0, 1], [0.2, 0.2])


@pytest.mark.parametrize("steps", [32, 64, 128])
def test_off_grid_slab_edges(steps):
    rows, path, budget = neutral_beam_source(
        Slab(), [0, 0, 0], [1, 0, 0], 4.3, steps, 20_000, 80, [0, 1], [0.7, 0.7],
    )
    assert path["plasma_length_m"].sum() == pytest.approx(2, rel=1e-7)
    assert budget["transmitted_W"] == pytest.approx(80 * np.exp(-1.4), rel=1e-7)
    assert np.all((1 < rows[:, 0]) & (rows[:, 0] < 3))


@pytest.mark.parametrize("inside_at_center", [True, False])
def test_two_crossings_in_one_cell(inside_at_center):
    class SplitSlab(Slab):
        def boundary_distance(self, xyz):
            return jnp.abs(xyz[0] - 2) - 0.6

        def flux_coordinates(self, xyz):
            return jnp.array([xyz[0] / 4, 0.0, 0.0]), 0.0

    field = Slab() if inside_at_center else SplitSlab()
    expected_spans = [2, 0] if inside_at_center else [1.4, 1.4]
    k, power, energy = 0.7, 80, 20_000
    rows, path, budget = neutral_beam_source(
        field, [0, 0, 0], [1, 0, 0], 4, 1, energy, power, [0, 1], [k, k],
    )
    np.testing.assert_allclose(path["plasma_length_m"][0, 0], expected_spans, rtol=1e-7)
    assert budget["transmitted_W"] == pytest.approx(power * np.exp(-k * sum(expected_spans)), rel=1e-7)
    assert path["neutral_W"][0, 0] == pytest.approx(power * np.exp(-k * expected_spans[0] / (
        2 if inside_at_center else 1
    )), rel=1e-7)
    expected_samples = [2] if inside_at_center else [0.7, 3.3]
    np.testing.assert_allclose(rows[:, 0], expected_samples, rtol=1e-7)
    assert all(float(field.boundary_distance(row[:3])) > 0 for row in rows)
    assert rows[:, 6].sum() * energy * ELEMENTARY_CHARGE == pytest.approx(power - budget["transmitted_W"])


@pytest.mark.parametrize("offset", [1e-10, -4e-11])
def test_crossing_next_to_cell_edge(offset):
    # Entry just before an edge, or exit just after it.
    rows, path, budget = neutral_beam_source(
        Slab(), [0, 0, 0], [1, 0, 0], 4 + 4 * offset, 4, 20_000, 1, [0, 1], [1, 1],
    )
    assert np.sum(path["plasma_length_m"]) == pytest.approx(2.0, abs=1e-12)
    assert budget["transmitted_W"] == pytest.approx(np.exp(-2), abs=1e-12)
    assert budget["transmitted_W"] + budget["ion_birth_W"] == pytest.approx(1)
    assert len(beam_births(Slab(), rows[:, :3], rows[:, 3:6], rows[:, 6], 0.02)[2]) == len(rows)


@pytest.mark.parametrize("sign", [1, -1])
def test_oblique_crossing_next_to_edge(sign):
    # Entry or exit is 1 nm from a cell edge along the ray, only 10 pm normal to it.
    direction = [sign * 0.01, np.sqrt(1 - 0.01**2), 0]
    rows, path, budget = neutral_beam_source(
        Slab(), [1 - sign * 0.01, -1, 0], direction, 2 + sign * 2e-9, 2, 20_000, 1, [0, 1], [1, 1],
    )
    assert np.sum(path["plasma_length_m"]) == pytest.approx(1 + (1 + sign) * 1e-9, abs=1e-12)
    assert budget["transmitted_W"] == pytest.approx(np.exp(-1 - (1 + sign) * 1e-9), abs=1e-12)


def test_exit_sliver_before_reentry_keeps_first_sample():
    class Reentry(Slab):
        def boundary_distance(self, xyz):
            return jnp.maximum(2 + 1e-10 - xyz[0], xyz[0] - 3.5)

        def flux_coordinates(self, xyz):
            return jnp.array([xyz[0] / 4, 0., 0.]), 0.

    _, path, budget = neutral_beam_source(
        Reentry(), [0, 0, 0], [1, 0, 0], 4, 2, 20_000, 1, [0, 1], [1, 1],
    )
    assert path["s"][0, 1] == pytest.approx(3.75 / 4)
    np.testing.assert_allclose(path["plasma_length_m"][0, 1], [0.5, 0])
    assert budget["transmitted_W"] == pytest.approx(np.exp(-2.5000000001), abs=1e-12)


def test_beam_import_alone_enables_double_precision():
    import os
    import subprocess
    import sys

    env = dict(os.environ, JAX_PLATFORMS="cpu")
    env.pop("JAX_ENABLE_X64", None)
    subprocess.run([sys.executable, "-c", "import essos.neutral_beam, jax; assert jax.config.jax_enable_x64"],
                   env=env, check=True, timeout=60)


def test_differentiable_beam_source_and_pitch():
    import jax

    class Tall(Slab):  # the gyroradius moves the guiding centers along z
        flux_coordinates = lambda self, xyz: (Slab.flux_coordinates(self, xyz)[0], 0.0)

    def outputs(x):
        # Oblique incidence moves both LCFS crossings as direction changes.
        rows, _, budget = neutral_beam_source(
            Slab(), [[0, -0.4, 0], [0, 2, 0]], [1., x[0], 0.], 4.3, 7,
            x[1], x[2], [0., 1.], [0.2, x[3]], [0.1, 0.2], [x[4], 1.], padded=True,
        )
        q, pitch, rate, *_ = beam_births(Tall(), rows[:, :3], rows[:, 3:6], rows[:, 6], 0.02, padded=True)
        return jnp.array([budget["transmitted_W"], budget["other_removed_W"],
                          (q[:, 0] * pitch * rate).sum() * ELEMENTARY_CHARGE])

    x = jnp.array([0.2, 2e4, 80., 0.5, 3.])
    f = jax.jit(outputs)
    ad = jax.jit(jax.jacrev(outputs))(x)
    for h in (1e-4, 1e-5):
        fd = jnp.stack([(f(x + v) - f(x - v)) / (2 * h * z) for v, z in zip(jnp.diag(x * h), x)], axis=1)
        np.testing.assert_allclose(ad, fd, rtol=1e-6, atol=1e-11)


def test_traced_invalid_beam_and_transparent_limit():
    import jax

    def birth(k, other=0.):
        return neutral_beam_source(
            Slab(), [0, 0, 0], [1, 0, 0], 4.3, 5, 2e4, 10., [0, 1], [k, k], [other, other], padded=True,
        )[2]["ion_birth_W"]

    assert np.isnan(jax.jit(birth)(-0.1))
    assert jax.grad(birth)(0.) == pytest.approx(20.)
    # For L=2 and I=10, dP_birth/dk_other tends to -I*k_birth*L**2/2.
    cross = jax.grad(birth, argnums=1)(1e-20, 1e-20)
    assert cross == pytest.approx(-2e-19, rel=1e-12, abs=0)


def test_vmec_exact_boundary_crossing_has_normal_derivative():
    import jax

    from essos.fields import Vmec

    class Circle:
        # R = 3 + cos(theta), Z = sin(theta). Both roots are exact in binary.
        xm = jnp.array([0., 1.])
        xn = jnp.zeros(2)
        rmnc = jnp.array([[3., 1.]])
        zmns = jnp.array([[0., 1.]])
        rmns = zmnc = None
        _boundary_rz = Vmec._boundary_rz
        boundary_distance = Vmec.boundary_distance

        def flux_coordinates(self, xyz):
            return jnp.array([(xyz[0] - 3.)**2, 0., 0.]), 0.

    field = Circle()

    def distance(x):
        return field.boundary_distance(jnp.array([x, 0., 0.]))

    assert jax.grad(distance)(4.) == pytest.approx(-1.)

    def transmitted(radius):
        return neutral_beam_source(
            field, [radius, 0., 0.], [1., 0., 0.], 2., 4, 2e4, 10.,
            [0., 1.], [.4, .4], padded=True,
        )[2]["transmitted_W"]

    value, derivative = jax.jit(jax.value_and_grad(transmitted))(3.25)
    assert value == pytest.approx(10 * np.exp(-.4 * .75))
    assert derivative == pytest.approx(4 * np.exp(-.4 * .75), rel=1e-10)
