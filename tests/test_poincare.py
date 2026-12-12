from pathlib import Path

import numpy as np
import pytest

from essos.poincare import iota_from_crossings, section_crossings


def _helix(phi, iota):
    theta = iota * phi + 0.4
    radius = 1.6 + 0.2 * np.cos(theta)
    return np.column_stack((radius * np.cos(phi), radius * np.sin(phi), 0.2 * np.sin(theta)))

@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("iota", [-0.33, 0.2])
def test_section_uses_signed_full_toroidal_turns(direction, iota):
    phi = direction * np.linspace(0.2, 24 * np.pi + 0.2, 503)
    winding, radius, height = section_crossings(_helix(phi, iota))
    np.testing.assert_array_equal(winding, direction * np.arange(1, 13))
    assert iota_from_crossings(winding, radius, height, 1.6, 0.0) == pytest.approx(iota, abs=2e-6)


def test_branch_cut_and_start_on_section_do_not_count_as_crossings():
    winding, _, _ = section_crossings(_helix(np.linspace(np.pi - 0.2, np.pi + 0.2, 21), 0.2))
    assert winding.size == 0

    winding, _, _ = section_crossings(_helix(np.linspace(0, 4 * np.pi, 65), 0.2))
    np.testing.assert_array_equal(winding, [1, 2])


def test_retracing_an_orbit_has_no_net_toroidal_winding():
    outbound = np.linspace(0.2, 8 * np.pi + 0.2, 129)
    phi = np.concatenate([outbound, outbound[-2::-1]])
    winding, radius, height = section_crossings(_helix(phi, 0.2))
    np.testing.assert_array_equal(winding, [1, 2, 3, 4, 4, 3, 2, 1])
    assert iota_from_crossings(winding, radius, height, 1.6, 0.0) is None


def test_trace_is_cut_at_the_first_non_finite_point():
    trajectory = _helix(np.linspace(0.2, 8 * np.pi + 0.2, 129), 0.2)
    trajectory[100] = np.nan
    winding, _, _ = section_crossings(trajectory)
    np.testing.assert_array_equal(winding, [1, 2, 3])


@pytest.mark.parametrize("iota", [-0.33, 0.2])
def test_shaped_surface_error_falls_with_sampling(iota):
    """Shifted ellipse about the axis (1.6, 0) at 40.7 and 81.4 samples per turn: linear interpolation of the
    crossings is second order, so doubling the samples cuts the error to the exact crossings by about 4."""
    def estimate(samples):
        phi = np.linspace(0.2, 24 * np.pi + 0.2, samples)
        t = iota * phi + 0.4
        radius = 1.65 + 0.2 * np.cos(t)
        trajectory = np.column_stack((radius * np.cos(phi), radius * np.sin(phi), 0.3 * np.sin(t)))
        return iota_from_crossings(*section_crossings(trajectory), 1.6, 0.0)

    t = iota * 2 * np.pi * np.arange(1, 13) + 0.4
    exact = np.diff(np.unwrap(np.arctan2(0.3 * np.sin(t), 0.05 + 0.2 * np.cos(t)))[[0, -1]])[0] / (2 * np.pi * 11)
    coarse, fine = abs(estimate(489) - exact), abs(estimate(977) - exact)
    assert np.sign(estimate(489)) == np.sign(iota)
    assert 1e-12 < fine < coarse / 3



def test_shifted_section_keeps_reverse_endpoint_and_ignores_extra_state():
    shift = 0.43
    phase = np.linspace(shift, shift - 4 * np.pi, 65)
    xyz = _helix(phase, -0.33)
    trajectory = np.column_stack((xyz, np.full(len(xyz), np.nan)))
    winding, radius, height = section_crossings(trajectory, phi=shift)
    np.testing.assert_array_equal(winding, [-1, -2])
    np.testing.assert_allclose(radius, np.hypot(xyz[[32, 64], 0], xyz[[32, 64], 1]))
    np.testing.assert_allclose(height, xyz[[32, 64], 2])
    assert iota_from_crossings(winding, radius, height, 1.6, 0.0) == pytest.approx(-0.33)


@pytest.mark.parametrize("end", [0.8, 6.4])
def test_iota_is_undefined_with_fewer_than_two_crossings(end):
    trace = _helix(np.linspace(0.1, end, 20), 0.2)
    crossings = section_crossings(trace)
    assert iota_from_crossings(*crossings, 1.6, 0.0) is None


def test_iota_is_undefined_at_the_axis():
    assert iota_from_crossings([1, 2, 3], [1.5, 1.6, 1.5], [0.1, 0.0, -0.1], 1.6, 0.0) is None


@pytest.mark.parametrize("nfp", [0, -1, 1.5, True])
def test_field_period_count_must_be_a_positive_integer(nfp):
    with pytest.raises(ValueError, match="nfp must be a positive integer"):
        section_crossings(_helix(np.linspace(0, 4 * np.pi, 65), 0.2), nfp=nfp)
    with pytest.raises(ValueError, match="nfp must be a positive integer"):
        iota_from_crossings([0, 1], [1.5, 1.5], [0.1, -0.1], 1.6, 0.0, nfp=nfp)



@pytest.mark.parametrize("direction", [-1, 1])
def test_all_crossings_between_saves_are_retained(direction):
    phase = np.array([0.15, 3.27, 6.32, 9.44])[::direction]
    trajectory = np.column_stack((1.2 * np.cos(phase), 1.2 * np.sin(phase), phase))
    winding, radius, height = section_crossings(trajectory, nfp=4)
    np.testing.assert_array_equal(np.diff(winding), np.full(5, direction))
    np.testing.assert_allclose(radius, 1.2)
    np.testing.assert_allclose(height, (np.arange(1, 7) * np.pi / 2)[::direction])


@pytest.mark.slow
def test_winding_matches_vmec_on_a_qa_surface():
    from essos.dynamics import trace_field_lines
    from essos.fields import Vmec

    inputs = Path(__file__).resolve().parents[1] / "examples" / "input_files"
    field = Vmec(inputs / "wout_LandremanPaul2021_QA_reactorScale_lowres.nc")
    flux = 0.55
    reference = np.interp(flux, field.s_full_grid, field.nc["iotaf"][:])
    axis = np.asarray(field.to_xyz(np.array([0.0, 0.0, 0.0])))[[0, 2]]
    at_zero = field.to_xyz(np.array([flux, 0.3, 0.0]))
    at_pi = field.to_xyz(np.array([flux, 0.3, np.pi]))
    assert field.nfp == 2
    np.testing.assert_allclose(at_zero, at_pi * np.array([-1, -1, 1]), atol=1e-12)

    tracing = trace_field_lines(field, np.array([[flux, 0.0, 0.017]]), toroidal_turns=128,
                                samples=6400, tolerance=1e-9, progress=False, label=None)
    field.nc.close()
    assert not tracing.failed[0]
    for xyz in (tracing.trajectories_xyz[0], tracing.trajectories_xyz[0, ::-1]):
        crossings = section_crossings(xyz, nfp=field.nfp)
        assert len(crossings[0]) == 256
        # A residual of 0.5 radians in the geometric angle at the endpoints
        # contributes about 6e-4 after 127.5 turns.
        assert iota_from_crossings(*crossings, *axis, nfp=field.nfp) == pytest.approx(reference, abs=7e-4)
