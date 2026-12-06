import pytest
from essos.constants import PROTON_MASS, NEUTRON_MASS, ELEMENTARY_CHARGE, ONE_EV, ALPHA_PARTICLE_MASS, ALPHA_PARTICLE_CHARGE, FUSION_ALPHA_PARTICLE_ENERGY, ELECTRON_MASS

def test_proton_mass():
    assert PROTON_MASS == 1.67262192595e-27

def test_electron_mass():
    assert ELECTRON_MASS == 9.1093837139e-31

def test_neutron_mass():
    assert NEUTRON_MASS == 1.67492750056e-27

def test_elementary_charge():
    assert ELEMENTARY_CHARGE == 1.602176634e-19

def test_one_ev():
    assert ONE_EV == 1.602176634e-19

def test_alpha_particle_mass():
    assert ALPHA_PARTICLE_MASS == 6.6446573450e-27

def test_fusion_alpha_birth_speed():
    from essos.dynamics import Particles

    particles = Particles(initial_xyz=[[1.0, 0.0, 0.0]], initial_vparallel_over_v=[0.5])
    assert float(particles.total_speed) == pytest.approx(1.302882442052182e7, rel=1e-12)
    assert float(particles.initial_vparallel[0]) == pytest.approx(6.514412210260910e6, rel=1e-12)

def test_alpha_particle_charge():
    expected_charge = 2 * ELEMENTARY_CHARGE
    assert ALPHA_PARTICLE_CHARGE == expected_charge

def test_fusion_alpha_particle_energy():
    expected_energy = 3.52e6 * ONE_EV
    assert FUSION_ALPHA_PARTICLE_ENERGY == expected_energy

def test_constants_are_codata_2022():
    import essos.constants as c
    scipy_constants = pytest.importorskip("scipy.constants")
    if scipy_constants.physical_constants["proton mass"][0] != 1.67262192595e-27:
        pytest.skip("this SciPy carries an older CODATA")
    for name, value in (("proton mass", c.PROTON_MASS), ("neutron mass", c.NEUTRON_MASS), ("electron mass", c.ELECTRON_MASS),
                        ("atomic mass constant", c.ATOMIC_MASS_UNIT), ("alpha particle mass", c.ALPHA_PARTICLE_MASS), ("elementary charge", c.ELEMENTARY_CHARGE),
                        ("vacuum electric permittivity", c.EPSILON_0), ("reduced Planck constant", c.HBAR),
                        ("speed of light in vacuum", c.SPEED_OF_LIGHT)):
        assert value == pytest.approx(scipy_constants.physical_constants[name][0], rel=1e-15), name

if __name__ == "__main__":
    pytest.main()
