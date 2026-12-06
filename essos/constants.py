# CODATA 2022 (https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=958143), SI units; tests/test_constants.py checks
# them against scipy.constants, which carries CODATA 2022 from SciPy 1.15.
PROTON_MASS = 1.67262192595e-27  # kg
NEUTRON_MASS = 1.67492750056e-27  # kg
ATOMIC_MASS_UNIT = 1.66053906892e-27  # kg
ELEMENTARY_CHARGE = 1.602176634e-19  # C, exact
ONE_EV = 1.602176634e-19  # J, exact
ALPHA_PARTICLE_MASS = 6.6446573450e-27  # kg
ALPHA_PARTICLE_CHARGE = 2*ELEMENTARY_CHARGE
FUSION_ALPHA_PARTICLE_ENERGY = 3.52e6 * ONE_EV
EPSILON_0= 8.8541878188e-12  # F/m
HBAR=1.0545718176461565e-34  # J s, exact
ELECTRON_MASS=9.1093837139e-31  # kg
SPEED_OF_LIGHT=2.99792458e8  # m/s, exact
# 4 pi 1e-7 N/A^2, the pre-2019 exact value, which the Biot-Savart law uses as 1e-7; CODATA 2022 differs by 5.5e-10.
mu_0= 1.2566370614359173e-06
