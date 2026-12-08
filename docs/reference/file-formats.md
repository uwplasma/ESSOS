# File formats

The files that ESSOS writes and reads outside the case file. The outputs of
`essos case.toml` are on the {doc}`../command_line` page. The case file is a
TOML file with the tables listed there; `examples/winding_surface_opt.toml` is
not one, it is an input of the script `examples/winding_surface_opt.py`.

## Coils, JSON

`Coils.to_json(filename)` writes these keys, and `Coils.from_json(filename)`
reads them back. A file with only the scaled coefficients (the older layout) is
read too.

| key | meaning |
|---|---|
| `nfp` | number of field periods |
| `stellsym` | whether stellarator symmetry is used |
| `order` | Fourier order of each coil |
| `n_segments` | points along each coil |
| `dofs_curves_raw` | Fourier coefficients of the base coils, shape `(n_curves, 3, 2 * order + 1)`: the rows are x, y and z, and the columns are the constant, then the sine and cosine of each mode in turn |
| `scaling_type`, `scaling_factor`, `scale_fixed` | the mode scaling of the coefficients |
| `dofs_currents_raw` | currents of the base coils, shape `(n_curves,)`, in units of `currents_scale` |
| `currents_scale` | the factor that turns them into amperes, or `null` |

The other coils follow from `nfp` and `stellsym`: each period repeats the base
coils, and the stellarator-symmetric copy carries the opposite current.

## Tabulated field, NPZ

`InterpolatedField.save("table.npz")` writes four arrays, and
`InterpolatedField.load("table.npz")` reads them.

| array | shape | meaning |
|---|---|---|
| `table` | `(nphi, nz, nr, 3)` | node values of `(B_R, B_phi, B_Z)` in tesla |
| `R` | `(2,)` | `R` of the first and last node, in m |
| `Z` | `(2,)` | `Z` of the first and last node, in m |
| `nfp` | scalar | number of field periods |

The `nphi` planes are spaced by `2 pi / (nfp nphi)` from `phi = 0` and cover one
period.

## MGRID, NetCDF

`InterpolatedField.save("table.nc")` and `essos.mgrid.MGrid.write` write a VMEC
MAKEGRID file, and `InterpolatedField.load` and `MGrid.from_file` read one.
The dimensions are `rad` (`nr`), `zee` (`nz`) and `phi` (`nphi`). Each coil
group `k` has the cylindrical components `br_00k`, `bp_00k` and `bz_00k`, shape
`(phi, zee, rad)`. The scalars are `ir`, `jz`, `kp` (the three sizes), `nfp`,
`nextcur` (the number of groups), `rmin`, `rmax`, `zmin` and `zmax`; `coil_group`
holds the group names, `raw_coil_cur` the currents and `mgrid_mode` the mode
letter.

This block writes the three formats and lists what they hold. Run it from
`examples/input_files`.

```python
import json
import numpy as np
from scipy.io import netcdf_file
from essos.coils import Coils
from essos.fields import BiotSavart, InterpolatedField

coils = Coils.from_json("ESSOS_biot_savart_LandremanPaulQA.json")
coils.to_json("coils_copy.json")
print(sorted(json.load(open("coils_copy.json"))))

field = InterpolatedField(BiotSavart(coils), R=(0.8, 1.4), Z=(-0.3, 0.3), nr=8, nz=8, nphi=12, nfp=coils.nfp)
field.save("table.npz")
data = np.load("table.npz")
print({name: data[name].shape for name in data.files}, data["nfp"])

field.save("table.nc")
with netcdf_file("table.nc", mmap=False) as nc:
    print(dict(nc.dimensions), sorted(nc.variables))
```
