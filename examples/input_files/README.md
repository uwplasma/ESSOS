# Input files

What each file is, what it records about itself, and when it entered the repository. "Not recorded" means that the
file and the history do not say how it was made.

| File | Content | Recorded in the file | Added |
|---|---|---|---|
| `wout_LandremanPaul2021_QA_reactorScale_lowres.nc.xz` (0.47 MB) | VMEC equilibrium, precise QA of Landreman & Paul, PRL 128, 035001 (2022), scaled to R = 10.2 m, <B> = 5.86 T; vacuum | VMEC 9.0, nfp 2, ns 50, mpol = ntor = 5; input `input.LandremanPaul2021_QA_reactorScale_lowres` (this folder) | 23bddff, 2025-03-23 |
| `wout_n3are_R7.75B5.7.nc.xz` (3.18 MB) | ARIES-CS (`n3are`), scaled to R = 7.75 m, <B> = 5.86 T, beta 4.1 % | VMEC 9.0, nfp 3, ns 100, mpol = ntor = 12; input and scaling not recorded | f8ca572, 2025-02-21 (moved in 9fb9c15) |
| `wout_QH_simple_scaled.nc.xz` (1.26 MB) | QH, scaled to R = 14.4 m, <B> = 5.67 T; vacuum | VMEC 9.0, nfp 4, ns 151, mpol = ntor = 6; input extension `QH_simple_scaled_000_000000` (a SIMSOPT run); input not recorded | 0398de6, 2025-07-30 |
| `wout_QH_simple_finite_scaled.nc.xz` (1.26 MB) | same QH at beta 5.1 % | as above, extension `QH_simple_finite_scaled_000_000000` | 0398de6, 2025-07-30 |
| `SIMSOPT_biot_savart_LandremanPaulQA.json` (170 kB) | SIMSOPT `BiotSavart` of the QA coils at R = 1 m | SIMSOPT 0.11.0.post21+g59b5e211 (a modified build) | 23c6c72, 2025-03-17 |
| `QH_simple_scaled.json` (200 kB) | SIMSOPT `BiotSavart` of coils for the QH above | SIMSOPT 1.3.1.dev0+g5b1cb70c | d086261, 2025-08-01 |
| `ESSOS_biot_savart_LandremanPaulQA.json` | the QA coils as `Coils.to_json` writes them | nfp, order, dofs, currents | 23c6c72, 2025-03-17 |
| `ESSOS_biot_savart_LandremanPaulQA_beta0p5_bootstrap.json` | QA coils for the 0.5 % beta bootstrap-current equilibrium | as above | b39d53a, 2026-08-16 |
| `desc_LandremanPaul2021_QA_reactorScale_lowres.h5` (0.12 MB) | DESC equilibrium of the same QA | DESC 0.17.4, nfp 2, `L = 12`, `M = N = 8`; how it was made not recorded | 29c7712, 2026-12-05 |
| `GVEC_State_LandremanPaul2021_QA.dat` (0.06 MB) | GVEC state of the same QA | nfp 2, 10 radial elements, B-spline degree 5; how it was made not recorded | 29c7712, 2026-12-05 |
| `input.*` | VMEC input namelists | | see `git log` |
| `Er.h5` | radial electric field: datasets `rho`, `Er`, `Jboots` | no units or source attributes | 8c55a02, 2025-07-14 |

The four `wout` files are NetCDF-3 compressed losslessly with `xz -9e` (6.17 MB total instead of 7.94 MB).
`Vmec`, `SurfaceRZFourier.from_wout_file`, and the CLI read `.nc.xz` files directly in memory and fall back to a
`.nc.xz` twin when given a `.nc` path.
