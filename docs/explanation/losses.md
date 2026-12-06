# Lost, stopped and failed orbits

## Lost

A particle is lost when it reaches the boundary: signed distance `<= 0` to a
surface, or `s >= 1` in a VMEC or Boozer field. Its loss time (`lost_times`;
`loss_times` in `trace_boozer`) is the crossing time: the root-found event time
when the orbit stops there, otherwise a linear interpolation between the states
on either side (two saves, or the integration step in `trace_boozer`). It is
`-1` for particles that were not lost, including those stopped by another of
the `stopping_criteria` (`stopped` and `event_mask` tell them apart).

## Failed

An orbit with a non-finite state, a solver failure, or an adaptive solve that
reaches `max_steps` (default `1_000_000`) is `failed`, with its time in
`failure_times` (`inf` otherwise; `failed_times` in `trace_boozer`, `-1`
otherwise) and a loss time of `NaN`. An orbit that crossed the boundary before failing
is lost, at the crossing time, and not `failed`. A failed orbit is neither lost nor confined: as in SIMPLE, the loss fraction at
each time is taken over the orbits resolved at that time, and
`total_particles_unresolved` counts the failed orbits. Fixed-step guiding-centre,
full-orbit and field-line models raise when they reach `max_steps`.

## VMEC fields: the boundary and the wall

A VMEC guiding-centre trace stops at the exact crossing of the last closed flux
surface (`tracing.lcfs_times`, `lcfs_positions`, `lcfs_energies`), found by
root finding. With `exterior_field=` (ESSOS coils, a VMEX `VmecExtender` or
`MgridField`, or any batched `xyz -> B`) and `wall=` (a gap in metres, a
`SurfaceClassifier`, or a signed-distance callable, positive inside), the orbit
continues in Cartesian coordinates until it strikes the wall (`wall_times`,
`wall_positions`, `wall_energies`) or comes back inside, where it returns to
flux coordinates (`returns`). `tracing.status` gives each outcome
(`essos.dynamics.VMEC_STATUS`); `trajectories_xyz` and `region` hold the whole
orbit. Loss fractions use the exact wall, or boundary, times. Supplying
`condition` replaces these events; it is evaluated on `(s, theta, phi, ...)`.

## Coil fields

Cartesian traces stop when `stopping_criteria=LevelsetStoppingCriterion(...)`
says they left a prescribed distance from a surface; `tracing.boundary_hits` is
the per-orbit mask. `boundary=` applies to Biot-Savart fields only.
