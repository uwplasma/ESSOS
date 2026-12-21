"""Fit three order-three coils to a fixed near-axis target."""

from _fixed_axis import fit, plot_fit, read_case, setup

target, case = read_case("fixed_axis.toml", "quick")
axis, coils, evaluate = setup(order=case["order"], **target)
fitted, metrics = fit(coils, evaluate, case["budget"], case["tolerance"])
print(metrics)
plot_fit(axis, coils, fitted, metrics, "nearaxis_opt.png")
