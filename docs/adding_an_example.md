# Add an impact example

1. Start with [E01](../src/crashbench/sims/examples/e01_square_tube_axial.py). Give the subclass a unique plan code and stable directory `name`. Decorate it with `@register_example` and import its module in `sims/examples/__init__.py` so registration happens on discovery.
2. Define `ParamSpace(code, ranges)` in physical units. Check `ood_axes` against the intended extrapolation policy. Set `mass` and `velocity` to constants or `None` for sampled values. Set `end_time` in ms, overriding `termination` only for parameter-dependent duration.
3. In `build`, call `parameters`, construct `Model(self.name, validated)` and return it without writing. Preserve part 2 for the impactor. Use shared meshers and materials. `generate` passes resolved settings to the keyword writer.
4. Add a simulation YAML with `example` and `params`. For planned studies update sampling counts, split logic, contact cases and any example-specific inspection or dataset features. Generate a candidate CSV with `write_plan(path)` away from the active plan.
5. Test midpoint, bounds, invalid inputs, connectivity, contact sets and sidecar metadata. Compare against an independently approved deck before accepting native results. Never change an existing plan ID to mean a different assembly.
