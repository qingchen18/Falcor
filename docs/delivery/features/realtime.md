# RT0-RT2 single-frame experiments

The RT renderer compares raw single-frame reconstruction, stratified emission and photon footprints. It does not use NRD. The footprint experiment did not establish a quality/performance win; retain it as an experimental comparison rather than a promoted default.

The corresponding feature commit was configured and built as a Release application target and
checked on D3D12 using the delivery smoke suite. Existing Falcor 9.0 binaries and pinned
dependencies were reused. Historical image/performance findings are separate from these
bounded runtime checks.
