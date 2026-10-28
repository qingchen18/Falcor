# Receiver coverage and bandwidth selection

v6 adds terminal/auxiliary receiver support and cross-fitted bandwidth selection. This intermediate commit deliberately defaults to reference photon traversal. Shared optimized-path code is present because it shares receiver structures, but the following performance commit activates and verifies the faster preset.

The corresponding feature commit was configured and built as a Release application target and
checked on D3D12 using the delivery smoke suite. Existing Falcor 9.0 binaries and pinned
dependencies were reused. Historical image/performance findings are separate from these
bounded runtime checks.
