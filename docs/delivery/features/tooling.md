# Measurement and diagnostics

Fixed seeds, explicit HDR/resource capture, GPU pass timing, camera motion and fresh-photon control are independently exposed. The UI reports FPS and frame time. GPU timings exclude application work outside measured passes. Raw captures and executable outputs are intentionally excluded from Git.

The corresponding feature commit was configured and built as a Release application target and
checked on D3D12 using the delivery smoke suite. Existing Falcor 9.0 binaries and pinned
dependencies were reused. Historical image/performance findings are separate from these
bounded runtime checks.
