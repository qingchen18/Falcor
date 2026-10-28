# BSDF-first camera experiments

Add camera-policy ablations including a restricted weighted ideal-transmission path with total internal reflection. This approximation omits non-TIR camera reflection. The result motivated reconnecting the camera work to the cheaper thesis deposition pipeline.

The corresponding feature commit was configured and built as a Release application target and
checked on D3D12 using the delivery smoke suite. Existing Falcor 9.0 binaries and pinned
dependencies were reused. Historical image/performance findings are separate from these
bounded runtime checks.
