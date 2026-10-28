# Q0-Q6 quality experiments

The independent quality renderer supports physical-reference export, camera/path sampling, continuous-surface queries, reconstruction and static sample accumulation. Some modes use spatial or temporal reconstruction. They are retained as experimental comparisons and are not the single-frame game candidate.

The corresponding feature commit was configured and built as a Release application target and
checked on D3D12 using the delivery smoke suite. Existing Falcor 9.0 binaries and pinned
dependencies were reused. Historical image/performance findings are separate from these
bounded runtime checks.
