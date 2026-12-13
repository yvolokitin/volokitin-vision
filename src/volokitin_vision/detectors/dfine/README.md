# D-FINE · planned

No weights, inference or training integration yet. A future adapter must implement
`BatchDetector` or `FrameDetector`, expose the dataset ID to head mapping, and
invert its own padding and scaling exactly once. Validate its license, checkpoint
loader, detection cap and preprocessing against the reference before benchmarking.
