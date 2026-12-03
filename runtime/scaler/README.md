# NPUGen runtime, built into HelixSR Scaler

HelixSR Scaler (https://github.com/lonewolf0622/HelixSR-Scaler, GPL-3.0, OptiScaler with HelixSR built in) is what sits
in the game on the Claw: it catches the game's upscaler call, runs HLX DLSS / XeSS / FSR, draws the menu, and already
has the layer that presents generated frames. Our frame generation is added to it, so one install gives Helix's
upscalers plus NPUGen frame gen.

We do not keep a copy of their source. The workflow `.github/workflows/runtime.yml`:

1. checks out HelixSR Scaler at the pinned commit (`SCALER_COMMIT`, currently 2.1.0),
2. copies `overlay/` over it (our new files, same paths as in their tree),
3. applies `npugen.patch` if present (the few lines in their files that call ours),
4. builds it exactly as their own workflow does and uploads the package.

Because our code is compiled into a GPL-3.0 program, the runtime is released under GPL-3.0 too.
`helixsr.dll` (the closed upscaling networks) is not built or changed here; the game folder keeps the one it has.
