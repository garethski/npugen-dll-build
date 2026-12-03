#pragma once
// NPUGen frame generation inside HelixSR Scaler's FSR frame gen.
//
// AMD's FSR frame gen keeps doing everything around the in-between frame (frame pacing, presenting, UI handling,
// menus). NPUGen replaces only the step that draws the in-between frame: FSR hands it a command list, the newest
// real frame and the target to draw into (frameGenerationCallback), and we draw there instead of FSR.
//
// Switched by a file next to the game's .exe, npugen_fg.txt, holding one number (re-read every second, so it can be
// changed while playing):
//   0 or no file   FSR's own in-between frame (NPUGen off)
//   1              50/50 blend of the two real frames (a plumbing test: obvious ghosting means it works)
//   2              game motion vectors only (the "vectors" line in our scores)
//   3              the GPU step (geometry hints as motion; not yet: vectors meanwhile)
//   4              the NPU model: needs the NPUGen NPU helper running on the Claw (run_npugen_npu.bat), which runs the
//                  model on the NPU; without it, or if it misses a frame, that frame falls back to mode 2

#include <d3d12.h>
#include <cstdint>

namespace NpuGen::FG
{
// current mode (0 = off). Cheap: re-reads the file at most once a second.
int Mode();

// Called where FSR's prepare step is recorded, on the game's frame: keeps a 1/4-size copy of the motion vectors
// (in 1/4-size pixels, prev = cur + mv) and the depth as "nearness" (1 = close), for frame frameID.
void Prepare(ID3D12GraphicsCommandList* cl, ID3D12Resource* mv, D3D12_RESOURCE_STATES mvState, ID3D12Resource* depth,
             D3D12_RESOURCE_STATES depthState, uint32_t renderW, uint32_t renderH, uint32_t displayW, uint32_t displayH,
             float mvScaleX, float mvScaleY, bool displayResMV, bool depthInverted, uint64_t frameID);

// Called from FSR's frameGenerationCallback. Returns true when NPUGen drew the in-between frame into `out` (then FSR's
// own frame generation must not run), false to let FSR do it (mode 0, first frame, or anything missing).
// gameQueue: the queue FSR's frame gen runs its in-between frame on when it is not async (HelixSR Scaler's default);
// mode 4 makes it wait there for the NPU's answer.
bool Generate(ID3D12GraphicsCommandList* cl, ID3D12Resource* presentColor, D3D12_RESOURCE_STATES presentState,
              ID3D12Resource* out, D3D12_RESOURCE_STATES outState, uint64_t frameID,
              ID3D12CommandQueue* gameQueue = nullptr);

// FSR frame gen torn down or resized: drop everything (recreated on the next frame).
void Reset();
} // namespace NpuGen::FG
