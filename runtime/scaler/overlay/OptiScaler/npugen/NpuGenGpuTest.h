#pragma once
// NPUGen: in-game GPU timing test. See NpuGenGpuTest.cpp.
struct ID3D12Device;
struct ID3D12CommandQueue;

namespace NpuGen
{
// Call once per presented frame (DX12). Does nothing unless npugen_gpu_test.txt sits next to the game's exe.
void GpuTestOnPresent(ID3D12Device* device, ID3D12CommandQueue* gameQueue, unsigned width, unsigned height);
} // namespace NpuGen
