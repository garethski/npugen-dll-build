#include "pch.h"
// NPUGen: in-game GPU timing test.
//
// The question: NPUGen's last step is a small full-resolution GPU pass (move the pixels of two real frames along the
// motion the NPU worked out, and blend). It can only be handed to the GPU about 9 ms after the game's frame, when the
// NPU has answered, and by then the game is already busy drawing its next frame. Does our pass get its turn quickly,
// or does it wait behind the game? From a separate program it waited 17 to 49 ms; inside the game it should not.
//
// How to run it: put a file called npugen_gpu_test.txt next to the game's .exe and play. The test waits 3 minutes
// from the game's first frame (or as many seconds as the file says: "300 20" = 5 minutes, then 20 rounds) so loading
// and menus are over, then beeps twice, runs 20 rounds of 5 x 60 frames (6,000 frames: about 2 minutes at 50 fps)
// and beeps three times at the end.
// The result is npugen_gpu_test_result.txt next to the .exe. Delete npugen_gpu_test.txt to switch the test off.
//
// What it does: blocks of 60 frames, taking turns, 20 rounds of
//   0. nothing (the game alone)
//   1. a stand-in for our pass (8 filtered reads per pixel at the screen's resolution, like the real one) handed
//      over 9 ms after the frame on our own compute queue, high priority
//   2. the same on our own ordinary (direct) queue
//   3. the same on our own compute queue, normal priority
//   4. our compute queue, high priority, right at the frame
// Taking turns in short blocks means a change of scene hits every row alike, so the fps cost is the difference to
// the "nothing" blocks either side. (The game's own queue was tested on 1 Dec: 20+ ms, never use it.)
// It only touches textures it made itself.

#include "NpuGenGpuTest.h"

#include <d3d12.h>
#include <d3dcompiler.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace NpuGen
{
namespace
{
const char* kShader = R"(
Texture2D<float4> tA    : register(t0);
Texture2D<float4> tB    : register(t1);
Texture2D<float4> tFlow : register(t2);
Texture2D<float>  tMask : register(t3);
RWTexture2D<float4> uOut : register(u0);
SamplerState sLin : register(s0);
cbuffer CB : register(b0) { uint2 size; float2 inv; };
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= size.x || id.y >= size.y)
        return;
    float2 uv = (float2(id.xy) + 0.5) * inv;
    float4 f = clamp(tFlow.SampleLevel(sLin, uv, 0), -1.0, 1.0) * 0.01;
    float m = saturate(tMask.SampleLevel(sLin, uv, 0));
    float3 a = 0, b = 0;
    [unroll] for (int i = 0; i < 4; i++)
    {
        float2 o = (float2(i & 1, i >> 1) - 0.5) * inv;
        a += tA.SampleLevel(sLin, uv + f.xy + o, 0).rgb;
        b += tB.SampleLevel(sLin, uv + f.zw + o, 0).rgb;
    }
    uOut[id.xy] = float4(lerp(b, a, m) * 0.25, 1);
}
)";

constexpr double kWarmupSecondsDefault = 300.0;
constexpr int kFramesPerBlock = 60;
constexpr int kMaxRounds = 60;
int g_rounds = 20;           // the flag file's second number, if any ("300 20" = 5 min warm-up, 20 rounds)

struct Phase
{
    int set;        // which queue set (-1 = no work)
    double delayMs; // how long after the frame the pass is handed over
    const char* label;
};
const Phase kPhases[] = {
    { -1, 0.0, "nothing (game alone)" },
    { 0, 9.0, "9 ms after, our compute queue, high priority" },
    { 2, 9.0, "9 ms after, our own ordinary queue" },
    { 1, 9.0, "9 ms after, our compute queue, normal priority" },
    { 0, 0.0, "at the frame, our compute queue, high priority" },
};
constexpr int kAllPhases = (int) (sizeof(kPhases) / sizeof(kPhases[0]));
constexpr int kMaxBlocks = kAllPhases * kMaxRounds;
int g_phases = kAllPhases;   // the flag file's third number: use only the first N rows ("300 40 2" = nothing / ours)
#define kPhaseCount g_phases
#define kRounds g_rounds
#define kBlocks (kPhaseCount * g_rounds)
constexpr int kSetCount = 3;

struct QueueSet
{
    ID3D12CommandQueue* queue = nullptr;
    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* list = nullptr;
    ID3D12Fence* fence = nullptr;
    UINT64 fenceValue = 0;
};

template <class T> void Rel(T*& p)
{
    if (p)
    {
        p->Release();
        p = nullptr;
    }
}

struct Test
{
    ID3D12Device* dev = nullptr;
    ID3D12CommandQueue* gameQueue = nullptr;
    unsigned w = 0, h = 0;

    ID3D12RootSignature* rs = nullptr;
    ID3D12PipelineState* pso = nullptr;
    ID3D12DescriptorHeap* heap = nullptr;
    ID3D12Resource* texA = nullptr;
    ID3D12Resource* texB = nullptr;
    ID3D12Resource* texFlow = nullptr;
    ID3D12Resource* texMask = nullptr;
    ID3D12Resource* texOut = nullptr;
    QueueSet sets[kSetCount];
    HANDLE frameEvent = nullptr;
    HANDLE doneEvent = nullptr;
    std::string error;

    // written by the game's present thread
    std::atomic<LONGLONG> lastPresentQpc { 0 };
    std::atomic<int> phase { 0 };
    std::atomic<bool> finish { false };
    std::vector<double> frameMs[kAllPhases];
    double blockSum[kMaxBlocks] = {};
    int blockN[kMaxBlocks] = {};
    // written by the worker
    std::vector<double> passMs[kAllPhases];  // hand-over to finished
    std::vector<double> afterMs[kAllPhases]; // the frame to finished
    int stuck[kAllPhases] = {};
    // every frame, for the NPU + GPU test: when, which block and row, was the NPU test running, frame time
    struct FrameRec
    {
        float t, ms;
        short block, row;
        char npu;
    };
    std::vector<FrameRec> frames;
};

std::atomic<int> g_state { 0 }; // 0 not checked, 1 off, 2 waiting for warm-up, 3 running, 4 done
Test* g_test = nullptr;
LONGLONG g_qpf = 1;
LONGLONG g_prevPresent = 0;
LONGLONG g_firstPresent = 0;
double g_warmupSeconds = kWarmupSecondsDefault;
int g_frameInBlock = 0;
HANDLE g_npuEvent = nullptr;      // set by npu_load_test.py while it is running the model on the NPU
int g_npuLook = 0;
LONGLONG g_testStart = 0;

LONGLONG Qpc()
{
    LARGE_INTEGER v;
    QueryPerformanceCounter(&v);
    return v.QuadPart;
}

double Ms(LONGLONG ticks) { return 1000.0 * (double) ticks / (double) g_qpf; }

std::wstring ExeDir()
{
    wchar_t buf[2048];
    DWORD n = GetModuleFileNameW(nullptr, buf, 2048);
    std::wstring p(buf, n);
    size_t s = p.find_last_of(L"\\/");
    return s == std::wstring::npos ? L"." : p.substr(0, s);
}

std::string ExeName()
{
    char buf[2048];
    DWORD n = GetModuleFileNameA(nullptr, buf, 2048);
    std::string p(buf, n);
    size_t s = p.find_last_of("\\/");
    return s == std::string::npos ? p : p.substr(s + 1);
}

void Beeps(int freq, int ms, int count)
{
    std::thread([=] {
        for (int i = 0; i < count; i++)
        {
            Beep(freq, ms);
            Sleep(70);
        }
    }).detach();
}

ID3D12Resource* MakeTex(ID3D12Device* dev, unsigned w, unsigned h, DXGI_FORMAT f, bool uav)
{
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = f;
    d.SampleDesc.Count = 1;
    d.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource* r = nullptr;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                            uav ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                                                : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                            nullptr, IID_PPV_ARGS(&r))))
        return nullptr;
    return r;
}

bool MakeSet(Test& t, int i, D3D12_COMMAND_LIST_TYPE type, int priority, ID3D12CommandQueue* existing)
{
    QueueSet& s = t.sets[i];
    if (existing)
    {
        s.queue = existing;
        s.queue->AddRef();
    }
    else
    {
        D3D12_COMMAND_QUEUE_DESC qd = {};
        qd.Type = type;
        qd.Priority = priority;
        if (FAILED(t.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&s.queue))))
            return false;
    }
    if (FAILED(t.dev->CreateCommandAllocator(type, IID_PPV_ARGS(&s.alloc))))
        return false;
    if (FAILED(t.dev->CreateCommandList(0, type, s.alloc, nullptr, IID_PPV_ARGS(&s.list))))
        return false;
    s.list->Close();
    if (FAILED(t.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&s.fence))))
        return false;
    return true;
}

bool Init(Test& t)
{
    using PfnCompile = HRESULT(WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR,
                                        UINT, UINT, ID3DBlob**, ID3DBlob**);
    using PfnSerialize = HRESULT(WINAPI*)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**,
                                          ID3DBlob**);
    HMODULE dc = LoadLibraryW(L"d3dcompiler_47.dll");
    HMODULE d12 = GetModuleHandleW(L"d3d12.dll");
    auto compile = dc ? (PfnCompile) GetProcAddress(dc, "D3DCompile") : nullptr;
    auto serialize = d12 ? (PfnSerialize) GetProcAddress(d12, "D3D12SerializeRootSignature") : nullptr;
    if (!compile || !serialize)
    {
        t.error = "d3dcompiler_47.dll or d3d12.dll not available";
        return false;
    }
    ID3DBlob* cs = nullptr;
    ID3DBlob* errors = nullptr;
    if (FAILED(compile(kShader, strlen(kShader), "NpuGenGpuTest", nullptr, nullptr, "main", "cs_5_0",
                       D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &cs, &errors)))
    {
        t.error = "shader did not compile: ";
        if (errors)
            t.error += std::string((const char*) errors->GetBufferPointer(), errors->GetBufferSize());
        Rel(errors);
        return false;
    }
    Rel(errors);

    D3D12_DESCRIPTOR_RANGE ranges[2] = {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = 4;
    ranges[0].OffsetInDescriptorsFromTableStart = 0;
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[1].NumDescriptors = 1;
    ranges[1].OffsetInDescriptorsFromTableStart = 4;
    D3D12_ROOT_PARAMETER params[2] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[0].DescriptorTable.NumDescriptorRanges = 2;
    params[0].DescriptorTable.pDescriptorRanges = ranges;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[1].Constants.Num32BitValues = 4;
    D3D12_STATIC_SAMPLER_DESC samp = {};
    samp.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    samp.AddressU = samp.AddressV = samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.MaxLOD = D3D12_FLOAT32_MAX;
    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.NumParameters = 2;
    rsd.pParameters = params;
    rsd.NumStaticSamplers = 1;
    rsd.pStaticSamplers = &samp;
    ID3DBlob* rsBlob = nullptr;
    HRESULT hr = serialize(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsBlob, &errors);
    Rel(errors);
    if (SUCCEEDED(hr))
        hr = t.dev->CreateRootSignature(0, rsBlob->GetBufferPointer(), rsBlob->GetBufferSize(), IID_PPV_ARGS(&t.rs));
    Rel(rsBlob);
    if (FAILED(hr))
    {
        Rel(cs);
        t.error = "root signature failed";
        return false;
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = t.rs;
    pd.CS.pShaderBytecode = cs->GetBufferPointer();
    pd.CS.BytecodeLength = cs->GetBufferSize();
    hr = t.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&t.pso));
    Rel(cs);
    if (FAILED(hr))
    {
        t.error = "pipeline state failed";
        return false;
    }

    unsigned qw = (t.w + 3) / 4, qh = (t.h + 3) / 4;
    t.texA = MakeTex(t.dev, t.w, t.h, DXGI_FORMAT_R16G16B16A16_FLOAT, false);
    t.texB = MakeTex(t.dev, t.w, t.h, DXGI_FORMAT_R16G16B16A16_FLOAT, false);
    t.texFlow = MakeTex(t.dev, qw, qh, DXGI_FORMAT_R16G16B16A16_FLOAT, false);
    t.texMask = MakeTex(t.dev, qw, qh, DXGI_FORMAT_R16_FLOAT, false);
    t.texOut = MakeTex(t.dev, t.w, t.h, DXGI_FORMAT_R16G16B16A16_FLOAT, true);
    if (!t.texA || !t.texB || !t.texFlow || !t.texMask || !t.texOut)
    {
        t.error = "could not make the test textures";
        return false;
    }
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = 5;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(t.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&t.heap))))
    {
        t.error = "descriptor heap failed";
        return false;
    }
    UINT inc = t.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE hnd = t.heap->GetCPUDescriptorHandleForHeapStart();
    ID3D12Resource* srvs[4] = { t.texA, t.texB, t.texFlow, t.texMask };
    for (int i = 0; i < 4; i++)
    {
        t.dev->CreateShaderResourceView(srvs[i], nullptr, hnd);
        hnd.ptr += inc;
    }
    t.dev->CreateUnorderedAccessView(t.texOut, nullptr, nullptr, hnd);

    if (!MakeSet(t, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_PRIORITY_HIGH, nullptr) ||
        !MakeSet(t, 1, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL, nullptr) ||
        !MakeSet(t, 2, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL, nullptr))
    {
        t.error = "could not make the command queues";
        return false;
    }
    t.doneEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    return t.doneEvent != nullptr;
}

void Cleanup(Test& t)
{
    for (auto& s : t.sets)
    {
        Rel(s.fence);
        Rel(s.list);
        Rel(s.alloc);
        Rel(s.queue);
    }
    Rel(t.heap);
    Rel(t.texA);
    Rel(t.texB);
    Rel(t.texFlow);
    Rel(t.texMask);
    Rel(t.texOut);
    Rel(t.pso);
    Rel(t.rs);
    if (t.doneEvent)
        CloseHandle(t.doneEvent);
    t.doneEvent = nullptr;
    Rel(t.gameQueue);
    Rel(t.dev);
}

double Pct(std::vector<double> v, double q)
{
    if (v.empty())
        return 0.0;
    std::sort(v.begin(), v.end());
    double pos = q * (double) (v.size() - 1);
    size_t i = (size_t) pos;
    double f = pos - (double) i;
    return i + 1 < v.size() ? v[i] * (1 - f) + v[i + 1] * f : v[i];
}

void WriteReport(Test& t)
{
    std::wstring path = ExeDir() + L"\\npugen_gpu_test_result.txt";
    FILE* f = _wfopen(path.c_str(), L"w");
    if (!f)
        return;
    SYSTEMTIME st;
    GetLocalTime(&st);
    fprintf(f, "NPUGen GPU timing test 2 | %04d-%02d-%02d %02d:%02d | %s | %ux%u | %d rounds of %d-frame blocks | "
               "started %.0f s after the first frame\n", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute,
            ExeName().c_str(), t.w, t.h, kRounds, kFramesPerBlock, g_warmupSeconds);
    if (!t.error.empty())
    {
        fprintf(f, "The test could not run: %s\n", t.error.c_str());
        fclose(f);
        return;
    }
    fprintf(f, "\nOur pass, from hand-over to finished (ms): typical / 95%% / 99%% / worst | from the frame to "
               "finished, typical / 99%% | runs | game frame time typical / 99%% (fps)\n");
    for (int p = 0; p < kPhaseCount; p++)
    {
        double ft = Pct(t.frameMs[p], 0.5), ft99 = Pct(t.frameMs[p], 0.99);
        if (kPhases[p].set < 0)
            fprintf(f, "  %-50s %47s | %4s | %6.2f / %6.2f (%.1f fps)\n", kPhases[p].label, "", "",
                    ft, ft99, ft > 0 ? 1000.0 / ft : 0.0);
        else
        {
            auto& v = t.passMs[p];
            double worst = v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
            fprintf(f, "  %-50s %6.2f / %6.2f / %6.2f / %6.2f | %6.2f / %6.2f | %4d%s | %6.2f / %6.2f (%.1f fps)\n",
                    kPhases[p].label, Pct(v, 0.5), Pct(v, 0.95), Pct(v, 0.99), worst, Pct(t.afterMs[p], 0.5),
                    Pct(t.afterMs[p], 0.99), (int) v.size(), t.stuck[p] ? " (some never finished in 1 s)" : "", ft,
                    ft99, ft > 0 ? 1000.0 / ft : 0.0);
        }
    }
    // fps cost: each block against the "nothing" blocks just before and after it (same scene, same moment)
    fprintf(f, "\nCost to the game, each block against the 'nothing' blocks either side (average of %d rounds):\n",
            kRounds);
    for (int p = 1; p < kPhaseCount; p++)
    {
        double dms = 0, dfps = 0, ref_fps = 0;
        int n = 0;
        for (int r = 0; r < kRounds; r++)
        {
            int b = r * kPhaseCount + p;
            double ref = 0;
            int nr = 0;
            for (int bn : { r * kPhaseCount, (r + 1) * kPhaseCount })
                if (bn < kBlocks && t.blockN[bn] > 0)
                {
                    ref += t.blockSum[bn] / t.blockN[bn];
                    nr++;
                }
            if (!nr || t.blockN[b] == 0)
                continue;
            ref /= nr;
            double ms = t.blockSum[b] / t.blockN[b];
            dms += ms - ref;
            dfps += 1000.0 / ref - 1000.0 / ms;
            ref_fps += 1000.0 / ref;
            n++;
        }
        if (n)
            fprintf(f, "  %-50s %+6.2f ms per frame, %+5.1f fps lost (game alone: %.1f fps)\n", kPhases[p].label,
                    dms / n, dfps / n, ref_fps / n);
    }
    int nNpu = 0;
    for (auto& r : t.frames)
        nNpu += r.npu;
    if (nNpu > 0)
    {
        fprintf(f, "\nWith the NPU test (npu_load_test.py) switching on and off: plain averages, game frame time (ms)\n");
        fprintf(f, "  %-50s %12s %12s\n", "", "NPU off", "NPU on");
        for (int p = 0; p < kPhaseCount; p++)
        {
            double sum[2] = {}, n[2] = {};
            for (auto& r : t.frames)
                if (r.row == p)
                {
                    sum[(int) r.npu] += r.ms;
                    n[(int) r.npu] += 1;
                }
            fprintf(f, "  %-50s %7.2f (%4.0f) %7.2f (%4.0f)\n", kPhases[p].label, n[0] ? sum[0] / n[0] : 0.0, n[0],
                    n[1] ? sum[1] / n[1] : 0.0, n[1]);
        }
        fprintf(f, "  (frames counted in brackets; Claude works out the fair numbers from npugen_gpu_test_frames.csv)\n");
    }
    {
        std::wstring cpath = ExeDir() + L"\\npugen_gpu_test_frames.csv";
        FILE* c = _wfopen(cpath.c_str(), L"w");
        if (c)
        {
            fprintf(c, "t_ms,block,row,npu,frame_ms\n");
            for (auto& r : t.frames)
                fprintf(c, "%.1f,%d,%d,%d,%.3f\n", r.t, r.block, r.row, (int) r.npu, r.ms);
            fclose(c);
        }
    }
    fprintf(f, "\nGame frame time per block (ms), round by round:\n");
    for (int r = 0; r < kRounds; r++)
    {
        fprintf(f, "  round %d:", r + 1);
        for (int p = 0; p < kPhaseCount; p++)
        {
            int b = r * kPhaseCount + p;
            fprintf(f, " %6.2f", t.blockN[b] ? t.blockSum[b] / t.blockN[b] : 0.0);
        }
        fprintf(f, "\n");
    }
    fprintf(f, "\nDone. Tell Claude.\n");
    fclose(f);
}

void Worker(Test* tp)
{
    Test& t = *tp;
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    if (Init(t))
    {
        struct CB
        {
            UINT w, h;
            float iw, ih;
        } cb = { t.w, t.h, 1.0f / (float) t.w, 1.0f / (float) t.h };
        LONGLONG lastSeen = 0;
        while (!t.finish.load())
        {
            WaitForSingleObject(t.frameEvent, 200);
            if (t.finish.load())
                break;
            int blk = t.phase.load();
            int p = blk % kPhaseCount;
            LONGLONG tf = t.lastPresentQpc.load();
            if (p < 0 || p >= kPhaseCount || kPhases[p].set < 0 || tf == lastSeen)
                continue;
            lastSeen = tf;
            LONGLONG target = tf + (LONGLONG) (kPhases[p].delayMs * (double) g_qpf / 1000.0);
            double waitMs = Ms(target - Qpc());
            if (waitMs > 3.0)
                Sleep((DWORD) (waitMs - 2.0));
            while (Qpc() < target)
                YieldProcessor();

            QueueSet& s = t.sets[kPhases[p].set];
            if (FAILED(s.alloc->Reset()) || FAILED(s.list->Reset(s.alloc, t.pso)))
            {
                t.error = "command list reset failed";
                break;
            }
            s.list->SetDescriptorHeaps(1, &t.heap);
            s.list->SetComputeRootSignature(t.rs);
            s.list->SetComputeRootDescriptorTable(0, t.heap->GetGPUDescriptorHandleForHeapStart());
            s.list->SetComputeRoot32BitConstants(1, 4, &cb, 0);
            s.list->Dispatch((t.w + 7) / 8, (t.h + 7) / 8, 1);
            s.list->Close();
            ID3D12CommandList* lists[1] = { s.list };
            LONGLONG t0 = Qpc();
            s.queue->ExecuteCommandLists(1, lists);
            s.queue->Signal(s.fence, ++s.fenceValue);
            s.fence->SetEventOnCompletion(s.fenceValue, t.doneEvent);
            DWORD w = WaitForSingleObject(t.doneEvent, 1000);
            LONGLONG t1 = Qpc();
            if (w != WAIT_OBJECT_0)
            {
                t.stuck[p]++;
                // do not reuse the allocator before the GPU is done with it
                while (s.fence->GetCompletedValue() < s.fenceValue && !t.finish.load())
                    Sleep(5);
            }
            t.passMs[p].push_back(Ms(t1 - t0));
            t.afterMs[p].push_back(Ms(t1 - tf));
        }
        // let anything still running finish before the objects go
        for (auto& s : t.sets)
            if (s.fence && s.queue)
                for (int i = 0; i < 200 && s.fence->GetCompletedValue() < s.fenceValue; i++)
                    Sleep(5);
    }
    WriteReport(t);
    Cleanup(t);
    Beeps(1400, 120, 3);
    g_state = 4;
}
} // namespace

void GpuTestOnPresent(ID3D12Device* device, ID3D12CommandQueue* gameQueue, unsigned width, unsigned height)
{
    int st = g_state.load();
    if (st == 1 || st == 4)
        return;
    if (st == 0)
    {
        std::wstring flag = ExeDir() + L"\\npugen_gpu_test.txt";
        bool on = GetFileAttributesW(flag.c_str()) != INVALID_FILE_ATTRIBUTES;
        if (on)
        {
            FILE* ff = _wfopen(flag.c_str(), L"r");
            double sec = 0;
            int rounds = 0, phases = 0;
            if (ff)
            {
                if (fscanf(ff, "%lf", &sec) == 1 && sec >= 0 && sec < 3600)
                    g_warmupSeconds = sec;
                if (fscanf(ff, "%d", &rounds) == 1 && rounds >= 2 && rounds <= kMaxRounds)
                    g_rounds = rounds;
                if (fscanf(ff, "%d", &phases) == 1 && phases >= 2 && phases <= kAllPhases)
                    g_phases = phases;
                fclose(ff);
            }
        }
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        g_qpf = f.QuadPart ? f.QuadPart : 1;
        g_state = on ? 2 : 1;
        return;
    }
    if (!device || !gameQueue || width < 64 || height < 64)
        return;
    LONGLONG now = Qpc();
    if (st == 2)
    {
        if (!g_firstPresent)
            g_firstPresent = now;
        if (Ms(now - g_firstPresent) < g_warmupSeconds * 1000.0)
            return;
        g_test = new Test();
        g_test->dev = device;
        device->AddRef();
        g_test->gameQueue = gameQueue;
        gameQueue->AddRef();
        g_test->w = width;
        g_test->h = height;
        g_test->frameEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        for (int p = 0; p < kPhaseCount; p++)
        {
            g_test->frameMs[p].reserve(kRounds * kFramesPerBlock + 8);
            g_test->passMs[p].reserve(kRounds * kFramesPerBlock + 8);
            g_test->afterMs[p].reserve(kRounds * kFramesPerBlock + 8);
        }
        g_prevPresent = now;
        g_frameInBlock = 0;
        g_testStart = now;
        g_test->frames.reserve(kRounds * kPhaseCount * kFramesPerBlock + 64);
        g_state = 3;
        Beeps(1100, 120, 2);
        std::thread(Worker, g_test).detach();
        return;
    }
    // running
    Test& t = *g_test;
    int b = t.phase.load();
    if (!g_npuEvent && (g_npuLook++ % 60) == 0)
        g_npuEvent = OpenEventW(SYNCHRONIZE, FALSE, L"Local\\NPUGen_NPU_On");
    bool npu = g_npuEvent && WaitForSingleObject(g_npuEvent, 0) == WAIT_OBJECT_0;
    if (b < kBlocks && g_frameInBlock > 0)     // the first frame of a block still belongs to the one before
    {
        double ms = Ms(now - g_prevPresent);
        t.frameMs[b % kPhaseCount].push_back(ms);
        t.blockSum[b] += ms;
        t.blockN[b]++;
        t.frames.push_back({ (float) Ms(now - g_testStart), (float) ms, (short) b, (short) (b % kPhaseCount), (char) npu });
    }
    g_prevPresent = now;
    if (++g_frameInBlock >= kFramesPerBlock)
    {
        g_frameInBlock = 0;
        b++;
        if (b >= kBlocks)
        {
            t.finish = true;
            SetEvent(t.frameEvent);
            g_state = 5; // the worker writes the result and sets 4
            return;
        }
        t.phase = b;
    }
    t.lastPresentQpc = now;
    SetEvent(t.frameEvent);
}
} // namespace NpuGen
