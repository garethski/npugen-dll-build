#include "pch.h"
// NPUGen frame generation inside HelixSR Scaler's FSR frame gen. See NpuGenFG.h.

#include "NpuGenFG.h"

#include <d3d12.h>
#include <d3dcompiler.h>
#include <windows.h>

#include <atomic>
#include <cstdarg>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace NpuGen::FG
{
namespace
{
constexpr int kRing = 4;   // frames in flight we keep motion for
constexpr int kDescPerSlot = 8;

// mode 4: the NPU model (v0.2/v0.3 export: input 20 x 320 x 480 at 1/4 of 1920x1200, padded; output 20 x 160 x 240,
// unfolded on the GPU into 5 x 320 x 480: two motion fields and the blend mask). 16-bit numbers both ways.
constexpr UINT kInW = 480, kInH = 320, kInC = 20, kOutW = 240, kOutH = 160, kOutC = 20;
constexpr UINT64 kInBytes = (UINT64) kInC * kInH * kInW * 2;
constexpr UINT64 kOutBytes = (UINT64) kOutC * kOutH * kOutW * 2;
constexpr UINT64 kShmHdr = 64;
constexpr UINT64 kShmBytes = kShmHdr + kInBytes + kOutBytes;
const wchar_t* kShmName = L"Local\\NPUGen_NPU_SHM";
const wchar_t* kEvInName = L"Local\\NPUGen_NPU_In";
const wchar_t* kEvOutName = L"Local\\NPUGen_NPU_Out";
// shared memory header (the helper, npugen_npu_helper.py, uses the same layout)
struct ShmHdr
{
    uint32_t magic;          // 'NPUG'
    uint32_t version;        // 1
    uint64_t frameIn;        // written by the game: inputs for this frame are in place
    uint64_t frameOut;       // written by the helper: answer for this frame is in place
    uint64_t heartbeatMs;    // written by the helper (GetTickCount64) every loop, so the game knows it is there
    float inferMs;           // helper: last NPU time
    uint32_t status;         // helper: 1 = model loaded and running
};

// ---------------------------------------------------------------------------------------------------- shaders
// Prepare: render-size depth and motion -> 1/4 display size, like the capture plugin (closest surface in a 3x3
// neighbourhood decides which motion vector a spot gets). Motion in 1/4-size pixels, prev = cur + mv.
const char* kPrepare = R"(
Texture2D<float>  tDepth : register(t0);
Texture2D<float4> tMV    : register(t1);
RWTexture2D<float2> uMV   : register(u0);
RWTexture2D<float>  uNear : register(u1);
cbuffer CB : register(b0)
{
    uint2 auxSize; uint2 depthSize;
    uint2 mvSize;  float2 mvToAux;     // motion vector * mvToAux = 1/4-size pixels
    uint inverted; uint3 pad;
};
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= auxSize.x || id.y >= auxSize.y)
        return;
    float2 rd = float2(depthSize) / float2(auxSize);
    float best = inverted ? -1e30 : 1e30;
    uint2 bq = uint2(0, 0);
    [unroll] for (int j = 0; j < 3; j++)
    [unroll] for (int i = 0; i < 3; i++)
    {
        float2 p = (float2(id.xy) + (float2(i, j) + 0.5) / 3.0) * rd;
        uint2 q = min(uint2(p), depthSize - 1);
        float d = tDepth.Load(int3(q, 0));
        bool closer = inverted ? (d > best) : (d < best);
        if (closer) { best = d; bq = q; }
    }
    float2 mp = (float2(bq) + 0.5) * float2(mvSize) / float2(depthSize);
    uint2 mq = min(uint2(mp), mvSize - 1);
    float2 v = tMV.Load(int3(mq, 0)).xy * mvToAux;
    if (any(isnan(v)) || any(abs(v) > float2(auxSize)))   // nonsense vectors (Control: 23,000 px) count as none
        v = 0;
    uMV[id.xy] = v;
    uNear[id.xy] = inverted ? best : 1.0 - best;
}
)";

// Generate: the in-between frame at display size. mode 1 = plain blend, 2 = game motion vectors (half-way each way).
const char* kGenerate = R"(
Texture2D<float4> tA : register(t0);          // previous real frame
Texture2D<float4> tB : register(t1);          // newest real frame
RWTexture2D<float2> uMV   : register(u0);     // 1/4-size motion of the newest frame (read only here)
RWTexture2D<float>  uNear : register(u1);
RWTexture2D<float4> uOut  : register(u2);
SamplerState sLin : register(s0);
cbuffer CB : register(b0)
{
    uint2 size; uint2 auxSize;
    float2 invSize; uint mode; uint pad;
};
float2 mvAt(float2 p)                          // bilinear read of the 1/4-size motion at display pixel p
{
    float2 q = (p + 0.5) * float2(auxSize) / float2(size) - 0.5;
    int2 i0 = int2(floor(q));
    float2 f = q - float2(i0);
    int2 mx = int2(auxSize) - 1;
    float2 a = uMV[clamp(i0, 0, mx)];
    float2 b = uMV[clamp(i0 + int2(1, 0), 0, mx)];
    float2 c = uMV[clamp(i0 + int2(0, 1), 0, mx)];
    float2 d = uMV[clamp(i0 + int2(1, 1), 0, mx)];
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= size.x || id.y >= size.y)
        return;
    float2 uv = (float2(id.xy) + 0.5) * invSize;
    float4 o;
    if (mode == 1)
        o = 0.5 * (tA.SampleLevel(sLin, uv, 0) + tB.SampleLevel(sLin, uv, 0));
    else
    {
        float2 mv = mvAt(float2(id.xy)) * float2(size) / float2(auxSize);   // display pixels
        float2 h = 0.5 * mv * invSize;
        o = 0.5 * (tA.SampleLevel(sLin, uv + h, 0) + tB.SampleLevel(sLin, uv - h, 0));
    }
    uOut[id.xy] = float4(o.rgb, 1);
}
)";

// Mode 4, step 1: the NPU's 20 inputs at 1/4 display size, exactly as training builds them (train_v2.forward_frame2):
// both frames, both frames moved half-way along the game's motion, their difference, the motion / 16, nearness, and
// the GPU step's 4 hints (zero for now: "no suggestion", a case the model saw in training). Everything - 0.5, packed as
// 16-bit numbers, channel by channel, padded to 480 x 320 by repeating the last row / column (as the export does).
const char* kInputs = R"(
Texture2D<float4> tA : register(t0);          // previous real frame (display size)
Texture2D<float4> tB : register(t1);          // newest real frame
RWTexture2D<float2> uMV   : register(u0);     // 1/4-size motion of the newest frame, prev = cur + mv, 1/4 px
RWTexture2D<float>  uNear : register(u1);
RWByteAddressBuffer uIn   : register(u2);
SamplerState sLin : register(s0);
cbuffer CB : register(b0)
{
    uint2 size; uint2 auxSize;
    float2 invSize; uint inW; uint inH;
};
float3 box(Texture2D<float4> t, float2 c4)    // the 4x4 display block around 1/4-size position c4 (pixel centre = x + 0.5)
{
    float2 p = c4 * 4.0;
    float3 s = 0;
    [unroll] for (int j = 0; j < 2; j++)
    [unroll] for (int i = 0; i < 2; i++)
        s += t.SampleLevel(sLin, (p + float2(i ? 1.0 : -1.0, j ? 1.0 : -1.0)) * invSize, 0).rgb;
    return saturate(s * 0.25);
}
void inputsAt(uint2 q, out float v[20])
{
    uint2 a = min(q, auxSize - 1);
    float2 c4 = float2(a) + 0.5;
    float2 mv = uMV[a];
    float3 ca = box(tA, c4), cb = box(tB, c4);
    float3 wa = box(tA, c4 + 0.5 * mv), wb = box(tB, c4 - 0.5 * mv);
    float d = dot(abs(wa - wb), 1.0 / 3.0);
    v[0] = ca.r; v[1] = ca.g; v[2] = ca.b; v[3] = cb.r; v[4] = cb.g; v[5] = cb.b;
    v[6] = wa.r; v[7] = wa.g; v[8] = wa.b; v[9] = wb.r; v[10] = wb.g; v[11] = wb.b;
    v[12] = d; v[13] = mv.x / 16.0; v[14] = mv.y / 16.0; v[15] = uNear[a];
    v[16] = 0; v[17] = 0; v[18] = 0; v[19] = 0;
}
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint x0 = id.x * 2;
    if (x0 >= inW || id.y >= inH)
        return;
    float v0[20], v1[20];
    inputsAt(uint2(x0, id.y), v0);
    inputsAt(uint2(x0 + 1, id.y), v1);
    [unroll] for (uint c = 0; c < 20; c++)
    {
        uint lo = f32tof16(v0[c] - 0.5), hi = f32tof16(v1[c] - 0.5);
        uIn.Store(((c * inH + id.y) * inW + x0) * 2, lo | (hi << 16));
    }
}
)";

// Mode 4, step 2: the in-between frame from the NPU's answer. The answer (20 x 160 x 240) is unfolded on the fly into
// 5 numbers per 1/4-size spot (PixelShuffle 2): corrections to the two half-way motions (x4) and the blend mask;
// these are scaled up to display size smoothly, then both real frames are moved and blended (train_v2.forward_frame2).
const char* kGenerate4 = R"(
Texture2D<float4> tA : register(t0);
Texture2D<float4> tB : register(t1);
ByteAddressBuffer tY : register(t2);           // the NPU's answer, 16-bit, plus a "valid" word after it
RWTexture2D<float2> uMV   : register(u0);
RWTexture2D<float>  uNear : register(u1);
RWTexture2D<float4> uOut  : register(u2);
SamplerState sLin : register(s0);
cbuffer CB : register(b0)
{
    uint2 size; uint2 auxSize;
    float2 invSize; uint outW; uint outH;
    uint validOffset; uint inW; uint inH; uint pad;
};
float yv(uint c, uint y, uint x)
{
    uint idx = (c * outH + y) * outW + x;
    uint w = tY.Load((idx >> 1) * 4);
    return f16tof32((idx & 1) ? (w >> 16) : (w & 0xFFFF));
}
float u(uint ch, int2 q)                        // unfolded answer, channel 0..4, at 1/4-size spot q
{
    q = clamp(q, int2(0, 0), int2(inW - 1, inH - 1));
    return yv(ch * 4 + (q.y & 1) * 2 + (q.x & 1), q.y >> 1, q.x >> 1);
}
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= size.x || id.y >= size.y)
        return;
    float2 uv = (float2(id.xy) + 0.5) * invSize;
    bool valid = tY.Load(validOffset) == 1;
    float2 q = (float2(id.xy) + 0.5) * float2(auxSize) / float2(size) - 0.5;
    int2 i0 = int2(floor(q));
    float2 f = q - float2(i0);
    float2 fA = 0, fB = 0;
    float m = 0;
    [unroll] for (int j = 0; j < 2; j++)
    [unroll] for (int i = 0; i < 2; i++)
    {
        int2 n = i0 + int2(i, j);
        float w = (i ? f.x : 1 - f.x) * (j ? f.y : 1 - f.y);
        float2 mv = uMV[clamp(n, int2(0, 0), int2(auxSize) - 1)];
        float4 dF = valid ? 4.0 * float4(u(0, n), u(1, n), u(2, n), u(3, n)) : 0;
        fA += w * (0.5 * mv + dF.xy);
        fB += w * (-0.5 * mv + dF.zw);
        m += w * (valid ? u(4, n) : 0);
    }
    float2 toDisp = float2(size) / float2(auxSize) * invSize;    // 1/4-size pixels -> display uv
    float k = 1.0 / (1.0 + exp(-m));
    float4 a = tA.SampleLevel(sLin, uv + fA * toDisp, 0);
    float4 b = tB.SampleLevel(sLin, uv + fB * toDisp, 0);
    uOut[id.xy] = float4(lerp(b.rgb, a.rgb, k), 1);
}
)";

template <class T> void Rel(T*& p)
{
    if (p)
    {
        p->Release();
        p = nullptr;
    }
}

DXGI_FORMAT ViewFormat(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT:
        return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
        return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_D16_UNORM:
        return DXGI_FORMAT_R16_UNORM;
    case DXGI_FORMAT_R16G16_TYPELESS:
        return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS:
        return DXGI_FORMAT_R32G32_FLOAT;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
        return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS:
        return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
        return DXGI_FORMAT_R10G10B10A2_UNORM;
    default:
        return f;
    }
}

// states a compute command list may not use (FSR's callback list can be an async compute one)
const D3D12_RESOURCE_STATES kGraphicsOnly =
    D3D12_RESOURCE_STATE_RENDER_TARGET | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
    D3D12_RESOURCE_STATE_DEPTH_WRITE | D3D12_RESOURCE_STATE_DEPTH_READ | D3D12_RESOURCE_STATE_INDEX_BUFFER |
    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_STREAM_OUT |
    D3D12_RESOURCE_STATE_RESOLVE_DEST | D3D12_RESOURCE_STATE_RESOLVE_SOURCE | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;

void Barrier(ID3D12GraphicsCommandList* cl, ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
    if (from == to || r == nullptr)
        return;
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = from;
    b.Transition.StateAfter = to;
    cl->ResourceBarrier(1, &b);
}

void UavBarrier(ID3D12GraphicsCommandList* cl, ID3D12Resource* r)
{
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = r;
    cl->ResourceBarrier(1, &b);
}

struct Pipe
{
    ID3D12RootSignature* rs = nullptr;
    ID3D12PipelineState* pso = nullptr;
};

struct Ctx
{
    std::mutex m;
    ID3D12Device* dev = nullptr;
    Pipe prep, gen;
    ID3D12DescriptorHeap* heap = nullptr;   // shader visible: kRing slots for Prepare, kRing slots for Generate
    UINT inc = 0;
    // 1/4-size motion and nearness per frame in flight (always kept in UNORDERED_ACCESS state)
    ID3D12Resource* mv[kRing] = {};
    ID3D12Resource* nearT[kRing] = {};
    uint64_t mvFrame[kRing] = {};
    bool mvValid[kRing] = {};
    UINT auxW = 0, auxH = 0, dispW = 0, dispH = 0;
    // previous real frame
    ID3D12Resource* prev = nullptr;
    D3D12_RESOURCE_STATES prevState = D3D12_RESOURCE_STATE_COMMON;
    bool hasPrev = false;
    DXGI_FORMAT prevFmt = DXGI_FORMAT_UNKNOWN;
    UINT64 prevW = 0;
    UINT prevH = 0;
    bool broken = false;
    std::string error;
    // mode 4
    Pipe inp, gen4;
    bool npuBroken = false;
    ID3D12CommandQueue* q = nullptr;            // our own compute queue for building the NPU's inputs
    ID3D12CommandAllocator* alloc[2] = {};
    ID3D12GraphicsCommandList* list[2] = {};
    ID3D12Fence* fGame = nullptr;              // game queue: frame done (signalled on the game queue)
    ID3D12Fence* fIn = nullptr;                // our queue: inputs copied to readback
    ID3D12Fence* fOut = nullptr;               // CPU: the NPU's answer is uploaded (or given up on)
    UINT64 seq = 0;
    ID3D12Resource* inBuf = nullptr;
    ID3D12Resource* readback[2] = {};
    ID3D12Resource* upload[2] = {};
    uint8_t* readbackPtr[2] = {};
    uint8_t* uploadPtr[2] = {};
    HANDLE inReady[2] = {};
    HANDLE shm = nullptr;
    uint8_t* shmPtr = nullptr;
    HANDLE evIn = nullptr, evOut = nullptr;
    std::thread worker;
    std::mutex jm;
    std::condition_variable jcv;
    struct Job
    {
        UINT64 v;
        int s2;
        uint64_t frameID;
        double tSubmit;
    };
    std::deque<Job> jobs;
    std::atomic<int> ok4 {0}, miss4 {0};
    ULONGLONG lastReport = 0;
} g;

int g_mode = 0;
ULONGLONG g_modeChecked = 0;

std::wstring ExeDir()
{
    wchar_t buf[2048];
    DWORD n = GetModuleFileNameW(nullptr, buf, 2048);
    std::wstring p(buf, n);
    size_t s = p.find_last_of(L"\\/");
    return s == std::wstring::npos ? L"." : p.substr(0, s);
}

void Note(const char* msg)
{
    std::wstring path = ExeDir() + L"\\npugen_fg_log.txt";
    FILE* f = _wfopen(path.c_str(), L"a");
    if (!f)
        return;
    SYSTEMTIME st;
    GetLocalTime(&st);
    fprintf(f, "%02d:%02d:%02d %s\n", st.wHour, st.wMinute, st.wSecond, msg);
    fclose(f);
}

// milliseconds since the game started (high resolution)
double NowMs()
{
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    static LARGE_INTEGER t0 = [] { LARGE_INTEGER x; QueryPerformanceCounter(&x); return x; }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return 1000.0 * (double) (t.QuadPart - t0.QuadPart) / (double) f.QuadPart;
}

// Per-frame logs in the game folder, started fresh each time the game starts (2 Dec):
//   npugen_fg_frames.csv  one row per in-between frame FSR asks for: which path drew it and why
//   npugen_fg_npu.csv     one row per frame handed to the NPU: how long each step took and how it ended
// Each stops after 400,000 rows (a few hours) so it can't fill the disk.
struct Csv
{
    const wchar_t* name;
    const char* header;
    FILE* f = nullptr;
    bool tried = false;
    long rows = 0;
    std::mutex m;
    void Row(const char* fmt, ...)
    {
        std::lock_guard<std::mutex> lk(m);
        if (!tried)
        {
            tried = true;
            f = _wfopen((ExeDir() + L"\\" + name).c_str(), L"w");
            if (f)
                fprintf(f, "%s\n", header);
        }
        if (!f || rows >= 400000)
            return;
        va_list ap;
        va_start(ap, fmt);
        vfprintf(f, fmt, ap);
        va_end(ap);
        fputc('\n', f);
        if (++rows % 120 == 0)
            fflush(f);
        if (rows == 400000)
            fclose(f), f = nullptr;
    }
};
Csv g_frames { L"npugen_fg_frames.csv",
               "t_ms,frame,mode,drawn_by,why,gap_ms,seq,slot_wait_ms,submit_ms,present_w,present_h,present_fmt,"
               "present_state,out_state,list_type" };
Csv g_npu { L"npugen_fg_npu.csv",
            "seq,frame,t_submit_ms,inputs_ready_ms,answer_ms,total_ms,helper_infer_ms,helper_frame,result" };

bool MakePipe(ID3D12Device* dev, const char* src, int srvCount, int uavCount, int constants, Pipe& p, const char* name)
{
    using PfnCompile = HRESULT(WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR,
                                        UINT, UINT, ID3DBlob**, ID3DBlob**);
    using PfnSerialize = HRESULT(WINAPI*)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**,
                                          ID3DBlob**);
    static HMODULE dc = LoadLibraryW(L"d3dcompiler_47.dll");
    HMODULE d12 = GetModuleHandleW(L"d3d12.dll");
    auto compile = dc ? (PfnCompile) GetProcAddress(dc, "D3DCompile") : nullptr;
    auto serialize = d12 ? (PfnSerialize) GetProcAddress(d12, "D3D12SerializeRootSignature") : nullptr;
    if (!compile || !serialize)
    {
        g.error = "d3dcompiler_47.dll or d3d12.dll missing";
        return false;
    }
    ID3DBlob* cs = nullptr;
    ID3DBlob* err = nullptr;
    if (FAILED(compile(src, strlen(src), name, nullptr, nullptr, "main", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                       &cs, &err)))
    {
        g.error = std::string(name) + " did not compile: " +
                  (err ? std::string((const char*) err->GetBufferPointer(), err->GetBufferSize()) : "");
        Rel(err);
        return false;
    }
    Rel(err);
    D3D12_DESCRIPTOR_RANGE r[2] = {};
    int nr = 0;
    if (srvCount)
    {
        r[nr].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        r[nr].NumDescriptors = srvCount;
        r[nr].OffsetInDescriptorsFromTableStart = 0;
        nr++;
    }
    r[nr].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    r[nr].NumDescriptors = uavCount;
    r[nr].OffsetInDescriptorsFromTableStart = srvCount;
    nr++;
    D3D12_ROOT_PARAMETER prm[2] = {};
    prm[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    prm[0].DescriptorTable.NumDescriptorRanges = nr;
    prm[0].DescriptorTable.pDescriptorRanges = r;
    prm[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    prm[1].Constants.Num32BitValues = constants;
    D3D12_STATIC_SAMPLER_DESC smp = {};
    smp.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    smp.AddressU = smp.AddressV = smp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    smp.MaxLOD = D3D12_FLOAT32_MAX;
    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.NumParameters = 2;
    rsd.pParameters = prm;
    rsd.NumStaticSamplers = 1;
    rsd.pStaticSamplers = &smp;
    ID3DBlob* blob = nullptr;
    HRESULT hr = serialize(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err);
    Rel(err);
    if (SUCCEEDED(hr))
        hr = dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&p.rs));
    Rel(blob);
    if (SUCCEEDED(hr))
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = p.rs;
        pd.CS.pShaderBytecode = cs->GetBufferPointer();
        pd.CS.BytecodeLength = cs->GetBufferSize();
        hr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&p.pso));
    }
    Rel(cs);
    if (FAILED(hr))
    {
        g.error = std::string(name) + ": pipeline creation failed";
        return false;
    }
    return true;
}

bool EnsureDevice(ID3D12Device* dev)
{
    if (g.broken)
        return false;
    if (g.dev == dev && g.prep.pso && g.gen.pso && g.heap)
        return true;
    if (g.dev && g.dev != dev)
        return false;   // a second device: leave it to FSR
    g.dev = dev;
    dev->AddRef();
    if (!MakePipe(dev, kPrepare, 2, 2, 12, g.prep, "NpuGenPrepare") ||
        !MakePipe(dev, kGenerate, 2, 3, 8, g.gen, "NpuGenGenerate"))
    {
        g.broken = true;
        Note(("off: " + g.error).c_str());
        return false;
    }
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = (2 * kRing + 2) * kDescPerSlot;   // + 2 slots for mode 4's input step
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g.heap))))
    {
        g.broken = true;
        Note("off: descriptor heap failed");
        return false;
    }
    g.inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    Note("NPUGen frame gen ready");
    return true;
}

ID3D12Resource* MakeTex(UINT w, UINT h, DXGI_FORMAT f, bool uav, D3D12_RESOURCE_STATES st)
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
    if (FAILED(g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r))))
        return nullptr;
    return r;
}

bool EnsureAux(UINT dispW, UINT dispH)
{
    UINT aw = (dispW + 3) / 4, ah = (dispH + 3) / 4;
    if (aw == g.auxW && ah == g.auxH && g.mv[0])
        return true;
    for (int i = 0; i < kRing; i++)
    {
        Rel(g.mv[i]);
        Rel(g.nearT[i]);
        g.mvValid[i] = false;
        g.mv[i] = MakeTex(aw, ah, DXGI_FORMAT_R16G16_FLOAT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        g.nearT[i] = MakeTex(aw, ah, DXGI_FORMAT_R16_FLOAT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (!g.mv[i] || !g.nearT[i])
            return false;
    }
    g.auxW = aw;
    g.auxH = ah;
    g.dispW = dispW;
    g.dispH = dispH;
    return true;
}

D3D12_CPU_DESCRIPTOR_HANDLE Cpu(int slot, int i)
{
    D3D12_CPU_DESCRIPTOR_HANDLE h = g.heap->GetCPUDescriptorHandleForHeapStart();
    h.ptr += (SIZE_T) (slot * kDescPerSlot + i) * g.inc;
    return h;
}

D3D12_GPU_DESCRIPTOR_HANDLE Gpu(int slot)
{
    D3D12_GPU_DESCRIPTOR_HANDLE h = g.heap->GetGPUDescriptorHandleForHeapStart();
    h.ptr += (UINT64) slot * kDescPerSlot * g.inc;
    return h;
}

void Srv(ID3D12Resource* r, DXGI_FORMAT f, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
    d.Format = f;
    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Texture2D.MipLevels = 1;
    g.dev->CreateShaderResourceView(r, &d, h);
}

void Uav(ID3D12Resource* r, DXGI_FORMAT f, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
    d.Format = f;
    d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    g.dev->CreateUnorderedAccessView(r, nullptr, &d, h);
}

void RawSrv(ID3D12Resource* r, UINT64 bytes, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Buffer.NumElements = (UINT) (bytes / 4);
    d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    g.dev->CreateShaderResourceView(r, &d, h);
}

void RawUav(ID3D12Resource* r, UINT64 bytes, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    d.Buffer.NumElements = (UINT) (bytes / 4);
    d.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    g.dev->CreateUnorderedAccessView(r, nullptr, &d, h);
}

ID3D12Resource* MakeBuf(UINT64 bytes, D3D12_HEAP_TYPE heap, bool uav, D3D12_RESOURCE_STATES st)
{
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = heap;
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource* r = nullptr;
    if (FAILED(g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r))))
        return nullptr;
    return r;
}

ShmHdr* Hdr() { return (ShmHdr*) g.shmPtr; }

// the helper is there and has the model running (it writes a heartbeat every loop)
bool NpuAlive()
{
    if (!g.shmPtr)
        return false;
    ShmHdr* h = Hdr();
    return h->status == 1 && GetTickCount64() - h->heartbeatMs < 2000;
}

// Mode 4 without holding up the game (2 Dec, second build). The first build made the game's queue wait for the NPU's
// answer, which held up the game's next frame too (63 ms a real frame instead of 25). Now the wait goes on whichever
// queue actually runs FSR's command list with our drawing in it, right before that list: with FSR's async frame gen
// (AllowAsync = true) that is FSR's own queue, so the game keeps rendering while the NPU works and only the in-between
// frame waits. We find that queue by watching ExecuteCommandLists (one pointer swapped in the queues' shared table).
using PfnExec = void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);
struct Hooked
{
    void** table;
    PfnExec orig;
};
std::mutex g_hookM;
std::vector<Hooked> g_hooked;
struct Pending
{
    ID3D12CommandList* list;
    UINT64 v;
    double t;
};
std::mutex g_pendM;
std::deque<Pending> g_pending;
std::atomic<int> g_pendCount {0};
std::atomic<int> g_hookHits {0}, g_hookAsyncHits {0};
bool g_hookOk = false;

PfnExec OrigFor(ID3D12CommandQueue* q)
{
    void** t = *(void***) q;
    std::lock_guard<std::mutex> lk(g_hookM);
    for (auto& h : g_hooked)
        if (h.table == t)
            return h.orig;
    return nullptr;
}

void STDMETHODCALLTYPE HookExec(ID3D12CommandQueue* q, UINT n, ID3D12CommandList* const* lists)
{
    if (g_pendCount.load(std::memory_order_relaxed) > 0 && lists)
    {
        Pending hit {};
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(g_pendM);
            for (auto it = g_pending.begin(); it != g_pending.end() && !found; ++it)
                for (UINT i = 0; i < n; i++)
                    if (lists[i] == it->list)
                    {
                        hit = *it;
                        g_pending.erase(it);
                        g_pendCount--;
                        found = true;
                        break;
                    }
        }
        if (found)
        {
            // everything this queue was given before FSR's list (FSR's own waits for the game's frame) is done
            // -> our queue builds the inputs; this queue then waits for the NPU's answer before FSR's list runs
            if (g.fGame->GetCompletedValue() < hit.v)
                q->Signal(g.fGame, hit.v);
            q->Wait(g.fOut, hit.v);
            g_hookHits++;
            if (q->GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT)
                g_hookAsyncHits++;
        }
    }
    PfnExec o = OrigFor(q);
    if (o)
        o(q, n, lists);
}

bool HookQueue(ID3D12CommandQueue* q)
{
    if (!q)
        return false;
    void** t = *(void***) q;
    {
        std::lock_guard<std::mutex> lk(g_hookM);
        for (auto& h : g_hooked)
            if (h.table == t)
                return true;
    }
    DWORD old;
    if (!VirtualProtect(&t[10], sizeof(void*), PAGE_EXECUTE_READWRITE, &old))
        return false;
    PfnExec orig = (PfnExec) t[10];
    {
        std::lock_guard<std::mutex> lk(g_hookM);
        g_hooked.push_back({ t, orig });
    }
    t[10] = (void*) &HookExec;
    VirtualProtect(&t[10], sizeof(void*), old, &old);
    char buf[128];
    snprintf(buf, sizeof(buf), "mode 4: watching ExecuteCommandLists on a %s queue's table",
             q->GetDesc().Type == D3D12_COMMAND_LIST_TYPE_DIRECT ? "direct" : "compute");
    Note(buf);
    return true;
}

// worker: hands each frame's inputs to the helper and its answer back to the GPU. Always signals fOut, even when the
// helper is slow or gone, so the game's queue never waits for ever (that frame then falls back to the plain vectors).
void Worker()
{
    for (;;)
    {
        Ctx::Job job;
        {
            std::unique_lock<std::mutex> lk(g.jm);
            g.jcv.wait(lk, [] { return !g.jobs.empty(); });
            job = g.jobs.front();
            g.jobs.pop_front();
        }
        UINT64 v = job.v;
        int s2 = job.s2;
        if (v == 0)
            return;   // shutdown
        bool good = false;
        const char* result = "ok";
        double tIn = -1, tAns = -1;
        uint32_t* valid = (uint32_t*) (g.uploadPtr[s2] + kOutBytes);
        bool inOk = WaitForSingleObject(g.inReady[s2], 200) == WAIT_OBJECT_0;
        tIn = NowMs();
        if (!inOk)
        {
            result = "inputs_not_ready_200ms";
            // FSR's list never reached a queue we watch: let our queue go on (it waits for fGame), and forget the job
            {
                std::lock_guard<std::mutex> lk(g_pendM);
                for (auto it = g_pending.begin(); it != g_pending.end(); ++it)
                    if (it->v == v)
                    {
                        g_pending.erase(it);
                        g_pendCount--;
                        result = "fsr_list_not_seen";
                        break;
                    }
            }
            if (g.fGame->GetCompletedValue() < v)
                g.fGame->Signal(v);
        }
        else if (!NpuAlive())
            result = "helper_gone";
        if (inOk && NpuAlive())
        {
            memcpy(g.shmPtr + kShmHdr, g.readbackPtr[s2], kInBytes);
            MemoryBarrier();
            Hdr()->frameIn = v;
            ResetEvent(g.evOut);
            SetEvent(g.evIn);
            ULONGLONG t0 = GetTickCount64();
            while (GetTickCount64() - t0 < 60)
            {
                if (WaitForSingleObject(g.evOut, 30) == WAIT_OBJECT_0 && Hdr()->frameOut == v)
                {
                    good = true;
                    break;
                }
                if (Hdr()->frameOut == v)
                {
                    good = true;
                    break;
                }
            }
            tAns = NowMs();
            if (good)
                memcpy(g.uploadPtr[s2], g.shmPtr + kShmHdr + kInBytes, kOutBytes);
            else
                result = "answer_late_60ms";
        }
        *valid = good ? 1u : 0u;
        (good ? g.ok4 : g.miss4)++;
        g.fOut->Signal(v);
        double tEnd = NowMs();
        g_npu.Row("%llu,%llu,%.2f,%.2f,%.2f,%.2f,%.2f,%llu,%s", (unsigned long long) v,
                  (unsigned long long) job.frameID, job.tSubmit, tIn - job.tSubmit,
                  tAns < 0 ? -1.0 : tAns - tIn, tEnd - job.tSubmit, g.shmPtr ? Hdr()->inferMs : -1.0f,
                  (unsigned long long) (g.shmPtr ? Hdr()->frameOut : 0), result);
    }
}

bool EnsureNpu()
{
    if (g.npuBroken)
        return false;
    if (g.q)
        return true;
    auto fail = [](const char* why) {
        g.npuBroken = true;
        Note((std::string("mode 4 off: ") + why).c_str());
        return false;
    };
    if (!MakePipe(g.dev, kInputs, 2, 3, 8, g.inp, "NpuGenInputs") ||
        !MakePipe(g.dev, kGenerate4, 3, 3, 12, g.gen4, "NpuGenGenerate4"))
        return fail(g.error.c_str());
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    if (FAILED(g.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.q))))
        return fail("compute queue");
    for (int i = 0; i < 2; i++)
    {
        if (FAILED(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&g.alloc[i]))) ||
            FAILED(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, g.alloc[i], nullptr,
                                            IID_PPV_ARGS(&g.list[i]))))
            return fail("command list");
        g.list[i]->Close();
        g.readback[i] = MakeBuf(kInBytes, D3D12_HEAP_TYPE_READBACK, false, D3D12_RESOURCE_STATE_COPY_DEST);
        g.upload[i] = MakeBuf(kOutBytes + 256, D3D12_HEAP_TYPE_UPLOAD, false, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (!g.readback[i] || !g.upload[i])
            return fail("buffers");
        D3D12_RANGE none = { 0, 0 };
        g.readback[i]->Map(0, nullptr, (void**) &g.readbackPtr[i]);
        g.upload[i]->Map(0, &none, (void**) &g.uploadPtr[i]);
        if (!g.readbackPtr[i] || !g.uploadPtr[i])
            return fail("mapping buffers");
        *(uint32_t*) (g.uploadPtr[i] + kOutBytes) = 0;
        g.inReady[i] = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    }
    g.inBuf = MakeBuf(kInBytes, D3D12_HEAP_TYPE_DEFAULT, true, D3D12_RESOURCE_STATE_COMMON);
    if (!g.inBuf)
        return fail("input buffer");
    if (FAILED(g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fGame))) ||
        FAILED(g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fIn))) ||
        FAILED(g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fOut))))
        return fail("fences");
    g.shm = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, (DWORD) kShmBytes, kShmName);
    if (!g.shm)
        return fail("shared memory");
    g.shmPtr = (uint8_t*) MapViewOfFile(g.shm, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T) kShmBytes);
    g.evIn = CreateEventW(nullptr, FALSE, FALSE, kEvInName);
    g.evOut = CreateEventW(nullptr, FALSE, FALSE, kEvOutName);
    if (!g.shmPtr || !g.evIn || !g.evOut)
        return fail("shared memory view or events");
    if (Hdr()->magic != 0x4755504E)
    {
        Hdr()->magic = 0x4755504E;
        Hdr()->version = 1;
    }
    g_hookOk = HookQueue(g.q);
    g.worker = std::thread(Worker);
    g.worker.detach();
    Note("mode 4 ready: waiting for the NPU helper (run_npugen_npu.bat)");
    return true;
}

bool ComputeSafe(ID3D12GraphicsCommandList* cl, D3D12_RESOURCE_STATES s)
{
    return cl->GetType() != D3D12_COMMAND_LIST_TYPE_COMPUTE || (s & kGraphicsOnly) == 0;
}
} // namespace

int Mode()
{
    ULONGLONG now = GetTickCount64();
    if (now - g_modeChecked < 1000)
        return g_mode;
    g_modeChecked = now;
    std::wstring path = ExeDir() + L"\\npugen_fg.txt";
    FILE* f = _wfopen(path.c_str(), L"r");
    int m = 0;
    if (f)
    {
        if (fscanf(f, "%d", &m) != 1)
            m = 0;
        fclose(f);
    }
    if (m < 0 || m > 4)
        m = 0;
    if (m == 3)
        m = 2;   // geometry step: not built yet, vectors meanwhile
    if (m != g_mode)
    {
        char buf[64];
        snprintf(buf, sizeof(buf), "mode %d", m);
        Note(buf);
    }
    g_mode = m;
    return g_mode;
}

void Prepare(ID3D12GraphicsCommandList* cl, ID3D12Resource* mv, D3D12_RESOURCE_STATES mvState, ID3D12Resource* depth,
             D3D12_RESOURCE_STATES depthState, uint32_t renderW, uint32_t renderH, uint32_t displayW, uint32_t displayH,
             float mvScaleX, float mvScaleY, bool displayResMV, bool depthInverted, uint64_t frameID)
{
    if (Mode() < 2 || !cl || !mv || !depth || displayW < 64 || displayH < 64)
        return;
    std::lock_guard<std::mutex> lk(g.m);
    ID3D12Device* dev = nullptr;
    if (FAILED(cl->GetDevice(IID_PPV_ARGS(&dev))))
        return;
    bool ok = EnsureDevice(dev) && EnsureAux(displayW, displayH);
    dev->Release();
    if (!ok || !ComputeSafe(cl, mvState) || !ComputeSafe(cl, depthState))
        return;
    int slot = (int) (frameID % kRing);
    D3D12_RESOURCE_DESC md = mv->GetDesc(), dd = depth->GetDesc();
    {
        static std::string last;
        char buf[320];
        snprintf(buf, sizeof(buf),
                 "game hands over: motion %llux%u (format %d, state 0x%x, scale %.3f x %.3f, %s res), depth %llux%u "
                 "(format %d, %s), render %ux%u, display %ux%u, our 1/4 size %ux%u, list type %d",
                 (unsigned long long) md.Width, md.Height, (int) md.Format, (unsigned) mvState, mvScaleX, mvScaleY,
                 displayResMV ? "display" : "render", (unsigned long long) dd.Width, dd.Height, (int) dd.Format,
                 depthInverted ? "inverted" : "normal", renderW, renderH, displayW, displayH, g.auxW, g.auxH,
                 (int) cl->GetType());
        if (last != buf)
            Note(buf), last = buf;
    }
    Srv(depth, ViewFormat(dd.Format), Cpu(slot, 0));
    Srv(mv, ViewFormat(md.Format), Cpu(slot, 1));
    Uav(g.mv[slot], DXGI_FORMAT_R16G16_FLOAT, Cpu(slot, 2));
    Uav(g.nearT[slot], DXGI_FORMAT_R16_FLOAT, Cpu(slot, 3));
    const D3D12_RESOURCE_STATES rd = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    Barrier(cl, mv, mvState, rd);
    Barrier(cl, depth, depthState, rd);
    float srcW = displayResMV ? (float) displayW : (float) renderW;
    float srcH = displayResMV ? (float) displayH : (float) renderH;
    struct
    {
        UINT auxW, auxH, depW, depH, mvW, mvH;
        float toX, toY;
        UINT inv, p0, p1, p2;
    } cb = { g.auxW, g.auxH, (UINT) dd.Width, dd.Height, (UINT) md.Width, md.Height,
             mvScaleX * (float) g.auxW / srcW, mvScaleY * (float) g.auxH / srcH, depthInverted ? 1u : 0u, 0, 0, 0 };
    cl->SetDescriptorHeaps(1, &g.heap);
    cl->SetComputeRootSignature(g.prep.rs);
    cl->SetPipelineState(g.prep.pso);
    cl->SetComputeRootDescriptorTable(0, Gpu(slot));
    cl->SetComputeRoot32BitConstants(1, 12, &cb, 0);
    cl->Dispatch((g.auxW + 7) / 8, (g.auxH + 7) / 8, 1);
    UavBarrier(cl, g.mv[slot]);
    Barrier(cl, mv, rd, mvState);
    Barrier(cl, depth, rd, depthState);
    g.mvFrame[slot] = frameID;
    g.mvValid[slot] = true;
}

bool Generate(ID3D12GraphicsCommandList* cl, ID3D12Resource* presentColor, D3D12_RESOURCE_STATES presentState,
              ID3D12Resource* out, D3D12_RESOURCE_STATES outState, uint64_t frameID, ID3D12CommandQueue* gameQueue)
{
    int mode = Mode();
    static double lastGen = -1;
    double tGen = NowMs();
    double gap = lastGen < 0 ? -1 : tGen - lastGen;
    lastGen = tGen;
    if (mode == 0 || !cl || !presentColor || !out)
    {
        g_frames.Row("%.2f,%llu,%d,fsr,%s,%.2f,,,,,,,,,", tGen, (unsigned long long) frameID, mode,
                     mode == 0 ? "mode_0" : "missing_frames_from_fsr", gap);
        std::lock_guard<std::mutex> lk(g.m);
        g.hasPrev = false;
        return false;
    }
    std::lock_guard<std::mutex> lk(g.m);
    ID3D12Device* dev = nullptr;
    if (FAILED(cl->GetDevice(IID_PPV_ARGS(&dev))))
        return false;
    bool ok = EnsureDevice(dev);
    dev->Release();
    if (!ok)
        return false;
    if (!ComputeSafe(cl, presentState) || !ComputeSafe(cl, outState))
    {
        static bool said = false;
        if (!said)
            Note("FSR's frame gen hands over its frames in a state a compute list cannot use: FSR draws instead");
        said = true;
        return false;
    }
    D3D12_RESOURCE_DESC pd = presentColor->GetDesc(), od = out->GetDesc();
    if (!(od.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
    {
        static bool said = false;
        if (!said)
            Note("FSR's output frame cannot be written by a compute shader: FSR draws instead");
        said = true;
        return false;
    }
    // previous real frame: (re)made to match the newest one
    if (!g.prev || g.prevFmt != pd.Format || g.prevW != pd.Width || g.prevH != pd.Height)
    {
        Rel(g.prev);
        g.hasPrev = false;
        g.prev = MakeTex((UINT) pd.Width, pd.Height, pd.Format, false, D3D12_RESOURCE_STATE_COPY_DEST);
        g.prevState = D3D12_RESOURCE_STATE_COPY_DEST;
        g.prevFmt = pd.Format;
        g.prevW = pd.Width;
        g.prevH = pd.Height;
        if (!g.prev)
            return false;
    }
    int slot = (int) (frameID % kRing);
    bool haveMv = g.mvValid[slot] && g.mvFrame[slot] == frameID;
    bool drew = false;
    const char* why = "";
    double slotWait = -1, submitMs = -1;
    UINT64 seqUsed = 0;
    {
        static std::string last;
        char buf[256];
        snprintf(buf, sizeof(buf), "FSR hands over: real frame %llux%u (format %d, state 0x%x), in-between target %llux%u "
                 "(format %d, state 0x%x), list type %d, game queue %s",
                 (unsigned long long) pd.Width, pd.Height, (int) pd.Format, (unsigned) presentState,
                 (unsigned long long) od.Width, od.Height, (int) od.Format, (unsigned) outState, (int) cl->GetType(),
                 gameQueue ? (gameQueue->GetDesc().Type == D3D12_COMMAND_LIST_TYPE_DIRECT ? "direct" : "compute")
                           : "none");
        if (last != buf)
            Note(buf), last = buf;
    }
    const D3D12_RESOURCE_STATES rd = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    // mode 4: the NPU model. Our queue builds its inputs once the game's frame is done, the worker hands them to the
    // NPU helper and its answer back, and the game's queue waits for that before FSR's list (with our drawing in it)
    // runs. Anything missing -> mode 2 for this frame.
    // our input step runs on a compute queue, so the frames must be in states a compute queue may use
    bool computeOk = (presentState & kGraphicsOnly) == 0 && (g.prevState & kGraphicsOnly) == 0;
    if (mode == 4 && g.hasPrev && haveMv && gameQueue && computeOk && g.auxW <= kInW && g.auxH <= kInH &&
        EnsureNpu() && NpuAlive())
    {
        UINT64 v = ++g.seq;
        seqUsed = v;
        int s2 = (int) (v & 1);
        double tw = NowMs();
        // the allocator and readback slot used two frames ago must be finished (they are, by far, in practice)
        if (v > 2 && g.fOut->GetCompletedValue() < v - 2)
        {
            HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            g.fOut->SetEventOnCompletion(v - 2, e);
            WaitForSingleObject(e, 250);
            CloseHandle(e);
        }
        slotWait = NowMs() - tw;
        ID3D12GraphicsCommandList* il = g.list[s2];
        g.alloc[s2]->Reset();
        il->Reset(g.alloc[s2], nullptr);
        int si = 2 * kRing + s2;
        Srv(g.prev, ViewFormat(pd.Format), Cpu(si, 0));
        Srv(presentColor, ViewFormat(pd.Format), Cpu(si, 1));
        Uav(g.mv[slot], DXGI_FORMAT_R16G16_FLOAT, Cpu(si, 2));
        Uav(g.nearT[slot], DXGI_FORMAT_R16_FLOAT, Cpu(si, 3));
        RawUav(g.inBuf, kInBytes, Cpu(si, 4));
        Barrier(il, g.prev, g.prevState, rd);
        Barrier(il, presentColor, presentState, rd);
        struct
        {
            UINT w, h, aw, ah;
            float iw, ih;
            UINT inW, inH;
        } icb = { (UINT) pd.Width, pd.Height, g.auxW, g.auxH, 1.0f / (float) pd.Width, 1.0f / (float) pd.Height,
                  kInW, kInH };
        il->SetDescriptorHeaps(1, &g.heap);
        il->SetComputeRootSignature(g.inp.rs);
        il->SetPipelineState(g.inp.pso);
        il->SetComputeRootDescriptorTable(0, Gpu(si));
        il->SetComputeRoot32BitConstants(1, 8, &icb, 0);
        il->Dispatch((kInW / 2 + 7) / 8, (kInH + 7) / 8, 1);
        Barrier(il, g.inBuf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        il->CopyBufferRegion(g.readback[s2], 0, g.inBuf, 0, kInBytes);
        Barrier(il, presentColor, rd, presentState);
        Barrier(il, g.prev, rd, g.prevState);
        if (SUCCEEDED(il->Close()))
        {
            bool viaHook = g_hookOk;
            if (viaHook)
            {
                HookQueue(gameQueue);   // usually the same table as our own queue's: then nothing to do
                std::lock_guard<std::mutex> pl(g_pendM);
                for (auto it = g_pending.begin(); it != g_pending.end();)   // FSR reuses its lists: drop older ones
                    if (it->list == cl)
                        it = g_pending.erase(it), g_pendCount--;
                    else
                        ++it;
                g_pending.push_back({ cl, v, NowMs() });
                g_pendCount++;
                while (g_pending.size() > 8)   // stale ones (lists FSR dropped)
                {
                    g_pending.pop_front();
                    g_pendCount--;
                }
            }
            else
                gameQueue->Signal(g.fGame, v);
            g.q->Wait(g.fGame, v);
            ID3D12CommandList* lists[] = { il };
            g.q->ExecuteCommandLists(1, lists);
            g.q->Signal(g.fIn, v);
            g.fIn->SetEventOnCompletion(v, g.inReady[s2]);
            {
                std::lock_guard<std::mutex> jl(g.jm);
                g.jobs.push_back({ v, s2, frameID, NowMs() });
            }
            g.jcv.notify_one();
            if (!viaHook)
                gameQueue->Wait(g.fOut, v);   // first build: the game's queue waits (holds up the game's next frame)
            submitMs = NowMs() - tw;
            why = "npu_job";

            int s = kRing + slot;
            Srv(g.prev, ViewFormat(pd.Format), Cpu(s, 0));
            Srv(presentColor, ViewFormat(pd.Format), Cpu(s, 1));
            RawSrv(g.upload[s2], kOutBytes + 256, Cpu(s, 2));
            Uav(g.mv[slot], DXGI_FORMAT_R16G16_FLOAT, Cpu(s, 3));
            Uav(g.nearT[slot], DXGI_FORMAT_R16_FLOAT, Cpu(s, 4));
            Uav(out, ViewFormat(od.Format), Cpu(s, 5));
            Barrier(cl, g.prev, g.prevState, rd);
            g.prevState = rd;
            Barrier(cl, presentColor, presentState, rd);
            Barrier(cl, out, outState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            struct
            {
                UINT w, h, aw, ah;
                float iw, ih;
                UINT ow, oh, validOff, inW, inH, pad;
            } gcb = { (UINT) od.Width, od.Height, g.auxW, g.auxH, 1.0f / (float) od.Width, 1.0f / (float) od.Height,
                      kOutW, kOutH, (UINT) kOutBytes, kInW, kInH, 0 };
            cl->SetDescriptorHeaps(1, &g.heap);
            cl->SetComputeRootSignature(g.gen4.rs);
            cl->SetPipelineState(g.gen4.pso);
            cl->SetComputeRootDescriptorTable(0, Gpu(s));
            cl->SetComputeRoot32BitConstants(1, 12, &gcb, 0);
            cl->Dispatch(((UINT) od.Width + 7) / 8, (od.Height + 7) / 8, 1);
            Barrier(cl, out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, outState);
            Barrier(cl, presentColor, rd, presentState);
            drew = true;
            ULONGLONG now = GetTickCount64();
            if (now - g.lastReport > 10000)
            {
                g.lastReport = now;
                char buf[160];
                snprintf(buf, sizeof(buf), "mode 4: %d frames from the NPU, %d fell back to vectors (NPU %.1f ms); "
                         "FSR's list caught on its queue %d times (%d on an async queue)%s",
                         g.ok4.exchange(0), g.miss4.exchange(0), Hdr()->inferMs, g_hookHits.exchange(0),
                         g_hookAsyncHits.exchange(0), g_hookOk ? "" : " [no hook: the game's queue waits]");
                Note(buf);
            }
        }
        else
            why = "input_list_failed";
    }
    else if (mode == 4)
    {
        why = !g.hasPrev ? "no_previous_frame"
            : !haveMv ? "no_motion_for_this_frame"
            : !gameQueue ? "no_game_queue"
            : !computeOk ? "graphics_only_state"
            : (g.auxW > kInW || g.auxH > kInH) ? "screen_too_big"
            : g.npuBroken ? "mode4_off"
            : "helper_not_running";
        static ULONGLONG said = 0;
        ULONGLONG now = GetTickCount64();
        if (now - said > 10000)
        {
            said = now;
            Note((std::string("mode 4 not used for this frame: ") + why +
                  (strcmp(why, "helper_not_running") == 0 ? " (start run_npugen_npu.bat)" : "")).c_str());
        }
    }
    if (!drew && g.hasPrev && (mode == 1 || haveMv))
    {
        int s = kRing + slot;
        Srv(g.prev, ViewFormat(pd.Format), Cpu(s, 0));
        Srv(presentColor, ViewFormat(pd.Format), Cpu(s, 1));
        Uav(g.mv[slot], DXGI_FORMAT_R16G16_FLOAT, Cpu(s, 2));
        Uav(g.nearT[slot], DXGI_FORMAT_R16_FLOAT, Cpu(s, 3));
        Uav(out, ViewFormat(od.Format), Cpu(s, 4));
        Barrier(cl, g.prev, g.prevState, rd);
        g.prevState = rd;
        Barrier(cl, presentColor, presentState, rd);
        Barrier(cl, out, outState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        struct
        {
            UINT w, h, aw, ah;
            float iw, ih;
            UINT mode, pad;
        } cb = { (UINT) od.Width, od.Height, g.auxW ? g.auxW : 1, g.auxH ? g.auxH : 1, 1.0f / (float) od.Width,
                 1.0f / (float) od.Height, (UINT) (haveMv ? (mode == 1 ? 1 : 2) : 1), 0 };
        cl->SetDescriptorHeaps(1, &g.heap);
        cl->SetComputeRootSignature(g.gen.rs);
        cl->SetPipelineState(g.gen.pso);
        cl->SetComputeRootDescriptorTable(0, Gpu(s));
        cl->SetComputeRoot32BitConstants(1, 8, &cb, 0);
        cl->Dispatch(((UINT) od.Width + 7) / 8, (od.Height + 7) / 8, 1);
        Barrier(cl, out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, outState);
        Barrier(cl, presentColor, rd, presentState);
        drew = true;
    }
    {
        const char* by = !drew ? "fsr" : seqUsed && strcmp(why, "npu_job") == 0 ? "npu_path"
                       : (haveMv && mode != 1) ? "vectors" : "blend";
        if (!*why)
            why = !drew && !g.hasPrev ? "no_previous_frame" : !drew ? "no_motion_for_this_frame"
                : mode == 1 ? "mode_1" : mode == 2 ? "mode_2" : "fallback";
        g_frames.Row("%.2f,%llu,%d,%s,%s,%.2f,%llu,%.2f,%.2f,%llu,%u,%d,0x%x,0x%x,%d", tGen,
                     (unsigned long long) frameID, mode, by, why, gap, (unsigned long long) seqUsed, slotWait, submitMs,
                     (unsigned long long) pd.Width, pd.Height, (int) pd.Format, (unsigned) presentState,
                     (unsigned) outState, (int) cl->GetType());
    }
    // keep the newest real frame for next time
    Barrier(cl, presentColor, presentState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Barrier(cl, g.prev, g.prevState, D3D12_RESOURCE_STATE_COPY_DEST);
    cl->CopyResource(g.prev, presentColor);
    g.prevState = D3D12_RESOURCE_STATE_COPY_DEST;
    Barrier(cl, presentColor, D3D12_RESOURCE_STATE_COPY_SOURCE, presentState);
    g.hasPrev = true;
    return drew;
}

void Reset()
{
    std::lock_guard<std::mutex> lk(g.m);
    g.hasPrev = false;
    for (int i = 0; i < kRing; i++)
        g.mvValid[i] = false;
}
} // namespace NpuGen::FG
