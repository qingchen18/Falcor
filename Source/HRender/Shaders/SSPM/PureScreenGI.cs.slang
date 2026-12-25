// SS-LPM Single-Frame Deterministic 8-Level 3-Representative Baked Emitter Tree Cut
// + Decoupled Low-VGPR Visibility RayQuery + Exact VCM Short-Range Dual-Facet Merging.

#include "Utils/Math/MathConstants.slangh"
#include "PhotonEmitterTree.slangh"

#if HRENDER_PURE_SCREEN_GI_NATIVE_ATOMIC
#include "Utils/NVAPI.slangh"
#endif

#ifndef HRENDER_FRESNEL_REFLECTION
#define HRENDER_FRESNEL_REFLECTION 0
#endif

#ifndef HRENDER_GI_ENABLE_RAYQUERY
#define HRENDER_GI_ENABLE_RAYQUERY 0
#endif

#if HRENDER_GI_ENABLE_RAYQUERY
#include "Scene/SceneDefines.slangh"
import Scene.RaytracingInline;
import Utils.Geometry.GeometryHelpers;
#endif

static const uint kGiSheetDim = 64u;
static const uint kGiSheetCells = 4096u;
static const uint kSslpmSheetBoundsBase = 100u;
static const uint kEmitterHashMaxProbes = 16u;

struct PureGiSheetInfo
{
    float3 normal;
    float planeD;
    float3 tu;
    float originU;
    float3 tv;
    float originV;
    float invCellSize;
    float cellArea;
    float planeTol;
    uint owner;
};

cbuffer PureGiCB
{
    uint2    gScreenDim;
    uint2    gGiDim;
    float4x4 gViewProj;
    float4x4 gPrevViewProj;
    float3   gCameraPos;
    float    gPixelWorldScale;
    float3   gLatticeCamAnchor;
    float    gGridH0;
    float3   gGridOrigin;
    uint     gAtrousStep;
    float3   gSceneCenter;
    uint     gHasRefl;
    uint     gRandomSeed;
    uint     gGiHistoryValid;
    uint     gGiStaticLock;
    uint     gGiSceneDynamic;
    uint     gGiTemporalEnable;
    uint     gGiHasMeshDeform;
};

// Receiver & Terminal inputs
Texture2D<float4>       gReceiverPos;
Texture2D<float4>       gReceiverNorm;
Texture2D<uint2>        gReceiverSurf;
StructuredBuffer<float> gSslpmLeafArea;

Texture2D<float4> gTerminalPos;
Texture2D<float4> gTerminalNorm;
Texture2D<uint2>  gTerminalSurf;
Texture2D<float4> gCameraPath;
Texture2D<float4> gShadingNorm;
Texture2D<float4> gViewWorld;
Texture2D<float4> gCompactMat;
Texture2D<float2> gMVec;

#if HRENDER_FRESNEL_REFLECTION
Texture2D<float4>   gReflPos;
Texture2D<float4>   gReflNorm;
Texture2D<uint2>    gReflSurf;
RWTexture2D<float4> gReflIndirectOut;
#endif

// 1/2-res Dual-Facet (Primary + Edge-Secondary) Screen GI buffers/textures
RWTexture2D<float4> gScreenGiPosAreaOut;
RWTexture2D<float4> gScreenGiNormInstOut;
RWTexture2D<float4> gScreenGiSecPosAreaOut;
RWTexture2D<float4> gScreenGiSecNormInstOut;

Texture2D<float4>   gScreenGiPosArea;
Texture2D<float4>   gScreenGiNormInst;
Texture2D<float4>   gScreenGiSecPosArea;
Texture2D<float4>   gScreenGiSecNormInst;

ByteAddressBuffer   gScreenGiFluxIn;
ByteAddressBuffer   gScreenGiDirFluxIn;
ByteAddressBuffer   gScreenGiSecFluxIn;
ByteAddressBuffer   gScreenGiSecDirFluxIn;

// Decoupled Reservoir Selection -> Visibility Trace intermediate textures (Primary K=4, Secondary K=2)
RWTexture2D<uint4>  gGiResPickOut;
RWTexture2D<float4> gGiResWeightOut;
RWTexture2D<uint2>  gGiSecResPickOut;
RWTexture2D<float2> gGiSecResWeightOut;
Texture2D<uint4>    gGiResPickIn;
Texture2D<float4>   gGiResWeightIn;
Texture2D<uint2>    gGiSecResPickIn;
Texture2D<float2>   gGiSecResWeightIn;

Texture2D<float4>   gScreenGiIrradIn;
Texture2D<float4>   gScreenGiDirIrradIn;
Texture2D<float4>   gScreenGiSecIrradIn;
Texture2D<float4>   gScreenGiSecDirIrradIn;

RWTexture2D<float4> gScreenGiIrradOut;
RWTexture2D<float4> gScreenGiDirIrradOut;
RWTexture2D<float4> gScreenGiSecIrradOut;
RWTexture2D<float4> gScreenGiSecDirIrradOut;

// 1/4-res 3D Geometry-Validated Short-Window (M <= 7) Dual-Facet GI Temporal History resources
Texture2D<float4>   gPrevGiPosArea;
Texture2D<float4>   gPrevGiNormInst;
Texture2D<float4>   gPrevGiSecPosArea;
Texture2D<float4>   gPrevGiSecNormInst;
Texture2D<float4>   gGiHistIrradIn;
Texture2D<float4>   gGiHistDirIn;
Texture2D<float4>   gGiHistSecIrradIn;
Texture2D<float4>   gGiHistSecDirIn;

RWTexture2D<float4> gCurrGiPosAreaOut;
RWTexture2D<float4> gCurrGiNormInstOut;
RWTexture2D<float4> gCurrGiSecPosAreaOut;
RWTexture2D<float4> gCurrGiSecNormInstOut;
RWTexture2D<float4> gGiHistIrradOut;
RWTexture2D<float4> gGiHistDirOut;
RWTexture2D<float4> gGiHistSecIrradOut;
RWTexture2D<float4> gGiHistSecDirOut;

// Single-Frame 8-Level 3D Forward Photon Emitter Tree resources
StructuredBuffer<PhotonEmitterVertex> gPhotonEmittersIn;
ByteAddressBuffer                     gPhotonEmitterCountIn;

RWByteAddressBuffer gDenseBricksOut;
RWByteAddressBuffer gFineBricksOut;
RWByteAddressBuffer gVoxelHashOut;
RWByteAddressBuffer gClusterKeysOut;
RWByteAddressBuffer gClusterDataOut;
RWStructuredBuffer<uint64_t> gClusterRepsOut;

ByteAddressBuffer               gDenseBricksIn;
ByteAddressBuffer               gFineBricksIn;
ByteAddressBuffer               gVoxelHashIn;
ByteAddressBuffer               gClusterKeysIn;
ByteAddressBuffer               gClusterDataIn;
StructuredBuffer<uint64_t>      gClusterRepsIn;
RWStructuredBuffer<BakedCluster> gBakedClustersOut;
StructuredBuffer<BakedCluster>   gBakedClustersIn;

RWStructuredBuffer<uint> gCoarseL7SlotsOut;
RWByteAddressBuffer      gCoarseL7CountOut;
StructuredBuffer<uint>   gCoarseL7SlotsIn;
ByteAddressBuffer        gCoarseL7CountIn;

// 64x64 Disoccluded Sheet GI buffers
StructuredBuffer<uint>            gSheetControl;
StructuredBuffer<PureGiSheetInfo> gSheets;
ByteAddressBuffer                 gSheetGiFluxIn;
RWStructuredBuffer<float4>        gSheetGiIrradOut;
StructuredBuffer<float4>          gSheetGiIrradIn;

// Full-res terminal GI output
RWTexture2D<float4> gPureIndirectOut;

float3 pureGiGridSpan()
{
    return float3(1024.f, 256.f, 1024.f) * gGridH0;
}

float3 pureGiInvGridSpan()
{
    return 1.f / max(pureGiGridSpan(), float3(1e-4f));
}

uint pureGiOrderedUint(float f)
{
    uint u = asuint(f);
    return (u & 0x80000000u) != 0u ? (~u) : (u ^ 0x80000000u);
}

float pureGiUnorderedFloat(uint value)
{
    return asfloat((value & 0x80000000u) != 0u ? (value ^ 0x80000000u) : ~value);
}

float pureGiLum(float3 c)
{
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

float3 pureGiReadFlux3(ByteAddressBuffer buf, uint cellIdx)
{
    uint3 bits = buf.Load3(cellIdx * 12u);
    float3 v = asfloat(bits);
    return all(isfinite(v)) ? max(0.f, v) : 0.f;
}

float emitterHashToUnitOpen(uint h)
{
    uint v = emitterHash32(h);
    return (float(v >> 8u) + 0.5f) * (1.f / 16777216.f);
}

float3 buildWorldTangentAxis(float3 n)
{
    float3 up = abs(n.y) < 0.92f ? float3(0.f, 1.f, 0.f) : float3(1.f, 0.f, 0.f);
    return normalize(cross(up, n));
}

// C0-continuous view-invariant 3D tent-wave uniform generator u(posR, candKey) in (0, 1):
// - Exact Uniform(0, 1) marginal distribution at every 3D point posR (unbiased Gumbel-Max weights)
// - Zero floor(posW) 3D grid step discontinuities during camera motion (eliminates lattice-crossing boiling)
// - Candidate-independent 3D wavevectors decorrelate neighboring GI cells without macro-block clumping
// Zero-float3-temporary C0-continuous view-invariant 3D tent-wave uniform generator u(posR, candSeed) in (0, 1):
// Uses 8 octahedral diagonal wavevectors (+/-1, +/-1, +/-1) * invLambda + uniform phase for minimal VGPR pressure and zero floor(posW) jumps.
float computeContinuousWorldTentUniform(float3 posR, float invLambda, uint candSeed)
{
    uint h = emitterHash32(candSeed);
    float pProj = (((h & 1u) != 0u) ? posR.x : -posR.x)
                + (((h & 2u) != 0u) ? posR.y : -posR.y)
                + (((h & 4u) != 0u) ? posR.z : -posR.z);
    float phase0 = (float(h >> 8u) + 0.5f) * (1.f / 16777216.f);
    float s = frac(pProj * invLambda + phase0);
    return clamp(1.f - abs(2.f * s - 1.f), 0.002f, 0.998f);
}

static const uint kPureGiInstMask = 0x007FFFFFu;
static const uint kPureGiDynBit   = 0x00800000u;
static const uint kPureGiGlassBit = 0x40000000u;
static const uint kPureGiFolBit   = 0x80000000u;

float computeContinuousTentInvLambda(float3 posW, bool isFol)
{
    float anchorDist = max(0.35f, length(posW - gLatticeCamAnchor));
    float targetPeriod = (isFol ? 0.014f : 0.020f) * anchorDist;
    int expPeriod = clamp(int(floor(log2(max(targetPeriod, 0.012f)))), -6, 0);
    return exp2(-float(expPeriod));
}

uint pureGiPackNormInst(uint instId, bool isFol, bool isBehindGlass, bool isDynGeom, float transRatio)
{
    uint kt6 = min(63u, uint(round(clamp(transRatio, 0.f, 3.9375f) * 16.f)));
    return ((instId + 1u) & kPureGiInstMask)
         | (isDynGeom ? kPureGiDynBit : 0u)
         | (kt6 << 24u)
         | (isBehindGlass ? kPureGiGlassBit : 0u)
         | (isFol ? kPureGiFolBit : 0u);
}

float pureGiUnpackTransRatio(uint packedInst)
{
    return float((packedInst >> 24u) & 0x3Fu) * (1.f / 16.f);
}

// ============================================================================
// Pass 1a: Bin Current-Frame Forward Photon Bounce Vertices into 8-Level Tree
// ============================================================================

void clusterAtomicAddWeight(uint byteOffset, float val)
{
    if (!(val > 0.f) || !isfinite(val)) return;
#if HRENDER_PURE_SCREEN_GI_NATIVE_ATOMIC
    gClusterDataOut.InterlockedAddF32(byteOffset, val);
#else
    uint old = gClusterDataOut.Load(byteOffset), expected;
    do
    {
        expected = old;
        gClusterDataOut.InterlockedCompareExchange(byteOffset, expected, asuint(asfloat(expected) + val), old);
    } while (old != expected);
#endif
}

void clusterAtomicAddData4(uint clusterSlot, float3 rgbVal, float specLumVal)
{
    uint baseAddr = clusterSlot * 16u;
    clusterAtomicAddWeight(baseAddr + 0u,  rgbVal.x);
    clusterAtomicAddWeight(baseAddr + 4u,  rgbVal.y);
    clusterAtomicAddWeight(baseAddr + 8u,  rgbVal.z);
    clusterAtomicAddWeight(baseAddr + 12u, specLumVal);
}

void clusterAtomicMaxRep64(uint repSlot, uint64_t val)
{
    if (val == uint64_t(0)) return;
    uint64_t cur = gClusterRepsOut[repSlot];
    while (val > cur)
    {
        uint64_t prev;
        InterlockedCompareExchange(gClusterRepsOut[repSlot], cur, val, prev);
        if (prev == cur) break;
        cur = prev;
    }
}

void binInsertVoxelAndBrick(uint level, uint3 c, uint faceBit, uint cSlot)
{
    uint3 b = c >> 2u;
    uint3 loc = c & 3u;
    uint bitIdx = loc.x | (loc.y << 2u) | (loc.z << 4u);
    bool hi = (bitIdx >= 32u);
    uint bitMask = 1u << (bitIdx & 31u);

    if (level >= 3u)
    {
        uint denseIdx = emitterDenseBrickIndex(level, b);
        uint wordAddr = denseIdx * 8u + (hi ? 4u : 0u);
        if ((gDenseBricksOut.Load(wordAddr) & bitMask) == 0u)
            gDenseBricksOut.InterlockedOr(wordAddr, bitMask);
    }
    else
    {
        uint bKey = emitterPackBrickKey(level, b);
        uint base = emitterFineBrickLevelBase(level);
        uint mask = emitterFineBrickLevelMask(level);
        uint baseSlot = emitterHash32(bKey);
        [loop] for (uint probe = 0u; probe < kEmitterHashMaxProbes; ++probe)
        {
            uint slotAddr = (base + ((baseSlot + probe) & mask)) * 16u;
            uint curKey = gFineBricksOut.Load(slotAddr);
            if (curKey == 0u)
            {
                uint prev = 0u;
                gFineBricksOut.InterlockedCompareExchange(slotAddr, 0u, bKey, prev);
                curKey = (prev == 0u) ? bKey : prev;
            }
            if (curKey == bKey)
            {
                uint wordAddr = slotAddr + (hi ? 8u : 4u);
                if ((gFineBricksOut.Load(wordAddr) & bitMask) == 0u)
                    gFineBricksOut.InterlockedOr(wordAddr, bitMask);
                break;
            }
        }
    }

    if (level < 7u)
    {
        uint vKey = emitterPackVoxelKey(level, c);
        uint vSliceBase = emitterVoxelLevelBase(level);
        uint vSliceMask = emitterVoxelLevelMask(level);
        uint vBase = emitterHash32(vKey);
        [loop] for (uint probe = 0u; probe < kEmitterHashMaxProbes; ++probe)
        {
            uint vAddr = (vSliceBase + ((vBase + probe) & vSliceMask)) * 8u;
            uint curKey = gVoxelHashOut.Load(vAddr);
            if (curKey == 0u)
            {
                uint prev = 0u;
                gVoxelHashOut.InterlockedCompareExchange(vAddr, 0u, vKey, prev);
                curKey = (prev == 0u) ? vKey : prev;
            }
            if (curKey == vKey)
            {
                uint curVal = gVoxelHashOut.Load(vAddr + 4u);
                if (curVal == 0u)
                {
                    uint prevVal = 0u;
                    uint initVal = ((cSlot & 0xFFFFFu) << 8u) | (faceBit & 0xFFu);
                    gVoxelHashOut.InterlockedCompareExchange(vAddr + 4u, 0u, initVal, prevVal);
                    curVal = (prevVal == 0u) ? initVal : prevVal;
                }
                if ((curVal & faceBit) == 0u)
                    gVoxelHashOut.InterlockedOr(vAddr + 4u, faceBit & 0xFFu);
                break;
            }
        }
    }
}

bool binAccumulateCluster(uint level, uint3 c, uint face, float3 rgbScaled, float specLumScaled, uint64_t rep0, uint64_t rep1, uint64_t rep2, out uint cSlotOut)
{
    cSlotOut = 0xFFFFFFFFu;
    uint cKey = emitterPackClusterKey(c, face);
    uint cSlot = 0xFFFFFFFFu;
    if (level >= 7u)
    {
        cSlot = emitterDenseL7ClusterSlot(c, face);
        uint kAddr = cSlot * 4u;
        if (gClusterKeysOut.Load(kAddr) == 0u)
            gClusterKeysOut.Store(kAddr, cKey);
    }
    else
    {
        uint base = emitterClusterLevelBase(level);
        uint mask = emitterClusterLevelMask(level);
        uint cHash = emitterHash32(cKey);
        [loop] for (uint probe = 0u; probe < kEmitterHashMaxProbes; ++probe)
        {
            uint cand = base + ((cHash + probe) & mask);
            uint kAddr = cand * 4u;
            uint curKey = gClusterKeysOut.Load(kAddr);
            if (curKey == 0u)
            {
                uint prev = 0u;
                gClusterKeysOut.InterlockedCompareExchange(kAddr, 0u, cKey, prev);
                curKey = (prev == 0u) ? cKey : prev;
            }
            if (curKey == cKey)
            {
                cSlot = cand;
                break;
            }
        }
    }
    if (cSlot == 0xFFFFFFFFu)
        return false;
    cSlotOut = cSlot;

    clusterAtomicAddData4(cSlot, rgbScaled, specLumScaled);
    uint repBase = cSlot * 3u;
    clusterAtomicMaxRep64(repBase + 0u, rep0);
    clusterAtomicMaxRep64(repBase + 1u, rep1);
    clusterAtomicMaxRep64(repBase + 2u, rep2);
    return true;
}

// Lipschitz C0-continuous, warp-order-invariant 3D tent-wave uniform draw for Gumbel representative selection:
// varies smoothly under sub-millimeter wave refraction shifts instead of scrambling on raw IEEE-754 mantissa bits.
float computeContinuousRepUniform(float3 relVoxel, uint repIdx, uint faceSalt)
{
    static const float3 kRepFreq[3] = {
        float3(1.32471795f, 0.99632147f, 1.75487766f),
        float3(1.61803399f, 1.41421356f, 0.86602540f),
        float3(0.88320351f, 1.73205081f, 1.22074408f)
    };
    uint h = emitterHash32(faceSalt ^ (repIdx * 0x9e3779b9u));
    float3 sg = float3(((h & 1u) != 0u) ? 1.f : -1.f, ((h & 2u) != 0u) ? 1.f : -1.f, ((h & 4u) != 0u) ? 1.f : -1.f);
    float phase0 = (float(h >> 8u) + 0.5f) * (1.f / 16777216.f);
    float s = frac(dot(relVoxel, kRepFreq[repIdx] * sg) + phase0);
    return clamp(1.f - abs(2.f * s - 1.f), 1e-4f, 0.9999f);
}

[numthreads(256, 1, 1)]
void csBinPhotonEmitters(uint3 id : SV_DispatchThreadID)
{
    uint rawCount = gPhotonEmitterCountIn.Load(0u);
    uint stored = min(rawCount, kMaxPhotonEmitters);
    if (id.x >= stored)
        return;

    float overflowScale = float(rawCount) / float(max(1u, stored));
    PhotonEmitterVertex ev = gPhotonEmittersIn[id.x];
    float3 geoN = emitterUnpackOctNorm16(ev.packedGeoN);
    float3 psiDiff  = emitterUnpackRgb9e5(ev.diffPowerRgb9e5);
    float3 psiSpec  = emitterUnpackRgb9e5(ev.specPowerRgb9e5);
    float3 psiTrans = emitterUnpackRgb9e5(ev.transPowerRgb9e5);

    float3 frontRgbRaw = psiDiff + psiSpec * M_1_PI;
    float yFrontRaw = pureGiLum(frontRgbRaw);
    float ySpecRaw  = pureGiLum(psiSpec * M_1_PI);
    float yBackRaw  = pureGiLum(psiTrans);
    bool hasFront = (yFrontRaw > 1e-9f && isfinite(yFrontRaw));
    bool hasBack  = (yBackRaw  > 1e-9f && isfinite(yBackRaw));
    if (!hasFront && !hasBack)
        return;

    float3 rel = (ev.posW - gGridOrigin) / max(gGridH0, 1e-5f);
    int3 c0 = int3(floor(rel));
    if (any(c0 < 0) || c0.x >= 1024 || c0.y >= 256 || c0.z >= 1024)
        return;

    uint faceFront = emitterNormalOctant(geoN);
    uint faceBack  = faceFront ^ 1u;

    int3 qTie = int3(round(rel * 4.f));
    uint tieSeed = emitterHash32(uint(qTie.x) ^ emitterHash32(uint(qTie.y) ^ emitterHash32(uint(qTie.z) ^ faceFront ^ gRandomSeed)));

    uint64_t repF0 = uint64_t(0), repF1 = uint64_t(0), repF2 = uint64_t(0);
    if (hasFront)
    {
        uint saltF = gRandomSeed ^ (faceFront * 0x85ebca6bu) ^ 0x68bc21ebu;
        float u0 = computeContinuousRepUniform(rel, 0u, saltF);
        float u1 = computeContinuousRepUniform(rel, 1u, saltF);
        float u2 = computeContinuousRepUniform(rel, 2u, saltF);
        repF0 = emitterPackGumbelRep64(yFrontRaw / max(-log(u0), 1e-6f), tieSeed ^ 0x13579bdfu, id.x);
        repF1 = emitterPackGumbelRep64(yFrontRaw / max(-log(u1), 1e-6f), tieSeed ^ 0x2468ace1u, id.x);
        repF2 = emitterPackGumbelRep64(yFrontRaw / max(-log(u2), 1e-6f), tieSeed ^ 0x369cf258u, id.x);
    }

    uint64_t repB0 = uint64_t(0), repB1 = uint64_t(0), repB2 = uint64_t(0);
    if (hasBack)
    {
        uint saltB = gRandomSeed ^ (faceBack * 0x85ebca6bu) ^ 0xa511e9b3u;
        float u0 = computeContinuousRepUniform(rel, 0u, saltB);
        float u1 = computeContinuousRepUniform(rel, 1u, saltB);
        float u2 = computeContinuousRepUniform(rel, 2u, saltB);
        repB0 = emitterPackGumbelRep64(yBackRaw / max(-log(u0), 1e-6f), tieSeed ^ 0x97531fdcu, id.x);
        repB1 = emitterPackGumbelRep64(yBackRaw / max(-log(u1), 1e-6f), tieSeed ^ 0x86420ecbu, id.x);
        repB2 = emitterPackGumbelRep64(yBackRaw / max(-log(u2), 1e-6f), tieSeed ^ 0x7531fdb9u, id.x);
    }

    float3 rgbFrontScaled = frontRgbRaw * overflowScale;
    float  specLumScaled  = ySpecRaw * overflowScale;
    float3 rgbBackScaled  = psiTrans * overflowScale;

    // Insert ONLY at finest level L = 0 (with lossless overflow fallback to L = 1);
    // coarser levels L = 1..7 are reduced bottom-up by csMipPhotonClusters (zero coarse L2 atomic contention).
    uint3 c = uint3(c0);
    if (hasFront)
    {
        uint cSlotF;
        if (binAccumulateCluster(0u, c, faceFront, rgbFrontScaled, specLumScaled, repF0, repF1, repF2, cSlotF))
            binInsertVoxelAndBrick(0u, c, 1u << faceFront, cSlotF);
        else if (binAccumulateCluster(1u, c >> 1u, faceFront, rgbFrontScaled, specLumScaled, repF0, repF1, repF2, cSlotF))
            binInsertVoxelAndBrick(1u, c >> 1u, 1u << faceFront, cSlotF);
    }
    if (hasBack)
    {
        uint cSlotB;
        if (binAccumulateCluster(0u, c, faceBack, rgbBackScaled, 0.f, repB0, repB1, repB2, cSlotB))
            binInsertVoxelAndBrick(0u, c, 1u << faceBack, cSlotB);
        else if (binAccumulateCluster(1u, c >> 1u, faceBack, rgbBackScaled, 0.f, repB0, repB1, repB2, cSlotB))
            binInsertVoxelAndBrick(1u, c >> 1u, 1u << faceBack, cSlotB);
    }
}

groupshared float gsScenePowSum[256];

[numthreads(256, 1, 1)]
void csMipPhotonClusters(uint3 id : SV_DispatchThreadID, uint groupIdx : SV_GroupIndex)
{
    uint srcLevel = gAtrousStep;
    if (srcLevel == 7u)
    {
        float localSum = 0.f;
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            uint slot7 = kDenseL7ClusterBase + groupIdx + k * 256u;
            if (gClusterKeysOut.Load(slot7 * 4u) != 0u)
            {
                float3 rgb7 = asfloat(gClusterDataOut.Load3(slot7 * 16u));
                float w7 = pureGiLum(rgb7);
                if (w7 > 0.f && isfinite(w7))
                    localSum += w7;
            }
        }
        gsScenePowSum[groupIdx] = localSum;
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint s = 128u; s > 0u; s >>= 1u)
        {
            if (groupIdx < s)
                gsScenePowSum[groupIdx] += gsScenePowSum[groupIdx + s];
            GroupMemoryBarrierWithGroupSync();
        }
        if (groupIdx == 0u)
            gClusterDataOut.Store(kValidClusterSlotLimit * 16u, asuint(gsScenePowSum[0]));
        return;
    }

    uint srcCount = 524288u >> srcLevel;
    if (id.x >= srcCount)
        return;

    uint srcSlot = emitterClusterLevelBase(srcLevel) + id.x;
    uint cKey = gClusterKeysOut.Load(srcSlot * 4u);
    if (cKey == 0u)
        return;

    float4 sumData = asfloat(gClusterDataOut.Load4(srcSlot * 16u));
    float sumWeight = pureGiLum(sumData.rgb);
    uint repBase = srcSlot * 3u;
    uint64_t rep0 = gClusterRepsOut[repBase + 0u];
    if (!(sumWeight > 1e-12f) || !all(isfinite(sumData)) || rep0 == uint64_t(0))
        return;
    uint64_t rep1 = gClusterRepsOut[repBase + 1u];
    uint64_t rep2 = gClusterRepsOut[repBase + 2u];

    uint cx   = cKey & 1023u;
    uint cy   = (cKey >> 10u) & 255u;
    uint cz   = (cKey >> 18u) & 1023u;
    uint face = (cKey >> 28u) & 7u;

    uint dstLevel = srcLevel + 1u;
    uint3 cParent = uint3(cx, cy, cz) >> 1u;
    uint cSlotParent;
    if (binAccumulateCluster(dstLevel, cParent, face, max(0.f, sumData.rgb), max(0.f, sumData.w), rep0, rep1, rep2, cSlotParent))
        binInsertVoxelAndBrick(dstLevel, cParent, 1u << face, cSlotParent);
}

// ============================================================================
// Pass 1b: Pre-Bake 3 Independent Representative Surface Points per Cluster
//          + Linearly Compact Global L=7 Coarse Cluster Slot List
// ============================================================================

void loadRepSurfaceGeometry(
    uint vplIdx, uint clusterFace, float3 invSpan,
    out uint2 packedPosNormOut, out bool isBackOut, out uint packedReflRoughOut)
{
    PhotonEmitterVertex ev = gPhotonEmittersIn[vplIdx];
    float3 gN = emitterUnpackOctNorm16(ev.packedGeoN);
    isBackOut = (emitterNormalOctant(gN) != clusterFace);
    float3 outN = isBackOut ? (-gN) : gN;
    packedPosNormOut = emitterPackGridPosNorm(ev.posW, outN, gGridOrigin, invSpan);
    packedReflRoughOut = isBackOut ? 0u : ev.packedReflRough;
}

[numthreads(256, 1, 1)]
void csBakeClusters(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= kValidClusterSlotLimit)
        return;

    uint cKey = gClusterKeysIn.Load(id.x * 4u);
    if (cKey == 0u)
        return;

    float4 sumData = asfloat(gClusterDataIn.Load4(id.x * 16u));
    if (!all(isfinite(sumData)))
    {
        BakedCluster emptyBc = {};
        gBakedClustersOut[id.x] = emptyBc;
        return;
    }
    float3 accTotal = max(0.f, sumData.rgb);
    float specLum = max(0.f, sumData.w);
    float sumWeight = pureGiLum(accTotal);
    if (!(sumWeight > 1e-12f) || !isfinite(sumWeight))
    {
        BakedCluster emptyBc = {};
        gBakedClustersOut[id.x] = emptyBc;
        return;
    }

    // Scale-invariant, zero-spike unbiased Russian Roulette on stray multi-bounce dust clusters (L = 1..7; L = 0 untouched):
    // Any cluster >= rrThresh (~2-4% of a single average cluster at level L) is kept 100% deterministically with weight 1;
    // negligible tail dust clusters survive with p = sumWeight / rrThresh and exact unbiased weight rrThresh (never spikes!).
    uint slotLevel = (id.x >= kDenseL7ClusterBase) ? 7u : (19u - firstbithigh(1048575u - id.x));
    if (slotLevel > 0u)
    {
        static const float kRelRrScale[8] = {
            0.f,
            1.f / 3145728.f,
            1.f / 1048576.f,
            1.f / 331776.f,
            1.f / 110592.f,
            1.f / 36864.f,
            1.f / 12288.f,
            1.f / 4096.f
        };
        float sceneTotalLum = asfloat(gClusterDataIn.Load(kValidClusterSlotLimit * 16u));
        float rrThresh = (sceneTotalLum > 1e-9f && isfinite(sceneTotalLum)) ? (sceneTotalLum * kRelRrScale[slotLevel]) : 0.f;
        if (rrThresh > 1e-11f && sumWeight < rrThresh)
        {
            float pSurvive = sumWeight / rrThresh;
            if (emitterHashToUnitOpen(id.x ^ (gRandomSeed * 0x9e3779b9u)) >= pSurvive)
            {
                BakedCluster emptyBc = {};
                gBakedClustersOut[id.x] = emptyBc;
                return;
            }
            float rrBoost = rrThresh / sumWeight;
            accTotal *= rrBoost;
            specLum  *= rrBoost;
            sumWeight = rrThresh;
        }
    }

    uint repBase = id.x * 3u;
    uint64_t r0 = gClusterRepsIn[repBase + 0u];
    if (r0 == uint64_t(0))
    {
        BakedCluster emptyBc = {};
        gBakedClustersOut[id.x] = emptyBc;
        return;
    }
    uint64_t r1 = gClusterRepsIn[repBase + 1u];
    uint64_t r2 = gClusterRepsIn[repBase + 2u];

    uint clusterFace = (cKey >> 28u) & 7u;
    uint idx0 = uint(r0) & 0x1FFFFFu;
    uint idx1 = (r1 != uint64_t(0)) ? (uint(r1) & 0x1FFFFFu) : idx0;
    uint idx2 = (r2 != uint64_t(0)) ? (uint(r2) & 0x1FFFFFu) : idx0;

    float3 invSpan = pureGiInvGridSpan();
    uint2 pn0 = 0u, pn1 = 0u, pn2 = 0u;
    bool back0 = false, dummyBack = false;
    uint reflRough0 = 0u, dummyRefl = 0u;

    loadRepSurfaceGeometry(idx0, clusterFace, invSpan, pn0, back0, reflRough0);
    if (idx1 == idx0) pn1 = pn0;
    else loadRepSurfaceGeometry(idx1, clusterFace, invSpan, pn1, dummyBack, dummyRefl);

    if (idx2 == idx0) pn2 = pn0;
    else if (idx2 == idx1) pn2 = pn1;
    else loadRepSurfaceGeometry(idx2, clusterFace, invSpan, pn2, dummyBack, dummyRefl);

    float lumTot = sumWeight;
    BakedCluster bc = {};
    if (lumTot > 1e-12f && isfinite(lumTot))
    {
        bc.rep0PosNorm    = pn0;
        bc.rep1PosNorm    = pn1;
        bc.rep2PosNorm    = pn2;
        bc.totalScaled9e5 = emitterPackRgb9e5(accTotal * 0.125f);
        float specShare = saturate(specLum / lumTot);
        if (specShare > 0.08f && !back0)
        {
            float3 rDir; float rough;
            emitterUnpackReflRough(reflRough0, rDir, rough);
            if (rough < 0.65f)
                bc.specPack = emitterPackSpecLobe(specShare, rDir, rough);
        }
    }
    gBakedClustersOut[id.x] = bc;

    // Level 7 clusters reside in disjoint dense slice [kDenseL7ClusterBase .. kValidClusterSlotLimit - 1].
    if (id.x >= kDenseL7ClusterBase && id.x < kValidClusterSlotLimit && bc.totalScaled9e5 != 0u)
    {
        uint dst = 0u;
        gCoarseL7CountOut.InterlockedAdd(0u, 1u, dst);
        if (dst < kMaxCoarseL7Clusters)
            gCoarseL7SlotsOut[dst] = id.x;
    }
}

// ============================================================================
// Pass 2: Dual-Facet (Primary Majority + Secondary Crease/Edge) 1/2-Res Grid
// ============================================================================

bool pureGiSameSubcellFacet(
    float3 pA, float3 nA, float footA, uint instA, bool folA, bool glassA,
    float3 pB, float3 nB, uint instB, bool folB, bool glassB)
{
    if (glassA != glassB)
        return false;
    if (folA && folB && instA == instB)
        return distance(pB, pA) <= max(6.5f * footA, 0.45f) && dot(nB, nA) >= -0.25f;
    if (folA != folB)
        return false;

    float ndot = dot(nB, nA);
    if (ndot < 0.94f)
        return false;
    float3 d = pB - pA;
    float dLen = length(d);
    if (dLen > max(4.5f * footA, 0.05f))
        return false;
    float sinHalf = sqrt(max(0.f, 0.5f * (1.f - min(1.f, ndot))));
    return max(abs(dot(d, nA)), abs(dot(d, nB))) <= 0.85f * dLen * sinHalf + max(1.5f * footA, 0.006f);
}

groupshared float4 gsInitPosFoot[4][16];  // xyz = pos, w = foot (0 if invalid)
groupshared float4 gsInitNormArea[4][16]; // xyz = norm, w = leafA
groupshared uint2  gsInitMeta[4][16];     // x = inst, y = bit0:fol | bit1:glass | bit2:dyn | (f32tof16(tRatio) << 8)
groupshared uint   gsInitValidMask[4];
groupshared uint   gsInitInPriMask[4];
groupshared uint   gsInitBestPri[4];
groupshared uint   gsInitBestSec[4];

[numthreads(8, 8, 1)]
void csInitScreenGiGrid(uint3 groupId : SV_GroupID, uint groupIdx : SV_GroupIndex)
{
    uint cellId = groupIdx >> 4u; // 0..3 (4 GI cells per 64-thread group, 16 threads per cell)
    uint k      = groupIdx & 15u; // 0..15 (1 thread per full-res pixel, zero lmem array spills!)
    uint2 cellCoord = groupId.xy * 2u + uint2(cellId & 1u, cellId >> 1u);
    bool cellValid  = all(cellCoord < gGiDim);

    if (k == 0u)
    {
        gsInitValidMask[cellId] = 0u;
        gsInitInPriMask[cellId] = 0u;
        gsInitBestPri[cellId]   = 0u;
        gsInitBestSec[cellId]   = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 px = cellCoord * 4u + uint2(k & 3u, k >> 2u);
    float4 pFoot = 0.f;
    float4 nArea = 0.f;
    uint2  meta  = 0u;
    if (cellValid && all(px < gScreenDim))
    {
        float4 pos4 = gTerminalPos[px];
        float4 n4   = gTerminalNorm[px];
        if (pos4.w > 0.5f && n4.w > 0.f && all(isfinite(pos4.xyz)) && all(isfinite(n4)))
        {
            bool isPriPx = gCameraPath[px].x < 1.5f;
            float rawLeafA = isPriPx ? gSslpmLeafArea[px.y * gScreenDim.x + px.x] : 0.f;
            float a = (rawLeafA > 1e-16f && isfinite(rawLeafA)) ? rawLeafA : max(n4.w * n4.w, 1e-12f);
            uint2 s2 = gTerminalSurf[px];
            bool isFolPx = (s2.y & 0x80000000u) != 0u;
            bool isDynPx = (s2.y & 0x40000000u) != 0u;
            float tR = 0.f;
            {
                float4 mat4 = gCompactMat[px];
                float ktMax = float(asuint(mat4.w) >> 24u) * (1.f / 255.f);
                float kdMax = max(mat4.x, max(mat4.y, mat4.z));
                if (ktMax > 1e-3f && kdMax > 1e-3f)
                    tR = clamp(ktMax / kdMax, 0.f, 3.5f);
            }
            pFoot = float4(pos4.xyz, n4.w);
            nArea = float4(normalize(n4.xyz), a);
            uint flags = (isFolPx ? 1u : 0u) | ((!isPriPx) ? 2u : 0u) | (isDynPx ? 4u : 0u) | (f32tof16(tR) << 8u);
            meta = uint2(s2.x, flags);
            InterlockedOr(gsInitValidMask[cellId], 1u << k);
        }
    }
    gsInitPosFoot[cellId][k]  = pFoot;
    gsInitNormArea[cellId][k] = nArea;
    gsInitMeta[cellId][k]     = meta;
    GroupMemoryBarrierWithGroupSync();

    uint validMask = gsInitValidMask[cellId];
    bool hasValid  = cellValid && (validMask != 0u);
    if (cellValid && !hasValid && k == 0u)
    {
        gScreenGiPosAreaOut[cellCoord]     = 0.f;
        gScreenGiNormInstOut[cellCoord]    = 0.f;
        gScreenGiSecPosAreaOut[cellCoord]  = 0.f;
        gScreenGiSecNormInstOut[cellCoord] = 0.f;
    }

    static const uint kPriSeeds[8] = { 0u, 3u, 5u, 6u, 9u, 10u, 12u, 15u };
    if (hasValid && k < 8u)
    {
        uint s = kPriSeeds[k];
        if ((validMask & (1u << s)) != 0u)
        {
            float4 sPF = gsInitPosFoot[cellId][s];
            float3 sN  = gsInitNormArea[cellId][s].xyz;
            uint2  sM  = gsInitMeta[cellId][s];
            bool sFol  = (sM.y & 1u) != 0u;
            bool sGls  = (sM.y & 2u) != 0u;
            uint cnt = 0u;
            [loop] for (uint m = validMask; m != 0u; m &= m - 1u)
            {
                uint j = firstbitlow(m);
                uint2 jM = gsInitMeta[cellId][j];
                if (pureGiSameSubcellFacet(
                        sPF.xyz, sN, sPF.w, sM.x, sFol, sGls,
                        gsInitPosFoot[cellId][j].xyz, gsInitNormArea[cellId][j].xyz, jM.x, (jM.y & 1u) != 0u, (jM.y & 2u) != 0u))
                    ++cnt;
            }
            InterlockedMax(gsInitBestPri[cellId], (cnt << 8u) | (15u - s));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint priWin   = gsInitBestPri[cellId];
    uint bestSeed = (priWin != 0u) ? (15u - (priWin & 15u)) : (hasValid ? firstbitlow(validMask) : 0u);

    if (hasValid && k == 0u)
    {
        float4 bPF = gsInitPosFoot[cellId][bestSeed];
        float3 bN  = gsInitNormArea[cellId][bestSeed].xyz;
        uint2  bM  = gsInitMeta[cellId][bestSeed];
        bool bFol  = (bM.y & 1u) != 0u;
        bool bGls  = (bM.y & 2u) != 0u;

        uint inPriMask = 0u;
        bool priHasDyn = false;
        float priArea = 0.f, priCnt = 0.f, priTRatio = 0.f;
        float3 priPosSum = 0.f, priNormSum = 0.f;
        [loop] for (uint m = validMask; m != 0u; m &= m - 1u)
        {
            uint j = firstbitlow(m);
            float4 jPF = gsInitPosFoot[cellId][j];
            float4 jNA = gsInitNormArea[cellId][j];
            uint2  jM  = gsInitMeta[cellId][j];
            if (pureGiSameSubcellFacet(bPF.xyz, bN, bPF.w, bM.x, bFol, bGls, jPF.xyz, jNA.xyz, jM.x, (jM.y & 1u) != 0u, (jM.y & 2u) != 0u))
            {
                inPriMask |= (1u << j);
                priHasDyn = priHasDyn || ((jM.y & 4u) != 0u);
                priArea   += jNA.w;
                priPosSum += jPF.xyz;
                priNormSum += jNA.xyz;
                priTRatio += f16tof32(jM.y >> 8u);
                priCnt    += 1.f;
            }
        }
        gsInitInPriMask[cellId] = inPriMask;

        float3 priNorm = dot(priNormSum, priNormSum) > 1e-12f ? normalize(priNormSum) : bN;
        float3 priCentroid = priPosSum / max(1.f, priCnt);
        float priPlaneOff = clamp(dot(priCentroid - bPF.xyz, priNorm), -bPF.w, bPF.w);
        float3 priAnchorPos = bFol ? priCentroid : (priCentroid - priNorm * priPlaneOff);
        uint priPack = pureGiPackNormInst(bM.x, bFol, bGls, priHasDyn, priTRatio / max(1.f, priCnt));
        gScreenGiPosAreaOut[cellCoord]  = float4(priAnchorPos, priArea);
        gScreenGiNormInstOut[cellCoord] = float4(priNorm, asfloat(priPack));
    }
    GroupMemoryBarrierWithGroupSync();

    uint remMask = hasValid ? (validMask & ~gsInitInPriMask[cellId]) : 0u;
    if (hasValid && remMask == 0u && k == 0u)
    {
        gScreenGiSecPosAreaOut[cellCoord]  = 0.f;
        gScreenGiSecNormInstOut[cellCoord] = 0.f;
    }

    if (remMask != 0u && (remMask & (1u << k)) != 0u)
    {
        uint2 bM  = gsInitMeta[cellId][bestSeed];
        uint2 sM  = gsInitMeta[cellId][k];
        bool bFol = (bM.y & 1u) != 0u, sFol = (sM.y & 1u) != 0u;
        bool bGls = (bM.y & 2u) != 0u, sGls = (sM.y & 2u) != 0u;
        if (!(bFol && sFol && bGls == sGls && bM.x == sM.x))
        {
            float4 sPF = gsInitPosFoot[cellId][k];
            float3 sN  = gsInitNormArea[cellId][k].xyz;
            uint cnt = 0u;
            [loop] for (uint m = remMask; m != 0u; m &= m - 1u)
            {
                uint j = firstbitlow(m);
                uint2 jM = gsInitMeta[cellId][j];
                if (pureGiSameSubcellFacet(
                        sPF.xyz, sN, sPF.w, sM.x, sFol, sGls,
                        gsInitPosFoot[cellId][j].xyz, gsInitNormArea[cellId][j].xyz, jM.x, (jM.y & 1u) != 0u, (jM.y & 2u) != 0u))
                    ++cnt;
            }
            InterlockedMax(gsInitBestSec[cellId], (cnt << 8u) | (15u - k));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (remMask != 0u && k == 0u)
    {
        uint secWin = gsInitBestSec[cellId];
        if (secWin == 0u)
        {
            gScreenGiSecPosAreaOut[cellCoord]  = 0.f;
            gScreenGiSecNormInstOut[cellCoord] = 0.f;
            return;
        }
        uint secSeed = 15u - (secWin & 15u);
        float4 sPF = gsInitPosFoot[cellId][secSeed];
        float3 sN  = gsInitNormArea[cellId][secSeed].xyz;
        uint2  sM  = gsInitMeta[cellId][secSeed];
        bool sFol  = (sM.y & 1u) != 0u;
        bool sGls  = (sM.y & 2u) != 0u;

        bool secHasDyn = false;
        float secArea = 0.f, secCnt = 0.f, secTRatio = 0.f;
        float3 secPosSum = 0.f, secNormSum = 0.f;
        [loop] for (uint m = remMask; m != 0u; m &= m - 1u)
        {
            uint j = firstbitlow(m);
            float4 jPF = gsInitPosFoot[cellId][j];
            float4 jNA = gsInitNormArea[cellId][j];
            uint2  jM  = gsInitMeta[cellId][j];
            if (pureGiSameSubcellFacet(sPF.xyz, sN, sPF.w, sM.x, sFol, sGls, jPF.xyz, jNA.xyz, jM.x, (jM.y & 1u) != 0u, (jM.y & 2u) != 0u))
            {
                secHasDyn  = secHasDyn || ((jM.y & 4u) != 0u);
                secArea   += jNA.w;
                secPosSum += jPF.xyz;
                secNormSum += jNA.xyz;
                secTRatio += f16tof32(jM.y >> 8u);
                secCnt    += 1.f;
            }
        }
        float3 secNorm = dot(secNormSum, secNormSum) > 1e-12f ? normalize(secNormSum) : sN;
        float3 secCentroid = secPosSum / max(1.f, secCnt);
        float secPlaneOff = clamp(dot(secCentroid - sPF.xyz, secNorm), -sPF.w, sPF.w);
        float3 secAnchorPos = sFol ? secCentroid : (secCentroid - secNorm * secPlaneOff);
        uint secPack = pureGiPackNormInst(sM.x, sFol, sGls, secHasDyn, secTRatio / max(1.f, secCnt));
        gScreenGiSecPosAreaOut[cellCoord]  = float4(secAnchorPos, secArea);
        gScreenGiSecNormInstOut[cellCoord] = float4(secNorm, asfloat(secPack));
    }
}

// ============================================================================
// Pass 3a: Cooperative 8x8 Tile SRAM Cluster Preload & Reservoir Selection
// ============================================================================

static const uint kMaxTileClusters     = 256u;
static const uint kMaxNonEmptyBricks   = 64u;
static const uint kMaxActiveVoxels     = 1024u;

groupshared uint        gsTileValidCount;
groupshared uint        gsTileMinDistOrd;
groupshared uint        gsActiveOctMask;
groupshared uint        gsNumBoxes;
groupshared uint        gsOctRemap[4];
groupshared uint        gsBoxCount[4];
groupshared uint        gsBoxHasTrans[4];
groupshared uint        gsBoxMinDistOrd[4];
groupshared uint        gsBoxMaxDistOrd[4];
groupshared uint        gsBoxMinOrd[4][3];
groupshared uint        gsBoxMaxOrd[4][3];
groupshared uint        gsBoxNormMinOrd[4][3];
groupshared uint        gsBoxNormMaxOrd[4][3];
groupshared float3      gsBoxMin[4];
groupshared float3      gsBoxMax[4];
groupshared float3      gsBoxNormMin[4];
groupshared float3      gsBoxNormMax[4];
groupshared int3        gsBoxCMin[4];
groupshared int3        gsBoxCMax[4];
groupshared uint        gsSbClusterCount[4];
groupshared uint        gsSbBrickCount[4];
groupshared uint3       gsSbBMin[4];
groupshared uint3       gsSbBMax[4];
groupshared uint3       gsSbKShift[4];
groupshared uint3       gsSbSMin[4];
groupshared uint3       gsSbSSpan[4];
groupshared uint        gsSbNumSuper[4];
groupshared uint        gsSbStride[4];
groupshared uint        gsQuadCount[4];
groupshared uint        gsQuadHasTrans[4];
groupshared uint        gsQuadMaxDistOrd[4];
groupshared uint        gsQuadMinOrd[4][3];
groupshared uint        gsQuadMaxOrd[4][3];
groupshared uint        gsQuadNormMinOrd[4][3];
groupshared uint        gsQuadNormMaxOrd[4][3];
groupshared float3      gsQuadMin[4];
groupshared float3      gsQuadMax[4];
groupshared float3      gsQuadNormMin[4];
groupshared float3      gsQuadNormMax[4];
groupshared uint        gsNonEmptyBrickCount;
groupshared uint        gsActiveVoxelCount;
groupshared uint        gsActiveVoxels[kMaxActiveVoxels];
groupshared uint4       gsNonEmptyBricks[kMaxNonEmptyBricks];
groupshared float4      gsTilePosLum[kMaxTileClusters];
groupshared float4      gsTileNormSeed[kMaxTileClusters];
groupshared uint        gsTileClusterMeta[kMaxTileClusters];
groupshared uint        gsTileSpecPack[kMaxTileClusters];

bool lookupVoxelFaceAndSlot(uint level, uint3 c, out uint faceMask, out uint singleCSlot)
{
    faceMask = 0u;
    singleCSlot = 0xFFFFFFFFu;
    if (level >= 7u)
        return false;
    uint vKey = emitterPackVoxelKey(level, c);
    uint base = emitterVoxelLevelBase(level);
    uint mask = emitterVoxelLevelMask(level);
    uint vBase = emitterHash32(vKey);
    [loop] for (uint probe = 0u; probe < kEmitterHashMaxProbes; ++probe)
    {
        uint2 kf = gVoxelHashIn.Load2((base + ((vBase + probe) & mask)) * 8u);
        if (kf.x == vKey)
        {
            faceMask = kf.y & 0xFFu;
            singleCSlot = kf.y >> 8u;
            return faceMask != 0u;
        }
        if (kf.x == 0u)
            return false;
    }
    return false;
}

bool lookupVoxelFaceMask(uint level, uint3 c, out uint faceMask)
{
    uint dummySlot;
    return lookupVoxelFaceAndSlot(level, c, faceMask, dummySlot);
}

bool lookupClusterSlot(uint level, uint3 c, uint face, out uint cSlotOut)
{
    cSlotOut = 0xFFFFFFFFu;
    if (level >= 7u)
    {
        uint slot = emitterDenseL7ClusterSlot(c, face);
        if (gClusterKeysIn.Load(slot * 4u) != 0u)
        {
            cSlotOut = slot;
            return true;
        }
        return false;
    }
    uint cKey = emitterPackClusterKey(c, face);
    uint base = emitterClusterLevelBase(level);
    uint mask = emitterClusterLevelMask(level);
    uint cBase = emitterHash32(cKey);
    [loop] for (uint probe = 0u; probe < kEmitterHashMaxProbes; ++probe)
    {
        uint slot = base + ((cBase + probe) & mask);
        uint k = gClusterKeysIn.Load(slot * 4u);
        if (k == cKey) { cSlotOut = slot; return true; }
        if (k == 0u)   return false;
    }
    return false;
}

bool lookupFineBrickMask(uint level, uint3 b, out uint2 mask)
{
    mask = 0u;
    uint bKey = emitterPackBrickKey(level, b);
    uint base = emitterFineBrickLevelBase(level);
    uint sliceMask = emitterFineBrickLevelMask(level);
    uint bBase = emitterHash32(bKey);
    [loop] for (uint probe = 0u; probe < kEmitterHashMaxProbes; ++probe)
    {
        uint3 km = gFineBricksIn.Load3((base + ((bBase + probe) & sliceMask)) * 16u);
        if (km.x == bKey) { mask = km.yz; return (mask.x | mask.y) != 0u; }
        if (km.x == 0u)   return false;
    }
    return false;
}

uint2 selectClusterRepPosNorm(const BakedCluster bc, uint repIdx)
{
    if (repIdx == 0u) return bc.rep0PosNorm;
    if (repIdx == 1u) return bc.rep1PosNorm;
    return bc.rep2PosNorm;
}

// Evaluate exitant radiant intensity I_C(wo) (W/sr) of a specific baked representative in a cluster.
float3 evalBakedClusterRepExitant(const BakedCluster bc, float3 repOutwardN, float3 woToReceiver)
{
    if (bc.totalScaled9e5 == 0u)
        return 0.f;
    float cosE = dot(repOutwardN, woToReceiver);
    if (cosE <= 1e-4f)
        return 0.f;

    float3 totalRgb = emitterUnpackRgb9e5(bc.totalScaled9e5) * 8.f;
    if (bc.specPack == 0u)
        return totalRgb * cosE;

    float specShare, rough;
    float3 reflDir;
    emitterUnpackSpecLobe(bc.specPack, specShare, reflDir, rough);
    float alpha = max(0.28f, rough * rough);
    float s = clamp(2.f / (alpha * alpha) - 2.f, 0.f, 6.f);
    float c = saturate(dot(woToReceiver, reflDir));
    float c2 = c * c;
    float c4 = c2 * c2;
    float cPow = (s <= 1.f) ? lerp(c, c2, s) : ((s <= 3.f) ? lerp(c2, c4, 0.5f * (s - 1.f)) : lerp(c4, c4 * c2 * c, (s - 3.f) * (1.f / 3.f)));
    float lobePi = (0.5f * (s + 2.f)) * cPow * saturate(cosE * (1.f / 0.15f));
    return totalRgb * ((1.f - specShare) * cosE + specShare * lobePi);
}

void computeBrickRangeSubmask(uint3 b, int3 cMin, int3 cMax, out uint maskLo, out uint maskHi)
{
    int3 baseC = int3(b << 2u);
    uint3 l0 = uint3(clamp(cMin - baseC, int3(0), int3(3)));
    uint3 l1 = uint3(clamp(cMax - baseC, int3(0), int3(3)));

    uint mx4 = ((1u << (l1.x + 1u)) - 1u) ^ ((1u << l0.x) - 1u);
    uint my4 = ((1u << (l1.y + 1u)) - 1u) ^ ((1u << l0.y) - 1u);
    uint mz4 = ((1u << (l1.z + 1u)) - 1u) ^ ((1u << l0.z) - 1u);

    uint maskX32 = mx4 * 0x11111111u;
    uint my16 = ((my4 & 1u) ? 0x000Fu : 0u) | ((my4 & 2u) ? 0x00F0u : 0u)
              | ((my4 & 4u) ? 0x0F00u : 0u) | ((my4 & 8u) ? 0xF000u : 0u);
    uint maskY32 = my16 | (my16 << 16u);
    uint maskZLo = ((mz4 & 1u) ? 0x0000FFFFu : 0u) | ((mz4 & 2u) ? 0xFFFF0000u : 0u);
    uint maskZHi = ((mz4 & 4u) ? 0x0000FFFFu : 0u) | ((mz4 & 8u) ? 0xFFFF0000u : 0u);

    uint maskXY = maskX32 & maskY32;
    maskLo = maskXY & maskZLo;
    maskHi = maskXY & maskZHi;
}

float evalTileClusterRepExitantLumWithCos(float totalLum, uint specPack, float cosE, float3 woToReceiver)
{
    if (specPack == 0u)
        return totalLum * cosE;

    float specShare, rough;
    float3 reflDir;
    emitterUnpackSpecLobe(specPack, specShare, reflDir, rough);
    float alpha = max(0.28f, rough * rough);
    float s = clamp(2.f / (alpha * alpha) - 2.f, 0.f, 6.f);
    float c = saturate(dot(woToReceiver, reflDir));
    float c2 = c * c;
    float c4 = c2 * c2;
    float cPow = (s <= 1.f) ? lerp(c, c2, s) : ((s <= 3.f) ? lerp(c2, c4, 0.5f * (s - 1.f)) : lerp(c4, c4 * c2 * c, (s - 3.f) * (1.f / 3.f)));
    float lobePi = (0.5f * (s + 2.f)) * cPow * saturate(cosE * (1.f / 0.15f));
    return totalLum * ((1.f - specShare) * cosE + specShare * lobePi);
}

void tileExpandSubBox(uint subBox, float3 posR, float3 normR, float transRatio, uint distOrd)
{
    uint px = pureGiOrderedUint(posR.x);
    uint py = pureGiOrderedUint(posR.y);
    uint pz = pureGiOrderedUint(posR.z);
    InterlockedMin(gsBoxMinOrd[subBox][0], px);
    InterlockedMin(gsBoxMinOrd[subBox][1], py);
    InterlockedMin(gsBoxMinOrd[subBox][2], pz);
    InterlockedMax(gsBoxMaxOrd[subBox][0], px);
    InterlockedMax(gsBoxMaxOrd[subBox][1], py);
    InterlockedMax(gsBoxMaxOrd[subBox][2], pz);

    uint nx = pureGiOrderedUint(normR.x);
    uint ny = pureGiOrderedUint(normR.y);
    uint nz = pureGiOrderedUint(normR.z);
    InterlockedMin(gsBoxNormMinOrd[subBox][0], nx);
    InterlockedMin(gsBoxNormMinOrd[subBox][1], ny);
    InterlockedMin(gsBoxNormMinOrd[subBox][2], nz);
    InterlockedMax(gsBoxNormMaxOrd[subBox][0], nx);
    InterlockedMax(gsBoxNormMaxOrd[subBox][1], ny);
    InterlockedMax(gsBoxNormMaxOrd[subBox][2], nz);

    InterlockedMin(gsBoxMinDistOrd[subBox], distOrd);
    InterlockedMax(gsBoxMaxDistOrd[subBox], distOrd);
    InterlockedAdd(gsBoxCount[subBox], 1u);
    if (transRatio > 1e-4f)
        InterlockedOr(gsBoxHasTrans[subBox], 1u);
}

// Exact conservative box test without normalize() rsqrt: sign(dot(evOutNRaw, ...)) == sign(dot(normalize(evOutNRaw), ...)).
bool repCanAffectArbitraryBox(
    float3 bMin, float3 bMax, float3 nMin, float3 nMax, bool noTrans,
    uint2 packedPosNorm, float3 gridSpan,
    bool checkRMin, float rMinShellSq,
    bool checkRMax, float rMaxShellSq)
{
    float3 evPos = emitterUnpackGridPos(packedPosNorm, gGridOrigin, gridSpan);
    float3 dMin = evPos - bMax;
    float3 dMax = evPos - bMin;

    if (checkRMax)
    {
        float3 vNear = max(float3(0.f), max(dMin, -dMax));
        if (dot(vNear, vNear) >= rMaxShellSq)
            return false;
    }
    if (checkRMin)
    {
        float3 vFar = max(abs(dMin), abs(dMax));
        if (dot(vFar, vFar) <= rMinShellSq)
            return false;
    }

    float3 evOutNRaw = emitterUnpackGridNormRaw(packedPosNorm);
    float3 supportP = select(evOutNRaw >= 0.f, bMax, bMin);
    if (dot(evOutNRaw, supportP - evPos) <= 0.f)
        return false;

    if (noTrans)
    {
        float3 p0 = nMin * dMin;
        float3 p1 = nMin * dMax;
        float3 p2 = nMax * dMin;
        float3 p3 = nMax * dMax;
        float3 maxProd = max(max(p0, p1), max(p2, p3));
        if (maxProd.x + maxProd.y + maxProd.z <= 0.f)
            return false;
    }
    return true;
}

bool clusterCanAffectArbitraryBox(
    float3 bMin, float3 bMax, float3 nMin, float3 nMax, bool noTrans,
    const BakedCluster bc, uint level, uint minBoxLevel, float hL, float3 gridSpan, out float totalLumOut)
{
    totalLumOut = 0.f;
    if (bc.totalScaled9e5 == 0u)
        return false;
    totalLumOut = pureGiLum(emitterUnpackRgb9e5(bc.totalScaled9e5) * 8.f);
    if (!(totalLumOut > 1e-12f))
        return false;

    bool checkRMin = (level > minBoxLevel);
    bool checkRMax = (level + 1u < kEmitterLevels);
    float rMinShell = 0.5f * kEmitterRadialKappa * hL;
    float rMaxShell = 2.0f * kEmitterRadialKappa * hL;
    float rMinSq = rMinShell * rMinShell;
    float rMaxSq = rMaxShell * rMaxShell;

    if (repCanAffectArbitraryBox(bMin, bMax, nMin, nMax, noTrans, bc.rep0PosNorm, gridSpan, checkRMin, rMinSq, checkRMax, rMaxSq))
        return true;
    if (any(bc.rep1PosNorm != bc.rep0PosNorm) &&
        repCanAffectArbitraryBox(bMin, bMax, nMin, nMax, noTrans, bc.rep1PosNorm, gridSpan, checkRMin, rMinSq, checkRMax, rMaxSq))
        return true;
    if (any(bc.rep2PosNorm != bc.rep0PosNorm) && any(bc.rep2PosNorm != bc.rep1PosNorm) &&
        repCanAffectArbitraryBox(bMin, bMax, nMin, nMax, noTrans, bc.rep2PosNorm, gridSpan, checkRMin, rMinSq, checkRMax, rMaxSq))
        return true;
    return false;
}

// Focal-length-invariant C0-continuous octree LOD cut preserving full L=0 resolution across < 6.2m closeups (Shop, Lintel, WaterBox):
float pureGiMinLevelFloat(float camDist)
{
    float effDist35 = camDist * max(gPixelWorldScale, 2e-4f) * 1870.f;
    float t0 = saturate((effDist35 - 6.5f) * (1.f / 3.0f));
    float t1 = saturate((effDist35 - 19.0f) * (1.f / 8.0f));
    float t2 = saturate((effDist35 - 38.0f) * (1.f / 12.0f));
    return t0 + t1 + t2;
}

uint pureGiMinLevelForDist(float camDist)
{
    return uint(floor(pureGiMinLevelFloat(camDist)));
}

uint pureGiFullCutLevelForDist(float camDist)
{
    return uint(ceil(pureGiMinLevelFloat(camDist)));
}

uint pureGiOctaveBucket(float camDist)
{
    float effDist35 = camDist * max(gPixelWorldScale, 2e-4f) * 1870.f;
    return (effDist35 >= 32.0f) ? 3u : ((effDist35 >= 19.0f) ? 2u : ((effDist35 >= 9.5f) ? 1u : 0u));
}

// Register-pure, zero-array conservative octant-cone horizon test against sub-box [gsBoxMin[sb], gsBoxMax[sb]]:
// eliminates local-memory array spills AND skips ~55% of gBakedClustersIn 32 MB DRAM fetches before lookupClusterSlot!
bool octantCanFaceSubBox(uint sb, uint face, float3 vMinPad, float3 vMaxPad)
{
    float3 dLo  = gsBoxMin[sb] - vMaxPad;
    float3 dHi  = gsBoxMax[sb] - vMinPad;
    float3 aMax = max(abs(dLo), abs(dHi));
    if (face == 0u) return ((dHi.x >= 0.f) ? dHi.x : (0.62f * dHi.x)) + 0.36f * aMax.y + 0.76f * aMax.z > 0.f;
    if (face == 1u) return ((dLo.x <= 0.f) ? (-dLo.x) : (-0.62f * dLo.x)) + 0.36f * aMax.y + 0.76f * aMax.z > 0.f;
    if (face == 2u) return ((dHi.z >= 0.f) ? dHi.z : (0.62f * dHi.z)) + 0.36f * aMax.y + 0.76f * aMax.x > 0.f;
    if (face == 3u) return ((dLo.z <= 0.f) ? (-dLo.z) : (-0.62f * dLo.z)) + 0.36f * aMax.y + 0.76f * aMax.x > 0.f;
    if (face == 4u) return ((dHi.y >= 0.f) ? dHi.y : (0.77f * dHi.y)) + 0.63f * (aMax.x + aMax.z) > 0.f;
    if (face == 5u) return ((dLo.y <= 0.f) ? (-dLo.y) : (-0.77f * dLo.y)) + 0.63f * (aMax.x + aMax.z) > 0.f;
    if (face == 6u) return ((dHi.y >= 0.f) ? (0.88f * dHi.y) : (0.24f * dHi.y)) + aMax.x + aMax.z > 0.f;
    return                 ((dLo.y <= 0.f) ? (-0.88f * dLo.y) : (-0.24f * dLo.y)) + aMax.x + aMax.z > 0.f;
}

bool repCanAffectUnpackedBox(
    float3 bMin, float3 bMax, float3 nMin, float3 nMax, bool noTrans,
    float3 evPos, float3 evOutN,
    bool checkRMin, float rMinShellSq,
    bool checkRMax, float rMaxShellSq)
{
    float3 dMin = evPos - bMax;
    float3 dMax = evPos - bMin;

    if (checkRMax)
    {
        float3 vNear = max(float3(0.f), max(dMin, -dMax));
        if (dot(vNear, vNear) >= rMaxShellSq)
            return false;
    }
    if (checkRMin)
    {
        float3 vFar = max(abs(dMin), abs(dMax));
        if (dot(vFar, vFar) <= rMinShellSq)
            return false;
    }

    float3 supportP = select(evOutN >= 0.f, bMax, bMin);
    if (dot(evOutN, supportP - evPos) <= 0.f)
        return false;

    if (noTrans)
    {
        float3 p0 = nMin * dMin;
        float3 p1 = nMin * dMax;
        float3 p2 = nMax * dMin;
        float3 p3 = nMax * dMax;
        float3 maxProd = max(max(p0, p1), max(p2, p3));
        if (maxProd.x + maxProd.y + maxProd.z <= 0.f)
            return false;
    }
    return true;
}

bool repCanAffectSubBoxFast(
    uint subBox, float3 evPos, float3 evOutN, uint level,
    bool checkRMax, float rMinSq, float rMaxSq)
{
    if (gsBoxCount[subBox] == 0u)
        return false;
    uint sbFullCutLevel = pureGiFullCutLevelForDist(pureGiUnorderedFloat(gsBoxMaxDistOrd[subBox]));
    return repCanAffectUnpackedBox(
        gsBoxMin[subBox], gsBoxMax[subBox], gsBoxNormMin[subBox], gsBoxNormMax[subBox], gsBoxHasTrans[subBox] == 0u,
        evPos, evOutN, (level > sbFullCutLevel), rMinSq, checkRMax, rMaxSq);
}

void decomposeBrickStride(uint numRawBricks, uint targetBricks, out uint3 kShift, out uint stridePow2)
{
    uint logS = 0u;
    while ((numRawBricks >> logS) > targetBricks && logS < 21u)
        ++logS;
    kShift = uint3((logS + 2u) / 3u, logS / 3u, (logS + 1u) / 3u);
    stridePow2 = 1u << logS;
}

uint3 pickWorldBrickInSuper(uint3 s, uint3 kShift, uint L)
{
    if ((kShift.x | kShift.y | kShift.z) == 0u)
        return s;
    uint h = emitterHash32(s.x * 73856093u ^ s.y * 19349663u ^ s.z * 83492791u ^ (L * 0x9e3779b9u));
    return (s << kShift) | uint3(
        h & ((1u << kShift.x) - 1u),
        (h >> 8u) & ((1u << kShift.y) - 1u),
        (h >> 16u) & ((1u << kShift.z) - 1u));
}

uint computeClusterPriQuadMask(float3 evPos, float3 evOutN, uint level, bool checkRMax, float rMinSq, float rMaxSqL)
{
    uint qMask = 0u;
    [unroll] for (uint q = 0u; q < 4u; ++q)
    {
        if (gsQuadCount[q] > 0u)
        {
            uint qFullCut = pureGiFullCutLevelForDist(pureGiUnorderedFloat(gsQuadMaxDistOrd[q]));
            if (repCanAffectUnpackedBox(
                    gsQuadMin[q], gsQuadMax[q], gsQuadNormMin[q], gsQuadNormMax[q], gsQuadHasTrans[q] == 0u,
                    evPos, evOutN, (level > qFullCut), rMinSq, checkRMax, rMaxSqL))
                qMask |= (1u << q);
        }
    }
    return qMask;
}

// Order-invariant Gumbel-Max reservoir update using pre-unpacked SRAM evPos, unit evOutN, and baseCandSeed:
void considerTileClusterRep(
    float3 evPos, float3 evOutN, float totalLum, uint specPack, uint cSlot, uint repIdx, uint baseCandSeed, uint level, float hL,
    float rMinSq, float rMaxSq, float invKappaHL, float minLevelF, bool useSecondSlot,
    float3 posR, float invLambda, float3 normR, float transRatio, float r0Sq, float3 tR, uint instSalt,
    inout float2 resW, inout float2 resMaxKey, inout uint2 resPick)
{
    uint minL = uint(floor(minLevelF));
    if (level < minL)
        return;

    float3 d = evPos - posR;
    float ndRaw = dot(normR, d);
    if (transRatio <= 1e-4f && ndRaw <= 1e-5f)
        return;

    float dotEN = -dot(evOutN, d);
    if (dotEN <= 1e-5f)
        return;

    float fracL = minLevelF - float(minL);
    bool absorbCore = (level == minL) || (fracL > 1e-4f && level == minL + 1u);
    float r2 = dot(d, d);
    float effRMinSq = absorbCore ? 1e-8f : rMinSq;
    if (!(r2 > effRMinSq) || (level + 1u < kEmitterLevels && r2 >= rMaxSq))
        return;

    float invR = rsqrt(r2);
    float uRad = (r2 * invR) * invKappaHL;
    float wL;
    if (uRad <= 1.f)
    {
        if (level == minL)
            wL = 1.f - fracL;
        else if (fracL > 1e-4f && level == minL + 1u)
            wL = lerp(max(0.f, 2.f * uRad - 1.f), 1.f, fracL);
        else
            wL = 2.f * uRad - 1.f;
    }
    else
    {
        wL = (level + 1u >= kEmitterLevels) ? 1.f : (2.f - uRad);
        if (level == minL)
            wL *= (1.f - fracL);
    }
    if (!(wL > 1e-5f))
        return;

    float cosE = dotEN * invR;
    if (cosE <= 1e-4f)
        return;

    float ndR = ndRaw * invR;
    bool receiverBackTrans = false;
    float cosR = 0.f;
    if (ndR > 1e-4f)
    {
        cosR = ndR;
    }
    else if (transRatio > 1e-4f && ndR < -1e-4f)
    {
        cosR = transRatio * (-ndR);
        receiverBackTrans = true;
    }
    else
    {
        return;
    }

    float3 wi = d * invR;
    float lumI = evalTileClusterRepExitantLumWithCos(totalLum, specPack, cosE, -wi);
    if (!(lumI > 1e-12f))
        return;

    float coreReg = (level == 0u) ? 0.13f : lerp(0.18f, 0.07f, saturate((uRad - 0.30f) * 0.75f));
    float frontRegSq = max(r0Sq, ((transRatio > 1e-4f) ? max(coreReg, 0.24f) : coreReg) * hL * hL);
    float backRegSq  = max(r0Sq, 0.25f * hL * hL);
    float candLum = lumI * (wL * cosR / (r2 + (receiverBackTrans ? backRegSq : frontRegSq)));
    if (!(candLum > 1e-10f))
        return;

    bool toSecond = useSecondSlot && (dot(wi, tR) < 0.f);
    float curMax = toSecond ? resMaxKey.y : resMaxKey.x;
    if (toSecond) resW.y += candLum;
    else          resW.x += candLum;
    if (curMax > 0.f && candLum <= curMax * 0.002f)
        return;

    uint pickTag = (cSlot & 0xFFFFFu) | ((repIdx & 3u) << 20u) | (receiverBackTrans ? 0x80000000u : 0u);
    uint candSeed = instSalt ^ (receiverBackTrans ? (baseCandSeed ^ 0x85ebca6bu) : baseCandSeed);
    float u = computeContinuousWorldTentUniform(posR, invLambda, candSeed);

    if (curMax <= 0.f || candLum > curMax * (1.f - u))
    {
        float gKey = candLum / max(-log(u), 1e-6f);
        if (gKey > curMax)
        {
            if (toSecond) { resMaxKey.y = gKey; resPick.y = pickTag; }
            else          { resMaxKey.x = gKey; resPick.x = pickTag; }
        }
    }
}

// Primary-facet 4-way stratified Gumbel-Max reservoir update using pre-unpacked SRAM evPos, unit evOutN, and baseCandSeed:
void considerTileClusterRepPri4(
    float3 evPos, float3 evOutN, float totalLum, uint specPack, uint cSlot, uint repIdx, uint baseCandSeed, uint level, float hL,
    float rMinSq, float rMaxSq, float invKappaHL, float minLevelF,
    float3 posR, float invLambda, float3 normR, float transRatio, float r0Sq, float3 tR, float3 bR, uint instSalt,
    inout float4 resW, inout float4 resMaxKey, inout uint4 resPick)
{
    uint minL = uint(floor(minLevelF));
    if (level < minL)
        return;

    float3 d = evPos - posR;
    float ndRaw = dot(normR, d);
    if (transRatio <= 1e-4f && ndRaw <= 1e-5f)
        return;

    float dotEN = -dot(evOutN, d);
    if (dotEN <= 1e-5f)
        return;

    float fracL = minLevelF - float(minL);
    bool absorbCore = (level == minL) || (fracL > 1e-4f && level == minL + 1u);
    float r2 = dot(d, d);
    float effRMinSq = absorbCore ? 1e-8f : rMinSq;
    if (!(r2 > effRMinSq) || (level + 1u < kEmitterLevels && r2 >= rMaxSq))
        return;

    float invR = rsqrt(r2);
    float uRad = (r2 * invR) * invKappaHL;
    float wL;
    if (uRad <= 1.f)
    {
        if (level == minL)
            wL = 1.f - fracL;
        else if (fracL > 1e-4f && level == minL + 1u)
            wL = lerp(max(0.f, 2.f * uRad - 1.f), 1.f, fracL);
        else
            wL = 2.f * uRad - 1.f;
    }
    else
    {
        wL = (level + 1u >= kEmitterLevels) ? 1.f : (2.f - uRad);
        if (level == minL)
            wL *= (1.f - fracL);
    }
    if (!(wL > 1e-5f))
        return;

    float cosE = dotEN * invR;
    if (cosE <= 1e-4f)
        return;

    float ndR = ndRaw * invR;
    bool receiverBackTrans = false;
    float cosR = 0.f;
    if (ndR > 1e-4f)
    {
        cosR = ndR;
    }
    else if (transRatio > 1e-4f && ndR < -1e-4f)
    {
        cosR = transRatio * (-ndR);
        receiverBackTrans = true;
    }
    else
    {
        return;
    }

    float3 wi = d * invR;
    float lumI = evalTileClusterRepExitantLumWithCos(totalLum, specPack, cosE, -wi);
    if (!(lumI > 1e-12f))
        return;

    float coreReg = (level == 0u) ? 0.13f : lerp(0.18f, 0.07f, saturate((uRad - 0.30f) * 0.75f));
    float frontRegSq = max(r0Sq, ((transRatio > 1e-4f) ? max(coreReg, 0.24f) : coreReg) * hL * hL);
    float backRegSq  = max(r0Sq, 0.25f * hL * hL);
    float candLum = lumI * (wL * cosR / (r2 + (receiverBackTrans ? backRegSq : frontRegSq)));
    if (!(candLum > 1e-10f))
        return;

    bool negT = dot(wi, tR) < 0.f;
    bool negB = (transRatio > 1e-4f) ? receiverBackTrans : (dot(wi, bR) < 0.f);
    float curMax;
    if (!negB)
    {
        if (!negT) { resW.x += candLum; curMax = resMaxKey.x; }
        else       { resW.y += candLum; curMax = resMaxKey.y; }
    }
    else
    {
        if (!negT) { resW.z += candLum; curMax = resMaxKey.z; }
        else       { resW.w += candLum; curMax = resMaxKey.w; }
    }
    if (curMax > 0.f && candLum <= curMax * 0.002f)
        return;

    uint pickTag = (cSlot & 0xFFFFFu) | ((repIdx & 3u) << 20u) | (receiverBackTrans ? 0x80000000u : 0u);
    uint candSeed = instSalt ^ (receiverBackTrans ? (baseCandSeed ^ 0x85ebca6bu) : baseCandSeed);
    float u = computeContinuousWorldTentUniform(posR, invLambda, candSeed);

    if (curMax <= 0.f || candLum > curMax * (1.f - u))
    {
        float gKey = candLum / max(-log(u), 1e-6f);
        if (gKey > curMax)
        {
            if (!negB)
            {
                if (!negT) { resMaxKey.x = gKey; resPick.x = pickTag; }
                else       { resMaxKey.y = gKey; resPick.y = pickTag; }
            }
            else
            {
                if (!negT) { resMaxKey.z = gKey; resPick.z = pickTag; }
                else       { resMaxKey.w = gKey; resPick.w = pickTag; }
            }
        }
    }
}

bool brickCanAffectSubBox(uint sb, float3 bMinPad, float3 bMaxPad, uint L, float rMinSq, float rMaxSq)
{
    if (gsBoxCount[sb] == 0u)
        return false;
    float3 boxMinW = gsBoxMin[sb];
    float3 boxMaxW = gsBoxMax[sb];
    float3 boxGap = max(float3(0.f), max(bMinPad - boxMaxW, boxMinW - bMaxPad));
    if (dot(boxGap, boxGap) >= rMaxSq)
        return false;
    uint sbFullCutLevel = pureGiFullCutLevelForDist(pureGiUnorderedFloat(gsBoxMaxDistOrd[sb]));
    if (L > sbFullCutLevel)
    {
        float3 boxFar = max(abs(bMaxPad - boxMinW), abs(bMinPad - boxMaxW));
        if (dot(boxFar, boxFar) <= rMinSq)
            return false;
    }
    if (gsBoxHasTrans[sb] == 0u)
    {
        float3 nMin = gsBoxNormMin[sb];
        float3 nMax = gsBoxNormMax[sb];
        float3 dBoxMin = bMinPad - boxMaxW;
        float3 dBoxMax = bMaxPad - boxMinW;
        float3 maxP = max(max(nMin * dBoxMin, nMin * dBoxMax),
                          max(nMax * dBoxMin, nMax * dBoxMax));
        if (maxP.x + maxP.y + maxP.z <= 0.f)
            return false;
    }
    return true;
}

[numthreads(8, 8, 1)]
void csSelectGiReservoirs(uint3 groupId : SV_GroupID, uint groupIdx : SV_GroupIndex)
{
    // 2x2 Z-order 4x4-quadrant lane layout: Warp 0 = top 2 quadrants (q=0,1), Warp 1 = bottom 2 quadrants (q=2,3)
    uint quadIdx  = groupIdx >> 4u;
    uint inQuad   = groupIdx & 15u;
    uint2 localXY = uint2(((quadIdx & 1u) << 2u) | (inQuad & 3u), ((quadIdx >> 1u) << 2u) | (inQuad >> 2u));
    uint2 pixXY   = groupId.xy * 8u + localXY;

    if (groupIdx == 0u)
    {
        gsTileValidCount = 0u;
        gsTileMinDistOrd = 0xFFFFFFFFu;
        gsActiveOctMask  = 0u;
    }
    if (groupIdx < 4u)
    {
        gsBoxCount[groupIdx]        = 0u;
        gsBoxHasTrans[groupIdx]     = 0u;
        gsBoxMinDistOrd[groupIdx]   = 0xFFFFFFFFu;
        gsBoxMaxDistOrd[groupIdx]   = 0u;
        gsQuadCount[groupIdx]       = 0u;
        gsQuadHasTrans[groupIdx]    = 0u;
        gsQuadMaxDistOrd[groupIdx]  = 0u;
        [unroll] for (uint a = 0u; a < 3u; ++a)
        {
            gsBoxMinOrd[groupIdx][a]      = 0xFFFFFFFFu;
            gsBoxMaxOrd[groupIdx][a]      = 0u;
            gsBoxNormMinOrd[groupIdx][a]  = 0xFFFFFFFFu;
            gsBoxNormMaxOrd[groupIdx][a]  = 0u;
            gsQuadMinOrd[groupIdx][a]     = 0xFFFFFFFFu;
            gsQuadMaxOrd[groupIdx][a]     = 0u;
            gsQuadNormMinOrd[groupIdx][a] = 0xFFFFFFFFu;
            gsQuadNormMaxOrd[groupIdx][a] = 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    bool inBounds = all(pixXY < gGiDim);
    float4 priPa = 0.f, priNi = 0.f;
    float4 secPa = 0.f, secNi = 0.f;
    bool hasPri = false, hasSec = false;
    float priTransRatio = 0.f, secTransRatio = 0.f;
    float priCamDist = 0.f, secCamDist = 0.f;
    uint priOct = 0u, secOct = 0u;

    if (inBounds)
    {
        priPa = gScreenGiPosArea[pixXY];
        if (priPa.w > 1e-16f)
        {
            hasPri = true;
            priNi = gScreenGiNormInst[pixXY];
            priTransRatio = pureGiUnpackTransRatio(asuint(priNi.w));
            priCamDist = max(0.10f, length(priPa.xyz - gCameraPos));
            priOct = pureGiOctaveBucket(priCamDist);
            uint priDistOrd = pureGiOrderedUint(priCamDist);
            InterlockedMin(gsTileMinDistOrd, priDistOrd);
            InterlockedOr(gsActiveOctMask, 1u << priOct);
            InterlockedAdd(gsTileValidCount, 1u);

            uint qpx = pureGiOrderedUint(priPa.x);
            uint qpy = pureGiOrderedUint(priPa.y);
            uint qpz = pureGiOrderedUint(priPa.z);
            InterlockedMin(gsQuadMinOrd[quadIdx][0], qpx);
            InterlockedMin(gsQuadMinOrd[quadIdx][1], qpy);
            InterlockedMin(gsQuadMinOrd[quadIdx][2], qpz);
            InterlockedMax(gsQuadMaxOrd[quadIdx][0], qpx);
            InterlockedMax(gsQuadMaxOrd[quadIdx][1], qpy);
            InterlockedMax(gsQuadMaxOrd[quadIdx][2], qpz);
            uint qnx = pureGiOrderedUint(priNi.x);
            uint qny = pureGiOrderedUint(priNi.y);
            uint qnz = pureGiOrderedUint(priNi.z);
            InterlockedMin(gsQuadNormMinOrd[quadIdx][0], qnx);
            InterlockedMin(gsQuadNormMinOrd[quadIdx][1], qny);
            InterlockedMin(gsQuadNormMinOrd[quadIdx][2], qnz);
            InterlockedMax(gsQuadNormMaxOrd[quadIdx][0], qnx);
            InterlockedMax(gsQuadNormMaxOrd[quadIdx][1], qny);
            InterlockedMax(gsQuadNormMaxOrd[quadIdx][2], qnz);
            InterlockedMax(gsQuadMaxDistOrd[quadIdx], priDistOrd);
            InterlockedAdd(gsQuadCount[quadIdx], 1u);
            if (priTransRatio > 1e-4f)
                InterlockedOr(gsQuadHasTrans[quadIdx], 1u);
        }

        secPa = gScreenGiSecPosArea[pixXY];
        if (secPa.w > 1e-16f)
        {
            hasSec = true;
            secNi = gScreenGiSecNormInst[pixXY];
            secTransRatio = pureGiUnpackTransRatio(asuint(secNi.w));
            secCamDist = max(0.10f, length(secPa.xyz - gCameraPos));
            secOct = pureGiOctaveBucket(secCamDist);
            uint secDistOrd = pureGiOrderedUint(secCamDist);
            InterlockedMin(gsTileMinDistOrd, secDistOrd);
            InterlockedOr(gsActiveOctMask, 1u << secOct);
            InterlockedAdd(gsTileValidCount, 1u);

            uint sqpx = pureGiOrderedUint(secPa.x);
            uint sqpy = pureGiOrderedUint(secPa.y);
            uint sqpz = pureGiOrderedUint(secPa.z);
            InterlockedMin(gsQuadMinOrd[quadIdx][0], sqpx);
            InterlockedMin(gsQuadMinOrd[quadIdx][1], sqpy);
            InterlockedMin(gsQuadMinOrd[quadIdx][2], sqpz);
            InterlockedMax(gsQuadMaxOrd[quadIdx][0], sqpx);
            InterlockedMax(gsQuadMaxOrd[quadIdx][1], sqpy);
            InterlockedMax(gsQuadMaxOrd[quadIdx][2], sqpz);
            uint sqnx = pureGiOrderedUint(secNi.x);
            uint sqny = pureGiOrderedUint(secNi.y);
            uint sqnz = pureGiOrderedUint(secNi.z);
            InterlockedMin(gsQuadNormMinOrd[quadIdx][0], sqnx);
            InterlockedMin(gsQuadNormMinOrd[quadIdx][1], sqny);
            InterlockedMin(gsQuadNormMinOrd[quadIdx][2], sqnz);
            InterlockedMax(gsQuadNormMaxOrd[quadIdx][0], sqnx);
            InterlockedMax(gsQuadNormMaxOrd[quadIdx][1], sqny);
            InterlockedMax(gsQuadNormMaxOrd[quadIdx][2], sqnz);
            InterlockedMax(gsQuadMaxDistOrd[quadIdx], secDistOrd);
            InterlockedAdd(gsQuadCount[quadIdx], 1u);
            if (secTransRatio > 1e-4f)
                InterlockedOr(gsQuadHasTrans[quadIdx], 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gsTileValidCount == 0u)
    {
        if (inBounds)
        {
            gGiResPickOut[pixXY]      = uint4(0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu);
            gGiResWeightOut[pixXY]    = 0.f;
            gGiSecResPickOut[pixXY]   = uint2(0x7FFFFFFFu, 0x7FFFFFFFu);
            gGiSecResWeightOut[pixXY] = 0.f;
        }
        return;
    }

    if (groupIdx == 0u)
    {
        uint mask = gsActiveOctMask;
        uint slot = 0u;
        [unroll] for (uint oct = 0u; oct < 4u; ++oct)
        {
            if ((mask & (1u << oct)) != 0u)
            {
                gsOctRemap[oct] = slot;
                ++slot;
            }
            else
            {
                gsOctRemap[oct] = 0u;
            }
        }
        gsNumBoxes = max(1u, slot);
    }
    GroupMemoryBarrierWithGroupSync();

    uint priBox = 0u, secBox = 0u;
    if (hasPri)
    {
        priBox = gsOctRemap[priOct];
        tileExpandSubBox(priBox, priPa.xyz, priNi.xyz, priTransRatio, pureGiOrderedUint(priCamDist));
    }
    if (hasSec)
    {
        secBox = gsOctRemap[secOct];
        tileExpandSubBox(secBox, secPa.xyz, secNi.xyz, secTransRatio, pureGiOrderedUint(secCamDist));
    }
    GroupMemoryBarrierWithGroupSync();

    if (groupIdx < 4u)
    {
        if (gsBoxCount[groupIdx] > 0u)
        {
            gsBoxMin[groupIdx] = float3(
                pureGiUnorderedFloat(gsBoxMinOrd[groupIdx][0]),
                pureGiUnorderedFloat(gsBoxMinOrd[groupIdx][1]),
                pureGiUnorderedFloat(gsBoxMinOrd[groupIdx][2])) - 1e-4f;
            gsBoxMax[groupIdx] = float3(
                pureGiUnorderedFloat(gsBoxMaxOrd[groupIdx][0]),
                pureGiUnorderedFloat(gsBoxMaxOrd[groupIdx][1]),
                pureGiUnorderedFloat(gsBoxMaxOrd[groupIdx][2])) + 1e-4f;
            gsBoxNormMin[groupIdx] = float3(
                pureGiUnorderedFloat(gsBoxNormMinOrd[groupIdx][0]),
                pureGiUnorderedFloat(gsBoxNormMinOrd[groupIdx][1]),
                pureGiUnorderedFloat(gsBoxNormMinOrd[groupIdx][2])) - 1e-4f;
            gsBoxNormMax[groupIdx] = float3(
                pureGiUnorderedFloat(gsBoxNormMaxOrd[groupIdx][0]),
                pureGiUnorderedFloat(gsBoxNormMaxOrd[groupIdx][1]),
                pureGiUnorderedFloat(gsBoxNormMaxOrd[groupIdx][2])) + 1e-4f;
        }
        if (gsQuadCount[groupIdx] > 0u)
        {
            gsQuadMin[groupIdx] = float3(
                pureGiUnorderedFloat(gsQuadMinOrd[groupIdx][0]),
                pureGiUnorderedFloat(gsQuadMinOrd[groupIdx][1]),
                pureGiUnorderedFloat(gsQuadMinOrd[groupIdx][2])) - 1e-4f;
            gsQuadMax[groupIdx] = float3(
                pureGiUnorderedFloat(gsQuadMaxOrd[groupIdx][0]),
                pureGiUnorderedFloat(gsQuadMaxOrd[groupIdx][1]),
                pureGiUnorderedFloat(gsQuadMaxOrd[groupIdx][2])) + 1e-4f;
            gsQuadNormMin[groupIdx] = float3(
                pureGiUnorderedFloat(gsQuadNormMinOrd[groupIdx][0]),
                pureGiUnorderedFloat(gsQuadNormMinOrd[groupIdx][1]),
                pureGiUnorderedFloat(gsQuadNormMinOrd[groupIdx][2])) - 1e-4f;
            gsQuadNormMax[groupIdx] = float3(
                pureGiUnorderedFloat(gsQuadNormMaxOrd[groupIdx][0]),
                pureGiUnorderedFloat(gsQuadNormMaxOrd[groupIdx][1]),
                pureGiUnorderedFloat(gsQuadNormMaxOrd[groupIdx][2])) + 1e-4f;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    float4 priW = float4(0.f, 0.f, 0.f, 0.f);
    float4 priMaxKey = float4(-1.f, -1.f, -1.f, -1.f);
    uint4  priP = uint4(0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu);
    float priR0Sq = 0.f, priInvLambda = 16.f;
    float3 priTR = 0.f, priBR = 0.f;
    uint priInstSalt = 0u;
    if (hasPri)
    {
        uint priPackedInst = asuint(priNi.w);
        float r0 = ((priPackedInst & kPureGiGlassBit) != 0u) ? 0.f : emitterVcmRadius(priPa.xyz, gCameraPos);
        priR0Sq = r0 * r0;
        priTR = buildWorldTangentAxis(priNi.xyz);
        priBR = cross(priNi.xyz, priTR);
        bool priIsFol = (priPackedInst & kPureGiFolBit) != 0u;
        uint priInstId = priPackedInst & kPureGiInstMask;
        priInvLambda = computeContinuousTentInvLambda(priPa.xyz, priIsFol);
        priInstSalt = emitterHash32((priInstId * 2654435761u) ^ gRandomSeed);
    }

    float2 secW = float2(0.f, 0.f);
    float2 secMaxKey = float2(-1.f, -1.f);
    uint2  secP = uint2(0x7FFFFFFFu, 0x7FFFFFFFu);
    float secR0Sq = 0.f, secInvLambda = 16.f;
    float3 secTR = 0.f;
    uint secInstSalt = 0u;
    if (hasSec)
    {
        uint secPacked = asuint(secNi.w);
        float r0 = ((secPacked & kPureGiGlassBit) != 0u) ? 0.f : emitterVcmRadius(secPa.xyz, gCameraPos);
        secR0Sq = r0 * r0;
        secTR = buildWorldTangentAxis(secNi.xyz);
        bool secIsFol = (secPacked & kPureGiFolBit) != 0u;
        uint secInstId = secPacked & kPureGiInstMask;
        secInvLambda = computeContinuousTentInvLambda(secPa.xyz, secIsFol);
        secInstSalt = emitterHash32((secInstId * 2654435761u) ^ (gRandomSeed ^ 0x9e3779b9u));
    }

    float priMinLevelF = pureGiMinLevelFloat(priCamDist);
    float secMinLevelF = pureGiMinLevelFloat(secCamDist);
    uint  priMinL      = uint(floor(priMinLevelF));
    uint  secMinL      = uint(floor(secMinLevelF));
    float tileMinDist  = pureGiUnorderedFloat(gsTileMinDistOrd);
    uint tileMinLevel  = pureGiMinLevelForDist(tileMinDist);
    float3 gridSpan    = pureGiGridSpan();
    uint cntL7         = min(gCoarseL7CountIn.Load(0u), kMaxCoarseL7Clusters);
    uint numBoxes      = gsNumBoxes;
    uint sbBrickCap    = (numBoxes == 1u) ? 48u : ((numBoxes == 2u) ? 24u : 16u);

    // Deterministic active-voxel-compacted 64-lane parallel SRAM sweep with world-locked Gumbel-Max reservoirs (zero tileSalt, zero warp-race flicker).
    [loop] for (int Li = 7; Li >= 0; --Li)
    {
        uint L = uint(Li);
        if (L < tileMinLevel)
            continue;
        float hL = gGridH0 * float(1u << L);
        float invKappaHL = 1.f / max(kEmitterRadialKappa * hL, 1e-5f);
        float rMinL = (L > 0u) ? (0.5f * kEmitterRadialKappa * hL) : 1e-4f;
        float rMaxL = 2.0f * kEmitterRadialKappa * hL;
        float rMinSqL = rMinL * rMinL;
        float rMaxSqL = rMaxL * rMaxL;
        float rMinShell0 = (L > 0u) ? rMinL : 0.f;
        float rMinSq0 = rMinShell0 * rMinShell0;
        bool checkRMax = (L + 1u < kEmitterLevels);

        if (L == 7u)
        {
            [loop] for (uint chunk7 = 0u; chunk7 < cntL7; chunk7 += kMaxTileClusters)
            {
                if (groupIdx == 0u)
                    gsSbClusterCount[0] = 0u;
                GroupMemoryBarrierWithGroupSync();

                uint chunkEnd7 = min(chunk7 + kMaxTileClusters, cntL7);
                [loop] for (uint i = chunk7 + groupIdx; i < chunkEnd7; i += 64u)
                {
                    uint cSlot = gCoarseL7SlotsIn[i];
                    BakedCluster bc = gBakedClustersIn[cSlot];
                    if (bc.totalScaled9e5 == 0u) continue;
                    float tLum = pureGiLum(emitterUnpackRgb9e5(bc.totalScaled9e5) * 8.f);
                    if (!(tLum > 1e-12f)) continue;
                    uint mRep = emitterHash32(cSlot ^ gRandomSeed) % 3u;
                    uint2 pnRep = selectClusterRepPosNorm(bc, mRep);
                    float3 evPos  = emitterUnpackGridPos(pnRep, gGridOrigin, gridSpan);
                    float3 evOutN = emitterUnpackGridNorm(pnRep);
                    uint affMask = 0u;
                    [loop] for (uint sb = 0u; sb < numBoxes; ++sb)
                    {
                        if (repCanAffectSubBoxFast(sb, evPos, evOutN, 7u, false, rMinSq0, rMaxSqL))
                            affMask |= (1u << sb);
                    }
                    if (affMask != 0u)
                    {
                        uint dst = 0u;
                        InterlockedAdd(gsSbClusterCount[0], 1u, dst);
                        if (dst < kMaxTileClusters)
                        {
                            uint specP = bc.specPack;
                            uint qMask = computeClusterPriQuadMask(evPos, evOutN, 7u, false, rMinSq0, rMaxSqL);
                            uint packedMeta = (cSlot & 0xFFFFFu) | (affMask << 20u) | (mRep << 24u) | ((specP != 0u) ? (1u << 26u) : 0u) | (qMask << 27u);
                            uint bSeed = (8u * 0x9e3779b9u) ^ pnRep.x ^ emitterHash32(pnRep.y ^ (mRep * 0x9e3779b9u));
                            gsTilePosLum[dst]      = float4(evPos, tLum);
                            gsTileNormSeed[dst]    = float4(evOutN, asfloat(bSeed));
                            gsTileClusterMeta[dst] = packedMeta;
                            if (specP != 0u)
                                gsTileSpecPack[dst] = specP;
                        }
                    }
                }
                GroupMemoryBarrierWithGroupSync();

                uint eval7 = min(gsSbClusterCount[0], kMaxTileClusters);
                uint quadReq7 = 1u << (27u + quadIdx);
                uint priReq7  = (1u << (20u + priBox)) | quadReq7;
                uint secReq7  = (1u << (20u + secBox)) | quadReq7;
                if (hasPri && 7u >= priMinL)
                {
                    [loop] for (uint i = 0u; i < eval7; ++i)
                    {
                        uint meta = gsTileClusterMeta[i];
                        if ((meta & priReq7) != priReq7) continue;
                        float4 posLum   = gsTilePosLum[i];
                        float4 normSeed = gsTileNormSeed[i];
                        uint cSlot = meta & 0xFFFFFu;
                        uint mRep  = (meta >> 24u) & 3u;
                        uint specP = ((meta & (1u << 26u)) != 0u) ? gsTileSpecPack[i] : 0u;
                        considerTileClusterRepPri4(
                            posLum.xyz, normSeed.xyz, posLum.w, specP, cSlot, mRep, asuint(normSeed.w), 7u, hL,
                            rMinSqL, rMaxSqL, invKappaHL, priMinLevelF,
                            priPa.xyz, priInvLambda, priNi.xyz, priTransRatio, priR0Sq, priTR, priBR, priInstSalt,
                            priW, priMaxKey, priP);
                    }
                }
                if (hasSec && 7u >= secMinL)
                {
                    [loop] for (uint i = 0u; i < eval7; ++i)
                    {
                        uint meta = gsTileClusterMeta[i];
                        if ((meta & secReq7) != secReq7) continue;
                        float4 posLum   = gsTilePosLum[i];
                        float4 normSeed = gsTileNormSeed[i];
                        uint cSlot = meta & 0xFFFFFu;
                        uint mRep  = (meta >> 24u) & 3u;
                        uint specP = ((meta & (1u << 26u)) != 0u) ? gsTileSpecPack[i] : 0u;
                        considerTileClusterRep(
                            posLum.xyz, normSeed.xyz, posLum.w, specP, cSlot, mRep, asuint(normSeed.w), 7u, hL,
                            rMinSqL, rMaxSqL, invKappaHL, secMinLevelF, true,
                            secPa.xyz, secInvLambda, secNi.xyz, secTransRatio, secR0Sq, secTR, secInstSalt,
                            secW, secMaxKey, secP);
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }
            continue;
        }

        float rPad = 1.85f * kEmitterRadialKappa * hL + 0.004f;
        int3 gridDim = int3(1024 >> L, 256 >> L, 1024 >> L);

        if (groupIdx == 0u)
            gsNonEmptyBrickCount = 0u;
        if (groupIdx < 4u)
        {
            gsSbClusterCount[groupIdx] = 0u;
            gsSbBrickCount[groupIdx]   = 0u;
            gsSbNumSuper[groupIdx]     = 0u;
            uint boxMinLvl = pureGiMinLevelForDist(pureGiUnorderedFloat(gsBoxMinDistOrd[groupIdx]));
            if (groupIdx < numBoxes && gsBoxCount[groupIdx] > 0u && L >= boxMinLvl)
            {
                int3 cMinB = max(int3(floor((gsBoxMin[groupIdx] - rPad - gGridOrigin) / hL)), int3(0));
                int3 cMaxB = min(int3(floor((gsBoxMax[groupIdx] + rPad - gGridOrigin) / hL)), gridDim - 1);
                gsBoxCMin[groupIdx] = cMinB;
                gsBoxCMax[groupIdx] = cMaxB;
                if (all(cMinB <= cMaxB))
                {
                    uint3 bMinS  = uint3(cMinB) >> 2u;
                    uint3 bMaxS  = uint3(cMaxB) >> 2u;
                    uint3 bSpanS = bMaxS - bMinS + 1u;
                    uint  nRawS  = bSpanS.x * bSpanS.y * bSpanS.z;
                    uint3 kSh; uint strP2;
                    decomposeBrickStride(nRawS, max(12u, (sbBrickCap * 3u) / 4u), kSh, strP2);
                    uint3 sMinS  = bMinS >> kSh;
                    uint3 sMaxS  = bMaxS >> kSh;
                    uint3 sSpanS = sMaxS - sMinS + 1u;
                    gsSbBMin[groupIdx]     = bMinS;
                    gsSbBMax[groupIdx]     = bMaxS;
                    gsSbKShift[groupIdx]   = kSh;
                    gsSbSMin[groupIdx]     = sMinS;
                    gsSbSSpan[groupIdx]    = sSpanS;
                    gsSbNumSuper[groupIdx] = sSpanS.x * sSpanS.y * sSpanS.z;
                    gsSbStride[groupIdx]   = strP2;
                }
            }
            else
            {
                gsBoxCMin[groupIdx] = int3(1);
                gsBoxCMax[groupIdx] = int3(0);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        int3 uMin = int3(1), uMax = int3(0);
        {
            int3 accMin = int3(0x7FFFFFFF), accMax = int3(-0x7FFFFFFF);
            [unroll] for (uint sb = 0u; sb < 4u; ++sb)
            {
                if (sb < numBoxes && all(gsBoxCMin[sb] <= gsBoxCMax[sb]))
                {
                    accMin = min(accMin, gsBoxCMin[sb]);
                    accMax = max(accMax, gsBoxCMax[sb]);
                }
            }
            uMin = accMin;
            uMax = accMax;
        }
        uint numUnionBricks = 0u;
        uint3 ubMin = 0u, ubMax = 0u, ubSpan = 0u;
        if (all(uMin <= uMax))
        {
            ubMin  = uint3(uMin) >> 2u;
            ubMax  = uint3(uMax) >> 2u;
            ubSpan = ubMax - ubMin + 1u;
            numUnionBricks = ubSpan.x * ubSpan.y * ubSpan.z;
        }

        bool useUnionBricks = (numBoxes <= 1u) || (numUnionBricks <= 64u);
        if (useUnionBricks)
        {
            if (numUnionBricks > 0u)
            {
                uint3 uKShift; uint stridePow2;
                uint targetUnionB = (L <= 2u) ? 24u : 48u;
                decomposeBrickStride(numUnionBricks, targetUnionB, uKShift, stridePow2);
                uint3 usMin  = ubMin >> uKShift;
                uint3 usMax  = ubMax >> uKShift;
                uint3 usSpan = usMax - usMin + 1u;
                uint numUnionSuper = usSpan.x * usSpan.y * usSpan.z;
                uint sxy = usSpan.x * usSpan.y;
                [loop] for (uint sIdx = groupIdx; sIdx < numUnionSuper; sIdx += 64u)
                {
                    uint szOff = sIdx / sxy;
                    uint rem   = sIdx - szOff * sxy;
                    uint syOff = rem / usSpan.x;
                    uint sxOff = rem - syOff * usSpan.x;
                    uint3 b    = pickWorldBrickInSuper(usMin + uint3(sxOff, syOff, szOff), uKShift, L);
                    if (any(b < ubMin) || any(b > ubMax))
                        continue;

                    float3 bMinPad = gGridOrigin + float3(b << 2u) * hL - 0.003f;
                    float3 bMaxPad = bMinPad + 4.f * hL + 0.006f;

                    uint bSubMask = 0u;
                    uint subLo = 0u, subHi = 0u;
                    [loop] for (uint sb = 0u; sb < numBoxes; ++sb)
                    {
                        int3 sbMinC = gsBoxCMin[sb];
                        int3 sbMaxC = gsBoxCMax[sb];
                        if (all(sbMinC <= sbMaxC) && brickCanAffectSubBox(sb, bMinPad, bMaxPad, L, rMinSq0, rMaxSqL))
                        {
                            bSubMask |= (1u << sb);
                            uint sLo, sHi;
                            computeBrickRangeSubmask(b, sbMinC, sbMaxC, sLo, sHi);
                            subLo |= sLo;
                            subHi |= sHi;
                        }
                    }
                    if (bSubMask != 0u && ((subLo | subHi) != 0u))
                    {
                        uint2 bMask = 0u;
                        bool hasB = true;
                        if (L >= 3u)
                            bMask = gDenseBricksIn.Load2(emitterDenseBrickIndex(L, b) * 8u);
                        else
                            hasB = lookupFineBrickMask(L, b, bMask);

                        bMask.x &= subLo;
                        bMask.y &= subHi;
                        if (hasB && ((bMask.x | bMask.y) != 0u))
                        {
                            uint dst = 0u;
                            InterlockedAdd(gsNonEmptyBrickCount, 1u, dst);
                            if (dst < kMaxNonEmptyBricks)
                            {
                                uint packB = (b.x & 0xFFu) | ((b.z & 0xFFu) << 8u) | ((b.y & 0x3Fu) << 16u) | ((bSubMask & 0xFu) << 22u);
                                gsNonEmptyBricks[dst] = uint4(packB, bMask.x, bMask.y, stridePow2);
                            }
                        }
                    }
                }
            }
        }
        else
        {
            // All 64 lanes cooperatively sweep world-fixed super-bricks of each octave sub-box
            [loop] for (uint sb = 0u; sb < numBoxes; ++sb)
            {
                uint numSuper = gsSbNumSuper[sb];
                if (numSuper == 0u)
                    continue;
                int3  sbMinC     = gsBoxCMin[sb];
                int3  sbMaxC     = gsBoxCMax[sb];
                uint3 sbBMin     = gsSbBMin[sb];
                uint3 sbBMax     = gsSbBMax[sb];
                uint3 sbKShift   = gsSbKShift[sb];
                uint3 sbSMin     = gsSbSMin[sb];
                uint3 sbSSpan    = gsSbSSpan[sb];
                uint  stridePow2 = gsSbStride[sb];
                uint  sxy        = sbSSpan.x * sbSSpan.y;
                uint  sbBit      = 1u << sb;
                uint  primeSb    = ((numSuper % 197u) != 0u) ? 197u : 199u;
                if ((numSuper % primeSb) == 0u) primeSb = 211u;

                [loop] for (uint sIter = groupIdx; sIter < numSuper; sIter += 64u)
                {
                    uint sIdx  = (numSuper > 1u && (numSuper % primeSb) != 0u) ? ((sIter * primeSb + L * 17u + 5u) % numSuper) : sIter;
                    uint szOff = sIdx / sxy;
                    uint rem   = sIdx - szOff * sxy;
                    uint syOff = rem / sbSSpan.x;
                    uint sxOff = rem - syOff * sbSSpan.x;
                    uint3 b    = pickWorldBrickInSuper(sbSMin + uint3(sxOff, syOff, szOff), sbKShift, L);
                    if (any(b < sbBMin) || any(b > sbBMax))
                        continue;

                    float3 bMinPad = gGridOrigin + float3(b << 2u) * hL - 0.003f;
                    float3 bMaxPad = bMinPad + 4.f * hL + 0.006f;
                    if (brickCanAffectSubBox(sb, bMinPad, bMaxPad, L, rMinSq0, rMaxSqL))
                    {
                        uint subLo, subHi;
                        computeBrickRangeSubmask(b, sbMinC, sbMaxC, subLo, subHi);
                        if ((subLo | subHi) != 0u)
                        {
                            uint2 bMask = 0u;
                            bool hasB = true;
                            if (L >= 3u)
                                bMask = gDenseBricksIn.Load2(emitterDenseBrickIndex(L, b) * 8u);
                            else
                                hasB = lookupFineBrickMask(L, b, bMask);

                            bMask.x &= subLo;
                            bMask.y &= subHi;
                            if (hasB && ((bMask.x | bMask.y) != 0u))
                            {
                                uint sbDst = 0u;
                                InterlockedAdd(gsSbBrickCount[sb], 1u, sbDst);
                                if (sbDst < sbBrickCap)
                                {
                                    uint compactDst = 0u;
                                    InterlockedAdd(gsNonEmptyBrickCount, 1u, compactDst);
                                    if (compactDst < kMaxNonEmptyBricks)
                                    {
                                        uint packB = (b.x & 0xFFu) | ((b.z & 0xFFu) << 8u) | ((b.y & 0x3Fu) << 16u)
                                                   | ((sbBit & 0xFu) << 22u) | (sb << 26u);
                                        gsNonEmptyBricks[compactDst] = uint4(packB, bMask.x, bMask.y, stridePow2);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        uint activeBricks = min(gsNonEmptyBrickCount, kMaxNonEmptyBricks);
        float unionCapScale = (useUnionBricks && gsNonEmptyBrickCount > kMaxNonEmptyBricks)
            ? (float(gsNonEmptyBrickCount) / float(kMaxNonEmptyBricks))
            : 1.f;
        uint priBitL = 1u << (20u + priBox);
        uint secBitL = 1u << (20u + secBox);

        const uint kBrickChunkStep = 16u; // 16 bricks * 64 voxels = 1024 == kMaxActiveVoxels (exact zero-overflow bound)
        [loop] for (uint chunkB = 0u; chunkB < activeBricks; chunkB += kBrickChunkStep)
        {
            if (groupIdx == 0u)
            {
                gsSbClusterCount[0] = 0u;
                gsActiveVoxelCount  = 0u;
            }
            GroupMemoryBarrierWithGroupSync();

            // 64-lane parallel active-voxel compaction: 16 bricks x 4 16-bit quarters = 64 lanes simultaneously
            uint chunkEndB = min(chunkB + kBrickChunkStep, activeBricks);
            uint localB    = groupIdx >> 2u;
            uint quarter   = groupIdx & 3u;
            uint biPack    = chunkB + localB;
            uint mask16    = 0u;
            if (biPack < chunkEndB)
            {
                uint4 nbPack = gsNonEmptyBricks[biPack];
                uint word32  = (quarter < 2u) ? nbPack.y : nbPack.z;
                mask16       = ((quarter & 1u) != 0u) ? (word32 >> 16u) : (word32 & 0xFFFFu);
            }
            uint qCnt = countbits(mask16);
            if (qCnt > 0u)
            {
                uint dstBase = 0u;
                InterlockedAdd(gsActiveVoxelCount, qCnt, dstBase);
                uint vBase = (biPack << 6u) | (quarter << 4u);
                [loop] while (mask16 != 0u)
                {
                    uint bit = firstbitlow(mask16);
                    mask16 &= mask16 - 1u;
                    gsActiveVoxels[dstBase++] = vBase | bit;
                }
            }
            GroupMemoryBarrierWithGroupSync();

            // 100%-occupied 64-lane parallel DRAM voxel & cluster fetch (eliminates 93% sparse-brick warp divergence)
            uint numActVoxels = gsActiveVoxelCount;
            [loop] for (uint vi = groupIdx; vi < numActVoxels; vi += 64u)
            {
                uint packedBV = gsActiveVoxels[vi];
                uint bi       = packedBV >> 6u;
                uint vIdx     = packedBV & 63u;
                uint4 nb      = gsNonEmptyBricks[bi];
                uint bSubMask = (nb.x >> 22u) & 0xFu;

                uint3 b = uint3(nb.x & 0xFFu, (nb.x >> 16u) & 0x3Fu, (nb.x >> 8u) & 0xFFu);
                uint3 c = (b << 2u) + uint3(vIdx & 3u, (vIdx >> 2u) & 3u, vIdx >> 4u);
                float3 vMinPad = gGridOrigin + float3(c) * hL - 0.006f;
                float3 vMaxPad = vMinPad + hL + 0.012f;

                uint vSubMask = 0u;
                [loop] for (uint m = bSubMask; m != 0u; m &= m - 1u)
                {
                    uint sb = firstbitlow(m);
                    if (brickCanAffectSubBox(sb, vMinPad, vMaxPad, L, rMinSq0, rMaxSqL))
                        vSubMask |= (1u << sb);
                }

                uint fMask, inlineSlot;
                if (vSubMask != 0u && lookupVoxelFaceAndSlot(L, c, fMask, inlineSlot))
                {
                    bool singleFace = ((fMask & (fMask - 1u)) == 0u);
                    float brickCapScale = unionCapScale;
                    if (!useUnionBricks)
                    {
                        uint sbOwner = (nb.x >> 26u) & 3u;
                        uint sbRaw   = gsSbBrickCount[sbOwner];
                        brickCapScale = (sbRaw > sbBrickCap) ? (float(sbRaw) / float(sbBrickCap)) : 1.f;
                    }
                    float bWeight = float(nb.w) * brickCapScale;

                    [loop] while (fMask != 0u)
                    {
                        uint face = firstbitlow(fMask);
                        fMask &= fMask - 1u;

                        uint octSubMask = 0u;
                        [loop] for (uint m = vSubMask; m != 0u; m &= m - 1u)
                        {
                            uint sb = firstbitlow(m);
                            if (octantCanFaceSubBox(sb, face, vMinPad, vMaxPad))
                                octSubMask |= (1u << sb);
                        }
                        if (octSubMask == 0u)
                            continue;

                        uint cSlot = inlineSlot;
                        bool hasSlot = singleFace ? (cSlot < kValidClusterSlotLimit) : lookupClusterSlot(L, c, face, cSlot);
                        if (!hasSlot)
                            continue;

                        BakedCluster bc = gBakedClustersIn[cSlot];
                        if (bc.totalScaled9e5 == 0u)
                            continue;

                        uint mRep     = emitterHash32(cSlot ^ gRandomSeed) % 3u;
                        uint2 pnRep   = selectClusterRepPosNorm(bc, mRep);
                        float3 evPos  = emitterUnpackGridPos(pnRep, gGridOrigin, gridSpan);
                        float3 evOutN = emitterUnpackGridNorm(pnRep);
                        uint affMask = 0u;
                        [loop] for (uint m = octSubMask; m != 0u; m &= m - 1u)
                        {
                            uint sb = firstbitlow(m);
                            if (repCanAffectSubBoxFast(sb, evPos, evOutN, L, checkRMax, rMinSq0, rMaxSqL))
                                affMask |= (1u << sb);
                        }
                        if (affMask != 0u)
                        {
                            float tLum = pureGiLum(emitterUnpackRgb9e5(bc.totalScaled9e5) * 8.f) * bWeight;
                            if (!(tLum > 1e-12f))
                                continue;
                            uint dst = 0u;
                            InterlockedAdd(gsSbClusterCount[0], 1u, dst);
                            if (dst < kMaxTileClusters)
                            {
                                uint specP = bc.specPack;
                                uint qMask = computeClusterPriQuadMask(evPos, evOutN, L, checkRMax, rMinSq0, rMaxSqL);
                                uint packedMeta = (cSlot & 0xFFFFFu) | (affMask << 20u) | (mRep << 24u) | ((specP != 0u) ? (1u << 26u) : 0u) | (qMask << 27u);
                                uint bSeed = ((L + 1u) * 0x9e3779b9u) ^ pnRep.x ^ emitterHash32(pnRep.y ^ (mRep * 0x9e3779b9u));
                                gsTilePosLum[dst]      = float4(evPos, tLum);
                                gsTileNormSeed[dst]    = float4(evOutN, asfloat(bSeed));
                                gsTileClusterMeta[dst] = packedMeta;
                                if (specP != 0u)
                                    gsTileSpecPack[dst] = specP;
                            }
                        }
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();

            uint rawChunk = gsSbClusterCount[0];
            uint evalChunk = min(rawChunk, kMaxTileClusters);
            float scaleChunk = (rawChunk > kMaxTileClusters) ? (float(rawChunk) / float(kMaxTileClusters)) : 1.f;
            uint quadReqL = 1u << (27u + quadIdx);
            uint priReqL  = priBitL | quadReqL;
            uint secReqL  = secBitL | quadReqL;
            if (hasPri && L >= priMinL)
            {
                [loop] for (uint i = 0u; i < evalChunk; ++i)
                {
                    uint meta = gsTileClusterMeta[i];
                    if ((meta & priReqL) != priReqL) continue;
                    float4 posLum   = gsTilePosLum[i];
                    float4 normSeed = gsTileNormSeed[i];
                    uint cSlot = meta & 0xFFFFFu;
                    uint mRep  = (meta >> 24u) & 3u;
                    uint specP = ((meta & (1u << 26u)) != 0u) ? gsTileSpecPack[i] : 0u;
                    considerTileClusterRepPri4(
                        posLum.xyz, normSeed.xyz, posLum.w * scaleChunk, specP, cSlot, mRep, asuint(normSeed.w), L, hL,
                        rMinSqL, rMaxSqL, invKappaHL, priMinLevelF,
                        priPa.xyz, priInvLambda, priNi.xyz, priTransRatio, priR0Sq, priTR, priBR, priInstSalt,
                        priW, priMaxKey, priP);
                }
            }
            if (hasSec && L >= secMinL)
            {
                [loop] for (uint i = 0u; i < evalChunk; ++i)
                {
                    uint meta = gsTileClusterMeta[i];
                    if ((meta & secReqL) != secReqL) continue;
                    float4 posLum   = gsTilePosLum[i];
                    float4 normSeed = gsTileNormSeed[i];
                    uint cSlot = meta & 0xFFFFFu;
                    uint mRep  = (meta >> 24u) & 3u;
                    uint specP = ((meta & (1u << 26u)) != 0u) ? gsTileSpecPack[i] : 0u;
                    considerTileClusterRep(
                        posLum.xyz, normSeed.xyz, posLum.w * scaleChunk, specP, cSlot, mRep, asuint(normSeed.w), L, hL,
                        rMinSqL, rMaxSqL, invKappaHL, secMinLevelF, true,
                        secPa.xyz, secInvLambda, secNi.xyz, secTransRatio, secR0Sq, secTR, secInstSalt,
                        secW, secMaxKey, secP);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (!inBounds)
        return;

    gGiResPickOut[pixXY]      = hasPri ? priP : uint4(0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu);
    gGiResWeightOut[pixXY]    = hasPri ? priW : 0.f;
    gGiSecResPickOut[pixXY]   = hasSec ? secP : uint2(0x7FFFFFFFu, 0x7FFFFFFFu);
    gGiSecResWeightOut[pixXY] = hasSec ? secW : 0.f;
}

bool pureGiSampleSheet(float3 posW, float3 normT, uint ownerT, out float3 sheetE)
{
    sheetE = 0.f;
    uint numSheets = min(gSheetControl[0], 64u);
    if (numSheets == 0u) return false;
    if ((gSheetControl[1] & (1u << (ownerT & 31u))) == 0u) return false;

    float3 rel = posW - gSceneCenter;
    uint bestS = 0xFFFFFFFFu;
    float bestSc = -1e30f;
    float2 bestC64 = 0.f;
    float bestExtW = 1.f;
    [loop] for (uint s = 0u; s < numSheets; ++s)
    {
        PureGiSheetInfo sh = gSheets[s];
        if ((sh.owner & 0xFFFFu) != ownerT) continue;
        float nd = dot(sh.normal, normT);
        if (nd < 0.935f) continue;
        float pErr = abs(dot(rel, sh.normal) - sh.planeD);
        if (pErr > sh.planeTol) continue;

        float2 chart64 = ((float2(dot(rel, sh.tu), dot(rel, sh.tv)) - float2(sh.originU, sh.originV)) * sh.invCellSize) * 0.125f;
        if (any(chart64 < 0.25f) || any(chart64 >= float(kGiSheetDim) - 0.25f)) continue;
        float sc = nd - 6.0f * pErr;
        if (sc > bestSc)
        {
            bestSc = sc;
            bestS = s;
            bestC64 = chart64;
            uint w16 = sh.owner >> 16u;
            bestExtW = (w16 > 0u) ? saturate(float(w16) * (1.f / 65535.f)) : 1.f;
        }
    }
    if (bestS < numSheets)
    {
        float2 g = bestC64 - 0.5f;
        int2 b = int2(floor(g));
        float2 f = clamp(g - float2(b), 0.f, 1.f);
        float fx = f.x, itx = 1.f - fx, fx2 = fx * fx, fx3 = fx2 * fx;
        float wx[4] = { (itx * itx * itx) * (1.f / 6.f), (3.f * fx3 - 6.f * fx2 + 4.f) * (1.f / 6.f), (-3.f * fx3 + 3.f * fx2 + 3.f * fx + 1.f) * (1.f / 6.f), fx3 * (1.f / 6.f) };
        float fy = f.y, ity = 1.f - fy, fy2 = fy * fy, fy3 = fy2 * fy;
        float wy[4] = { (ity * ity * ity) * (1.f / 6.f), (3.f * fy3 - 6.f * fy2 + 4.f) * (1.f / 6.f), (-3.f * fy3 + 3.f * fy2 + 3.f * fy + 1.f) * (1.f / 6.f), fy3 * (1.f / 6.f) };
        uint baseIdx = bestS * kGiSheetCells;
        float3 sumE = 0.f;
        float wSum = 0.f;
        [unroll] for (int dy = 0; dy < 4; ++dy)
        {
            float wwy = wy[dy];
            if (wwy <= 1e-4f) continue;
            [unroll] for (int dx = 0; dx < 4; ++dx)
            {
                float w = wwy * wx[dx];
                if (w <= 1e-4f) continue;
                int2 q = clamp(b + int2(dx - 1, dy - 1), int2(0), int(kGiSheetDim) - 1);
                float4 ir = gSheetGiIrradIn[baseIdx + uint(q.y) * kGiSheetDim + uint(q.x)];
                if (ir.a > 0.f)
                {
                    sumE += w * ir.rgb;
                    wSum += w;
                }
            }
        }
        if (wSum > 1e-5f)
        {
            sheetE = max(0.f, (sumE / wSum) * bestExtW);
            return true;
        }
    }
    return false;
}

// ============================================================================
// Pass 3b: Slim Single-RayQuery Visibility Trace + Short-Range VCM Merge
// ============================================================================

#if HRENDER_GI_ENABLE_RAYQUERY
bool traceGiVisibilityRay(float3 posR, float3 normR, float cellSide, bool isFol, float3 dir, float dist, out float hitDistOut)
{
    hitDistOut = dist;
    float bias = isFol
        ? clamp(0.65f * cellSide, 0.006f, 0.035f)
        : min(0.0025f, max(5e-4f, 0.15f * cellSide));
    float tMax = dist - max(0.005f, 0.003f * dist);
    if (tMax <= bias + 2e-4f)
        return true;
    float3 rayOrigin = computeRayOrigin(posR, normR) + normR * bias;
    if (!all(isfinite(rayOrigin)) || !all(isfinite(dir)))
        return false;

    RayDesc rd = Ray(rayOrigin, dir, 1e-4f, tMax).toRayDesc();
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rq;
    rq.TraceRayInline(gScene.rtAccel, RAY_FLAG_NONE, 0xff, rd);
    while (rq.Proceed())
    {
        if (rq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            const TriangleHit hit = getCandidateTriangleHit(rq);
            const VertexData v = gScene.getVertexData(hit);
            const uint matID = gScene.getMaterialID(hit.instanceID);
            if (gScene.materials.alphaTest(v, matID, 0.f))
                continue;
            rq.CommitNonOpaqueTriangleHit();
        }
    }
    if (rq.CommittedStatus() == COMMITTED_NOTHING)
        return true;
    hitDistOut = max(0.01f, rq.CommittedRayT());
    return false;
}

[numthreads(8, 8, 1)]
void csTraceGiReservoirs(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gGiDim))
        return;

    uint4 priPicks   = gGiResPickIn[id.xy];
    float4 priWeight = gGiResWeightIn[id.xy];
    uint2 secPicks   = gGiSecResPickIn[id.xy];
    float2 secWeight = gGiSecResWeightIn[id.xy];
    uint selfIdx     = id.y * gGiDim.x + id.x;
    float3 gridSpan  = pureGiGridSpan();

    // Unified single-RayQuery loop over Primary (facet 0, K=4 stratified quadrants / front-back) and Secondary (facet 1, K=2) facets.
    [loop] for (uint facet = 0u; facet < 2u; ++facet)
    {
        float4 pa = (facet == 0u) ? gScreenGiPosArea[id.xy] : gScreenGiSecPosArea[id.xy];
        if (!(pa.w > 1e-16f))
        {
            if (facet == 0u)
            {
                gScreenGiIrradOut[id.xy]    = 0.f;
                gScreenGiDirIrradOut[id.xy] = 0.f;
            }
            else
            {
                gScreenGiSecIrradOut[id.xy]    = 0.f;
                gScreenGiSecDirIrradOut[id.xy] = 0.f;
            }
            continue;
        }

        float4 normInst4 = (facet == 0u) ? gScreenGiNormInst[id.xy] : gScreenGiSecNormInst[id.xy];
        float3 normR = normInst4.xyz;
        bool isFolFacet = (asuint(normInst4.w) & 0x80000000u) != 0u;
        float camDist = max(length(pa.xyz - gCameraPos), 0.12f);
        float pxSide = max(gPixelWorldScale, 5e-4f) * camDist;
        float effArea = max(pa.w, max(pxSide * pxSide, 1e-7f));
        float cellSide = sqrt(effArea);

        uint numQ = (facet == 0u) ? 4u : 2u;
        float wFacetTotal = (facet == 0u) ? dot(priWeight, float4(1.f)) : (secWeight.x + secWeight.y);

        float3 eConn = 0.f, mConn = 0.f;
        float hitWSum = 0.f, hitSqrtSum = 0.f;
        [loop] for (uint q = 0u; q < numQ; ++q)
        {
            float w = (facet == 0u) ? priWeight[q] : ((q == 0u) ? secWeight.x : secWeight.y);
            uint pick = (facet == 0u) ? priPicks[q] : ((q == 0u) ? secPicks.x : secPicks.y);
            uint cSlot = pick & 0xFFFFFu;
            if (!(w > 1e-10f) || cSlot >= kValidClusterSlotLimit)
                continue;

            uint repIdx = (pick >> 20u) & 3u;
            bool receiverBackTrans = (pick & 0x80000000u) != 0u;
            BakedCluster bc = gBakedClustersIn[cSlot];
            float3 evPos, evOutN;
            emitterUnpackGridPosNorm(selectClusterRepPosNorm(bc, repIdx), gGridOrigin, gridSpan, evPos, evOutN);

            float3 d = evPos - pa.xyz;
            float dist = length(d);
            if (!(dist > 1e-5f))
                continue;
            float3 wi = d / dist;
            float3 exitantI = evalBakedClusterRepExitant(bc, evOutN, -wi);
            float lumI = pureGiLum(exitantI);
            if (!(lumI > 1e-12f))
                continue;

            float hitDist = dist;
            bool vis = traceGiVisibilityRay(pa.xyz, receiverBackTrans ? (-normR) : normR, cellSide, isFolFacet, wi, dist, hitDist);
            hitWSum += w;
            hitSqrtSum += w * sqrt(clamp(hitDist, 0.04f, 6.0f));
            if (vis)
            {
                eConn += w * min(exitantI / lumI, float3(8.f));
                if (!receiverBackTrans)
                    mConn += w * wi;
            }
        }

        float3 rawMergeFlux = (facet == 0u) ? pureGiReadFlux3(gScreenGiFluxIn, selfIdx) : pureGiReadFlux3(gScreenGiSecFluxIn, selfIdx);
        uint4 dirRaw = (facet == 0u) ? gScreenGiDirFluxIn.Load4(16u * selfIdx) : gScreenGiSecDirFluxIn.Load4(16u * selfIdx);
        float3 eMerge = rawMergeFlux / effArea;
        if (!all(isfinite(eMerge))) eMerge = 0.f;
        float rawDsdLum = asfloat(dirRaw.w);
        float yDsd = (isfinite(rawDsdLum) && rawDsdLum > 0.f) ? (rawDsdLum / effArea) : 0.f;

        uint packedFacet = asuint(normInst4.w);
        // Close-up underwater primary facets (where screen pixel world size < 1.35 mm and kPureGiGlassBit == 0)
        // receive sparse unpaired D-S+-D arrivals directly into 4x4 cells; pre-gather an isotropic stride-2 coplanar
        // Gaussian over unpaired flux & luminance to eliminate single-cell impulses & waffle blocks without touching standard views.
        if (facet == 0u && (packedFacet & kPureGiGlassBit) == 0u && pxSide < 0.00135f)
        {
            float3 smDsdFlux = 0.f;
            float smDsdLum = 0.f;
            float smArea = 0.f;
            float maxPlaneErr = max(1.5f * cellSide, 0.015f);
            [unroll] for (int gy = -2; gy <= 2; ++gy)
            {
                [unroll] for (int gx = -2; gx <= 2; ++gx)
                {
                    int2 q = int2(id.xy) + int2(gx * 2, gy * 2);
                    if (any(q < 0) || any(q >= int2(gGiDim))) continue;
                    float4 paQ = gScreenGiPosArea[q];
                    if (paQ.w <= 1e-16f) continue;
                    float4 niQ = gScreenGiNormInst[q];
                    if ((asuint(niQ.w) & kPureGiGlassBit) != 0u) continue;
                    if (dot(niQ.xyz, normR) < 0.88f) continue;
                    if (abs(dot(paQ.xyz - pa.xyz, normR)) > maxPlaneErr) continue;

                    uint qIdx = uint(q.y) * gGiDim.x + uint(q.x);
                    float3 qFlux = pureGiReadFlux3(gScreenGiFluxIn, qIdx);
                    uint qDsdBits = gScreenGiDirFluxIn.Load(16u * qIdx + 12u);
                    float qDsdLum = asfloat(qDsdBits);
                    float qEffArea = max(paQ.w, max(pxSide * pxSide, 1e-7f));
                    float qLumFlux = max(pureGiLum(qFlux), 1e-12f);
                    float qDsdFrac = (isfinite(qDsdLum) && qDsdLum > 0.f) ? saturate(qDsdLum / qLumFlux) : 0.f;

                    float r2 = float(gx * gx + gy * gy) * 4.0f;
                    float w = exp(-r2 / 8.0f);
                    smDsdFlux += w * (qFlux * qDsdFrac);
                    smDsdLum += w * (isfinite(qDsdLum) && qDsdLum > 0.f ? qDsdLum : 0.f);
                    smArea += w * qEffArea;
                }
            }
            if (smArea > 1e-12f)
            {
                float lumRawF = pureGiLum(rawMergeFlux);
                float selfDsdFrac = (lumRawF > 1e-12f && isfinite(rawDsdLum) && rawDsdLum > 0.f) ? saturate(rawDsdLum / lumRawF) : 0.f;
                float3 pairedMergeE = (rawMergeFlux * (1.f - selfDsdFrac)) / effArea;
                float3 smoothDsdE = smDsdFlux / smArea;
                if (all(isfinite(pairedMergeE)) && all(isfinite(smoothDsdE)))
                {
                    eMerge = pairedMergeE + smoothDsdE;
                    yDsd = smDsdLum / smArea;
                }
            }
        }

        float yMerge = pureGiLum(eMerge);
        float mergeCap = max(0.85f * wFacetTotal, 0.18f) + min((pxSide < 0.00135f ? 2.4f : 1.0f) * yDsd, 16.0f);
        float mergeScale = (yMerge > mergeCap) ? (mergeCap / yMerge) : 1.f;
        eMerge *= mergeScale;

        float yMergeFlux = pureGiLum(rawMergeFlux);
        float3 mMerge = (yMergeFlux > 1e-18f && all(isfinite(asfloat(dirRaw.xyz))))
            ? (((asfloat(dirRaw.xyz) * 2.f - yMergeFlux) / effArea) * mergeScale)
            : 0.f;

        // Add complementary cross-dielectric D-S+-D tangent-sheet GI on behind-glass / underwater facets
        // BEFORE A-Trous manifold filtering and temporal stabilization (zero double-counting with eConn).
        float3 eSheetDsd = 0.f;
        if ((packedFacet & kPureGiGlassBit) != 0u)
        {
            uint instPlus1 = packedFacet & kPureGiInstMask;
            if (instPlus1 > 0u)
                pureGiSampleSheet(pa.xyz, normR, instPlus1 - 1u, eSheetDsd);
        }

        float3 eTot = max(0.f, eMerge + eConn + eSheetDsd);
        float yTot = pureGiLum(eTot);
        float3 barWi = (yTot > 1e-18f) ? clamp((mMerge + mConn) / yTot, -1.f, 1.f) : 0.f;
        float meanSqrtT = (hitWSum > 1e-12f) ? (hitSqrtSum / hitWSum) : 2.0f;
        float cellHitT = clamp(meanSqrtT * meanSqrtT, 0.04f, 6.0f);

        if (facet == 0u)
        {
            gScreenGiIrradOut[id.xy]    = float4(eTot, effArea);
            gScreenGiDirIrradOut[id.xy] = float4(barWi, cellHitT);
        }
        else
        {
            gScreenGiSecIrradOut[id.xy]    = float4(eTot, effArea);
            gScreenGiSecDirIrradOut[id.xy] = float4(barWi, cellHitT);
        }
    }
}
#endif // HRENDER_GI_ENABLE_RAYQUERY

// ============================================================================
// Pass 4: Occlusion Hit-Distance (hitT) Guided Coplanar Screen Manifold Filter
//         (Steps = 1, 2, 4, 8, 16, 1)
// ============================================================================

struct SurfaceLookup
{
    float4 light;
    float3 direction;
    float  invHitSum;
};

void giAccumulateTap(float w, float4 ir, float4 field, inout SurfaceLookup sum)
{
    float a = w * ir.w;
    float3 flux = a * ir.rgb;
    sum.light += float4(flux, a);
    sum.direction += field.rgb * pureGiLum(flux);
    sum.invHitSum += a / clamp(field.w, 0.015f, 8.0f);
}

float pureGiPairWeight(
    float3 posP, float3 nP, uint instFlagP, float giPitchP, float3 viewDirP, float cosViewP,
    uint stepScale, float centerHitT, float3 posQ, float3 nQ, uint instFlagQ, float tapHitT)
{
    if (((instFlagP ^ instFlagQ) & kPureGiGlassBit) != 0u)
        return 0.f;
    bool folP = (instFlagP & kPureGiFolBit) != 0u;
    bool folQ = (instFlagQ & kPureGiFolBit) != 0u;
    uint idP = instFlagP & kPureGiInstMask;
    uint idQ = instFlagQ & kPureGiInstMask;

    if (folP && folQ && idP != 0u)
    {
        float nd = dot(nP, nQ);
        bool sameInst = (idP == idQ);
        if (!sameInst && nd < 0.80f) return 0.f;
        if (nd <= -0.35f) return 0.f;
        float3 dF = posQ - posP;
        float d2F = dot(dF, dF);
        if (!sameInst && abs(dot(dF, nP)) > max(1.5f * giPitchP, 0.05f)) return 0.f;
        float dViewF = dot(dF, viewDirP);
        float dEff2F = max(0.f, d2F - 0.85f * dViewF * dViewF);
        float maxSigF = max(0.16f, 14.0f * giPitchP);
        float sigmaF = clamp(2.4f * giPitchP * float(max(1u, stepScale)), 0.025f, maxSigF);
        float wDist = exp(-dEff2F / (2.f * sigmaF * sigmaF));
        return wDist * (0.35f + 0.65f * saturate(0.5f + 0.5f * nd)) * (sameInst ? 1.f : 0.45f);
    }
    if (folP != folQ)
        return 0.f;

    bool curvedTransFabric = (idP == idQ) && (idP != 0u) && (stepScale <= 2u) && (pureGiUnpackTransRatio(instFlagP) > 1e-4f);
    float ndMin = curvedTransFabric ? 0.55f : 0.86f;
    float ndot = dot(nP, nQ);
    if (ndot <= ndMin)
        return 0.f;
    float uN = saturate((ndot - ndMin) / (1.f - ndMin));
    float wNorm = (stepScale <= 2u) ? (uN * uN) : (uN * uN * uN * uN);

    float3 d = posQ - posP;
    float d2 = dot(d, d);
    float dLen = sqrt(d2);

    // Projective foreshortening-compensated tangent distance metric on grazing reveals/bevels,
    // paired with symmetric hitT guidance at wide steps to prevent negative-correlation dark blotches.
    float symHitT = 0.5f * (centerHitT + clamp(tapHitT, 0.04f, 6.0f));
    float hitScale = (stepScale >= 8u) ? clamp(symHitT / 0.32f, 0.50f, 1.0f) : 1.0f;
    float sigmaW = max(2.6f * giPitchP * float(max(1u, stepScale)) * hitScale, 0.014f);
    float dView = dot(d, viewDirP);
    float dEff = sqrt(max(0.f, d2 - (1.f - cosViewP * cosViewP) * dView * dView));
    if (dEff > 3.2f * sigmaW || dLen > max(5.5f * sigmaW / max(cosViewP, 0.18f), 0.55f))
        return 0.f;
    float wWorldDist = exp(-(dEff * dEff) / (2.f * sigmaW * sigmaW));

    float sinHalf = sqrt(max(0.f, 0.5f * (1.f - min(1.f, ndot))));
    float planeErr = max(0.f, max(abs(dot(d, nP)), abs(dot(d, nQ))) - 1.05f * dLen * sinHalf);
    float sigmaP = curvedTransFabric
        ? clamp(2.4f * giPitchP * sqrt(float(max(1u, stepScale))), 0.008f, 0.045f)
        : clamp(1.15f * giPitchP * sqrt(float(max(1u, stepScale))), 0.0035f, 0.017f);
    float wPlane = exp(-(planeErr * planeErr) / (2.f * sigmaP * sigmaP));
    float wInst = (idP == idQ || stepScale <= 2u) ? 1.f : 0.25f;
    return wNorm * wPlane * wWorldDist * wInst;
}

void evalManifoldNeighborTap(
    int2 q, float wSpatial, float3 posP, float3 nP, uint instP, float giPitchP, float3 viewDirP, float cosViewP,
    uint stepScale, float centerHitT, inout SurfaceLookup neighAcc, inout float neighMatchSum)
{
    if (any(q < 0) || any(q >= int2(gGiDim)))
        return;

    float4 qaPri = gScreenGiPosArea[q];
    float4 irPri = 0.f;
    float4 dirPri = 0.f;
    float wPri = 0.f;
    if (qaPri.w > 1e-16f)
    {
        irPri = gScreenGiIrradIn[q];
        if (irPri.w > 1e-16f)
        {
            float4 niPri = gScreenGiNormInst[q];
            dirPri = gScreenGiDirIrradIn[q];
            wPri = pureGiPairWeight(posP, nP, instP, giPitchP, viewDirP, cosViewP, stepScale, centerHitT, qaPri.xyz, niPri.xyz, asuint(niPri.w), dirPri.w);
        }
    }

    if (wPri > 0.75f)
    {
        giAccumulateTap(wSpatial * wPri, irPri, dirPri, neighAcc);
        neighMatchSum += wSpatial * wPri;
        return;
    }

    float4 qaSec = gScreenGiSecPosArea[q];
    float4 irSec = 0.f;
    float4 dirSec = 0.f;
    float wSec = 0.f;
    if (qaSec.w > 1e-16f)
    {
        irSec = gScreenGiSecIrradIn[q];
        if (irSec.w > 1e-16f)
        {
            float4 niSec = gScreenGiSecNormInst[q];
            dirSec = gScreenGiSecDirIrradIn[q];
            wSec = pureGiPairWeight(posP, nP, instP, giPitchP, viewDirP, cosViewP, stepScale, centerHitT, qaSec.xyz, niSec.xyz, asuint(niSec.w), dirSec.w);
        }
    }

    if (wPri >= wSec && wPri > 1e-4f)
    {
        giAccumulateTap(wSpatial * wPri, irPri, dirPri, neighAcc);
        neighMatchSum += wSpatial * wPri;
    }
    else if (wSec > 1e-4f)
    {
        giAccumulateTap(wSpatial * wSec, irSec, dirSec, neighAcc);
        neighMatchSum += wSpatial * wSec;
    }
}

void filterFacetManifold(
    uint2 coord, float4 pa, float4 ni, bool centerIsSec,
    out float4 irradOut, out float4 dirOut)
{
    if (!(pa.w > 1e-16f))
    {
        irradOut = 0.f;
        dirOut   = 0.f;
        return;
    }

    float3 posP = pa.xyz;
    float3 nP = ni.xyz;
    uint instP = asuint(ni.w);
    float camDistP = max(0.12f, length(posP - gCameraPos));
    float giCellScale = float(gScreenDim.x) / float(max(1u, gGiDim.x));
    float giPitchP = max(camDistP * gPixelWorldScale * giCellScale, 0.004f);
    float3 viewDirP = (gCameraPos - posP) / camDistP;
    float cosViewP = max(0.06f, abs(dot(nP, viewDirP)));

    float4 centerIr  = centerIsSec ? gScreenGiSecIrradIn[coord]    : gScreenGiIrradIn[coord];
    float4 centerDir = centerIsSec ? gScreenGiSecDirIrradIn[coord] : gScreenGiDirIrradIn[coord];
    float centerHitT = clamp(centerDir.w, 0.04f, 6.0f);

    static const float kw[3] = { 0.25f, 0.5f, 0.25f };
    SurfaceLookup neighAcc = {};
    float neighMatchSum = 0.f;

    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            if (dx == 0 && dy == 0)
                continue;
            int2 q = int2(coord) + int2(dx, dy) * int(gAtrousStep);
            float wSpatial = kw[dx + 1] * kw[dy + 1];
            evalManifoldNeighborTap(
                q, wSpatial, posP, nP, instP, giPitchP, viewDirP, cosViewP,
                gAtrousStep, centerHitT, neighAcc, neighMatchSum);
        }
    }

    // Narrow bevels, reveals, sills, and diagonal (~25-30 deg) moldings miss most 3x3 axis/45-deg taps:
    // probe 1D axial reveal offsets + intermediate knight's-move angles at fine steps (gAtrousStep <= 2) whenever under-supported.
    if (gAtrousStep <= 3u && neighMatchSum < 0.50f)
    {
        int hs = max(1, int(gAtrousStep) / 2);
        static const int2 kExtraOffsets[12] = {
            int2( 0,  2), int2( 0, -2), int2( 2,  0), int2(-2,  0),
            int2( 2,  1), int2(-2, -1), int2( 2, -1), int2(-2,  1),
            int2( 1,  2), int2(-1, -2), int2( 1, -2), int2(-1,  2)
        };
        [unroll] for (uint e = 0u; e < 12u; ++e)
        {
            int2 off = (gAtrousStep == 1u) ? kExtraOffsets[e] : (kExtraOffsets[e] * hs);
            int2 q = int2(coord) + off;
            evalManifoldNeighborTap(
                q, 0.14f, posP, nP, instP, giPitchP, viewDirP, cosViewP,
                max(gAtrousStep, 2u), centerHitT, neighAcc, neighMatchSum);
        }
    }

    SurfaceLookup acc = neighAcc;
    if (centerIr.w > 1e-16f)
    {
        float4 cIr = centerIr;
        if (gAtrousStep == 1u && neighAcc.light.w > 1e-16f && neighMatchSum >= 0.10f)
        {
            float3 neighMean = neighAcc.light.rgb / neighAcc.light.w;
            float neighPeak = max(neighMean.r, max(neighMean.g, neighMean.b));
            float cPeak = max(cIr.r, max(cIr.g, cIr.b));
            float maxPeak = neighPeak * 5.5f + 2.5f;
            if (cPeak > maxPeak && cPeak > 1e-6f)
                cIr.rgb *= (maxPeak / cPeak);
        }
        giAccumulateTap(0.25f, cIr, centerDir, acc);
    }

    if (!(acc.light.w > 1e-16f))
    {
        irradOut = 0.f;
        dirOut   = 0.f;
        return;
    }

    float3 eMean = max(0.f, acc.light.rgb / acc.light.w);
    float denom = max(pureGiLum(acc.light.rgb), 1e-25f);
    float avgHitT = clamp(acc.light.w / max(acc.invHitSum, 1e-20f), 0.04f, 6.0f);
    irradOut = float4(eMean, pa.w);
    dirOut   = float4(clamp(acc.direction / denom, -1.f, 1.f), avgHitT);
}

[numthreads(8, 8, 1)]
void csAtrousScreenGi(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gGiDim))
        return;

    float4 priPa = gScreenGiPosArea[id.xy];
    float4 priIr = 0.f, priDir = 0.f;
    if (priPa.w > 1e-16f)
        filterFacetManifold(id.xy, priPa, gScreenGiNormInst[id.xy], false, priIr, priDir);
    gScreenGiIrradOut[id.xy]    = priIr;
    gScreenGiDirIrradOut[id.xy] = priDir;

    float4 secPa = gScreenGiSecPosArea[id.xy];
    float4 secIr = 0.f, secDir = 0.f;
    if (secPa.w > 1e-16f)
        filterFacetManifold(id.xy, secPa, gScreenGiSecNormInst[id.xy], true, secIr, secDir);
    gScreenGiSecIrradOut[id.xy]    = secIr;
    gScreenGiSecDirIrradOut[id.xy] = secDir;
}

// ============================================================================
// Pass 4b: 1/4-Res 3D Geometry-Validated Short-Window (M <= 7) Dual-Facet GI
//          Temporal Stabilizer (eliminates post-Atrous panel/soffit/glass waves
//          with zero 3x3 color-clamp rejection and zero texture blur)
// ============================================================================

static const float kGiTemporalMaxM = 7.0f;

float evalPrevGiFacetMatch(
    float3 currPos, float3 currN, uint currPack, bool isFol, bool curvedTrans,
    float planeTol, float worldTol,
    float4 pPa, float4 pNi, float4 pHistIr,
    out float matchErr2Out)
{
    matchErr2Out = 1e30f;
    if (pPa.w <= 1e-16f || pHistIr.a < 0.5f || !all(isfinite(pHistIr)))
        return 0.f;
    uint pPack = asuint(pNi.w);
    if ((pPack & kPureGiDynBit) != 0u)
        return 0.f;
    if (((pPack ^ currPack) & (kPureGiFolBit | kPureGiGlassBit)) != 0u)
        return 0.f;
    if ((pPack & kPureGiInstMask) != (currPack & kPureGiInstMask))
        return 0.f;

    float3 diff = currPos - pPa.xyz;
    float d2 = dot(diff, diff);
    if (d2 > worldTol * worldTol)
        return 0.f;

    float nd = dot(pNi.xyz, currN);
    if (isFol)
    {
        if (nd < -0.20f)
            return 0.f;
        matchErr2Out = d2;
        return exp(-1.5f * d2 / max(worldTol * worldTol, 1e-5f));
    }

    float minNd = curvedTrans ? 0.72f : 0.89f;
    if (nd < minNd)
        return 0.f;

    float dLen = sqrt(d2);
    float sinHalf = sqrt(max(0.f, 0.5f * (1.f - min(1.f, nd))));
    float planeErr = max(0.f, max(abs(dot(diff, currN)), abs(dot(diff, pNi.xyz))) - 1.05f * dLen * sinHalf);
    float effPlaneTol = curvedTrans ? (planeTol * 2.2f) : planeTol;
    if (planeErr > effPlaneTol)
        return 0.f;

    matchErr2Out = d2 + 4.f * planeErr * planeErr;
    float uN = saturate((nd - minNd) / max(1.f - minNd, 1e-3f));
    return (0.25f + 0.75f * uN * uN) * exp(-1.8f * d2 / max(worldTol * worldTol, 1e-5f));
}

void accumulatePrevGiCell(
    int2 q, float wSpatial,
    float3 currPos, float3 currN, uint currPack, bool isFol, bool curvedTrans,
    float planeTol, float worldTol,
    inout float3 sumE, inout float4 sumD, inout float sumM, inout float wSum)
{
    if (any(q < 0) || any(q >= int2(gGiDim)))
        return;

    float errPri = 1e30f, errSec = 1e30f;
    float wPri = 0.f, wSec = 0.f;
    float4 pHistPri = 0.f, pHistSec = 0.f;
    float4 pPriPa = gPrevGiPosArea[q];
    if (pPriPa.w > 1e-16f)
    {
        pHistPri = gGiHistIrradIn[q];
        wPri = evalPrevGiFacetMatch(
            currPos, currN, currPack, isFol, curvedTrans, planeTol, worldTol,
            pPriPa, gPrevGiNormInst[q], pHistPri, errPri);
    }

    float4 pSecPa = gPrevGiSecPosArea[q];
    if (pSecPa.w > 1e-16f)
    {
        pHistSec = gGiHistSecIrradIn[q];
        wSec = evalPrevGiFacetMatch(
            currPos, currN, currPack, isFol, curvedTrans, planeTol, worldTol,
            pSecPa, gPrevGiSecNormInst[q], pHistSec, errSec);
    }

    if (wPri <= 1e-5f && wSec <= 1e-5f)
        return;

    bool pickSec = (wSec > wPri) || (wSec > 1e-5f && errSec < errPri * 0.85f);
    float wGeom = pickSec ? wSec : wPri;
    float4 hIr  = pickSec ? pHistSec : pHistPri;
    float4 hDir = pickSec ? gGiHistSecDirIn[q] : gGiHistDirIn[q];
    if (!all(isfinite(hDir))) hDir = float4(0.f, 0.f, 0.f, 1.f);

    float w = max(wSpatial, 1e-3f) * wGeom;
    sumE += w * max(0.f, hIr.rgb);
    sumD += w * hDir;
    sumM += w * clamp(hIr.a, 1.f, kGiTemporalMaxM);
    wSum += w;
}

void stabilizeGiFacetTemporal(
    uint2 coord, float4 pa, float4 ni, float4 currIr, float4 currDir,
    out float4 irradOut, out float4 dirOut, out float4 histIrOut, out float4 histDirOut)
{
    if (!(pa.w > 1e-16f))
    {
        irradOut   = 0.f;
        dirOut     = 0.f;
        histIrOut  = 0.f;
        histDirOut = 0.f;
        return;
    }

    float3 currE = all(isfinite(currIr.rgb)) ? max(0.f, currIr.rgb) : 0.f;
    float4 safeDir = all(isfinite(currDir)) ? currDir : float4(0.f, 0.f, 0.f, 1.f);
    uint currPack = asuint(ni.w);
    bool isFol = (currPack & kPureGiFolBit) != 0u;
    bool isBehindGlass = (currPack & kPureGiGlassBit) != 0u;
    bool isDyn = (gGiSceneDynamic != 0u) || ((currPack & kPureGiDynBit) != 0u);
    float effMaxM = (gGiHasMeshDeform != 0u) ? (isBehindGlass ? 3.5f : 4.5f) : kGiTemporalMaxM;

    if (gGiTemporalEnable == 0u || gGiHistoryValid == 0u || isDyn)
    {
        histIrOut  = float4(currE, 1.f);
        histDirOut = safeDir;
        irradOut   = float4(currE, pa.w);
        dirOut     = safeDir;
        return;
    }

    float dist = max(0.12f, length(pa.xyz - gCameraPos));
    float3 viewDir = (gCameraPos - pa.xyz) / dist;
    float cosView = max(0.08f, abs(dot(ni.xyz, viewDir)));
    float giCellScale = float(gScreenDim.x) / float(max(1u, gGiDim.x));
    float giPitch = max(dist * gPixelWorldScale * giCellScale, 0.004f);
    float cellR = max(sqrt(max(pa.w, 1e-10f)), giPitch);
    float planeTol = max(1.65f * giPitch, 0.026f);
    float worldTol = isFol ? max(8.5f * cellR, 0.45f) : max(3.6f * giPitch / cosView, 0.085f);
    bool curvedTrans = (pureGiUnpackTransRatio(currPack) > 1e-4f);

    if (gGiStaticLock != 0u)
    {
        float3 lockE = 0.f; float4 lockD = 0.f; float lockM = 0.f, lockW = 0.f;
        accumulatePrevGiCell(int2(coord), 1.f, pa.xyz, ni.xyz, currPack, isFol, curvedTrans, planeTol, worldTol, lockE, lockD, lockM, lockW);
        if (lockW > 1e-5f)
        {
            float3 hE = lockE / lockW;
            float4 hD = lockD / lockW;
            float  hM = clamp(lockM / lockW, 1.f, effMaxM);
            histIrOut  = float4(hE, hM);
            histDirOut = hD;
            irradOut   = float4(hE, pa.w);
            dirOut     = hD;
            return;
        }
    }

    float2 currCellUv = (float2(coord) + 0.5f) / float2(gGiDim);
    float2 prevUv = float2(-1.f, -1.f);
    bool hasPrevPin = false;
    float2 prevPinUv = 0.f;
    float refrShiftPx = 0.f;
    float4 prevH = mul(gPrevViewProj, float4(pa.xyz, 1.f));
    if (all(isfinite(prevH)) && prevH.w > 1e-5f)
    {
        float3 prevNdc = prevH.xyz / prevH.w;
        if (prevNdc.z >= 0.f && prevNdc.z <= 1.f)
        {
            prevPinUv = prevNdc.xy * float2(0.5f, -0.5f) + 0.5f;
            hasPrevPin = true;
        }
    }

    if (!isBehindGlass)
    {
        prevUv = hasPrevPin ? prevPinUv : float2(-1.f, -1.f);
    }
    else if (hasPrevPin)
    {
        // Distinguish thin planar glass (refrShiftPx <= 3.5 px: exact 3D parallax prevPinUv)
        // from curved lenses / refractive water waves (refrShiftPx > 3.5 px: optical lens-offset-compensated reprojection).
        float4 currH = mul(gViewProj, float4(pa.xyz, 1.f));
        if (all(isfinite(currH)) && currH.w > 1e-5f)
        {
            float3 currNdc = currH.xyz / currH.w;
            float2 currPinUv = currNdc.xy * float2(0.5f, -0.5f) + 0.5f;
            refrShiftPx = length((currPinUv - currCellUv) * float2(gScreenDim));
            prevUv = (refrShiftPx <= 3.5f) ? prevPinUv : (prevPinUv + (currCellUv - currPinUv));
        }
        else
        {
            prevUv = prevPinUv;
        }
    }

    float3 sumE = 0.f;
    float4 sumD = 0.f;
    float  sumM = 0.f;
    float  wSum = 0.f;

    if (all(prevUv >= 0.f) && all(prevUv < 1.f))
    {
        float2 g = prevUv * float2(gGiDim) - 0.5f;
        int2 b = int2(floor(g));
        float2 f = clamp(g - float2(b), 0.f, 1.f);
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            int2 q = b + int2(int(k & 1u), int(k >> 1u));
            float wBilin = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
            accumulatePrevGiCell(q, wBilin, pa.xyz, ni.xyz, currPack, isFol, curvedTrans, planeTol, worldTol, sumE, sumD, sumM, wSum);
        }
        if (wSum <= 1e-5f)
        {
            int2 c = int2(round(g));
            [unroll] for (int dy = -1; dy <= 1; ++dy)
            {
                [unroll] for (int dx = -1; dx <= 1; ++dx)
                {
                    accumulatePrevGiCell(c + int2(dx, dy), 0.5f, pa.xyz, ni.xyz, currPack, isFol, curvedTrans, planeTol * 1.2f, worldTol * 1.25f, sumE, sumD, sumM, wSum);
                }
            }
        }
    }

    // Fallback for curved dielectric lensing & deforming water waves: 3D-validated 5x5 search around outer-surface mvec
    if (isBehindGlass && wSum <= 1e-5f)
    {
        uint2 mPx = min(coord * 4u + 2u, gScreenDim - 1u);
        float2 mv = gMVec[mPx];
        if (!all(isfinite(mv))) mv = 0.f;
        float2 prevUvMv = currCellUv + mv;
        if (all(prevUvMv >= 0.f) && all(prevUvMv < 1.f))
        {
            int2 cMv = int2(round(prevUvMv * float2(gGiDim) - 0.5f));
            [loop] for (int dy = -2; dy <= 2; ++dy)
            {
                [loop] for (int dx = -2; dx <= 2; ++dx)
                {
                    float wSp = 1.f / (1.f + float(dx * dx + dy * dy));
                    accumulatePrevGiCell(cMv + int2(dx, dy), wSp, pa.xyz, ni.xyz, currPack, isFol, curvedTrans, planeTol * 1.35f, worldTol * 1.6f, sumE, sumD, sumM, wSum);
                }
            }

            // Strongly curved minifying glass shoulder (refrShiftPx > 6 px, static dielectric): when a 4x4 cell jumps across
            // distinct background shelves/bottles, stabilize glass-pinned behind-glass GI history within local 3x3 variance bounds.
            // On low-divergence planar refractions (e.g. WaterBox), require normal/plane consistency so TallBox edges never bleed onto BackWall.
            if (wSum <= 1e-5f && refrShiftPx > 6.0f && gGiHasMeshDeform == 0u)
            {
                bool highDivLensCell = (pa.w > 9.0f * giPitch * giPitch);
                float2 gL = prevUvMv * float2(gGiDim) - 0.5f;
                int2 bL = int2(floor(gL));
                float2 fL = clamp(gL - float2(bL), 0.f, 1.f);
                float3 hLensE = 0.f; float4 hLensD = 0.f; float hLensM = 0.f, hLensW = 0.f;
                [unroll] for (uint kL = 0u; kL < 4u; ++kL)
                {
                    int2 qL = clamp(bL + int2(int(kL & 1u), int(kL >> 1u)), int2(0), int2(gGiDim) - 1);
                    float4 pNiL = gPrevGiNormInst[qL];
                    float4 pPaL = gPrevGiPosArea[qL];
                    uint pPackL = asuint(pNiL.w);
                    float4 pHistL = gGiHistIrradIn[qL];
                    bool geomOkL = highDivLensCell || (dot(pNiL.xyz, ni.xyz) >= 0.65f && abs(dot(pPaL.xyz - pa.xyz, ni.xyz)) <= 0.14f);
                    if (pPaL.w > 1e-16f && (pPackL & kPureGiGlassBit) != 0u && geomOkL && pHistL.a >= 0.5f && all(isfinite(pHistL)))
                    {
                        float wbL = max(((kL & 1u) ? fL.x : (1.f - fL.x)) * ((kL & 2u) ? fL.y : (1.f - fL.y)), 0.02f);
                        hLensE += wbL * max(0.f, pHistL.rgb);
                        hLensD += wbL * gGiHistDirIn[qL];
                        hLensM += wbL * min(pHistL.a, 6.0f);
                        hLensW += wbL;
                    }
                }
                if (hLensW > 1e-4f)
                {
                    float3 m1G = 0.f, m2G = 0.f; float nG = 0.f;
                    [unroll] for (int dyC = -1; dyC <= 1; ++dyC)
                    {
                        [unroll] for (int dxC = -1; dxC <= 1; ++dxC)
                        {
                            int2 qC = clamp(int2(coord) + int2(dxC, dyC), int2(0), int2(gGiDim) - 1);
                            float4 irC = gScreenGiIrradIn[qC];
                            if (irC.w > 1e-16f && (asuint(gScreenGiNormInst[qC].w) & kPureGiGlassBit) != 0u && all(isfinite(irC.rgb)))
                            {
                                float3 cVal = max(0.f, irC.rgb);
                                m1G += cVal;
                                m2G += cVal * cVal;
                                nG  += 1.f;
                            }
                        }
                    }
                    float3 clampedLensE = hLensE / hLensW;
                    if (nG >= 2.f)
                    {
                        float3 muG = m1G / nG;
                        float3 sigG = sqrt(max(0.f, m2G / nG - muG * muG));
                        float3 padG = sigG * 1.45f + muG * 0.25f + 0.04f;
                        clampedLensE = clamp(clampedLensE, max(0.f, muG - padG), muG + padG);
                    }
                    sumE = clampedLensE;
                    sumD = all(isfinite(hLensD)) ? (hLensD / hLensW) : safeDir;
                    sumM = min(hLensM / hLensW, 5.5f);
                    wSum = 1.f;
                    effMaxM = min(effMaxM, 6.0f);
                }
            }
        }
    }

    if (wSum <= 1e-5f)
    {
        histIrOut  = float4(currE, 1.f);
        histDirOut = safeDir;
        irradOut   = float4(currE, pa.w);
        dirOut     = safeDir;
        return;
    }

    float3 histE = max(0.f, sumE / wSum);
    float4 histD = sumD / wSum;
    float prevM  = clamp(sumM / wSum, 1.f, effMaxM);
    float nextM  = min(prevM + 1.f, effMaxM);
    float alpha  = 1.f / nextM;

    float3 outE = lerp(histE, currE, alpha);
    float3 outWi = lerp(histD.xyz, safeDir.xyz, alpha);
    float  outHitT = clamp(lerp(histD.w, safeDir.w, alpha), 0.04f, 6.0f);
    float4 outDir = float4(clamp(outWi, -1.f, 1.f), outHitT);

    histIrOut  = float4(outE, nextM);
    histDirOut = outDir;
    irradOut   = float4(outE, pa.w);
    dirOut     = outDir;
}

[numthreads(8, 8, 1)]
void csTemporalStabilizeGi(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gGiDim))
        return;

    float4 priPa = gScreenGiPosArea[id.xy];
    float4 priNi = gScreenGiNormInst[id.xy];
    gCurrGiPosAreaOut[id.xy]  = priPa;
    gCurrGiNormInstOut[id.xy] = priNi;

    float4 priIrOut, priDirOut, priHistIr, priHistDir;
    stabilizeGiFacetTemporal(
        id.xy, priPa, priNi, gScreenGiIrradIn[id.xy], gScreenGiDirIrradIn[id.xy],
        priIrOut, priDirOut, priHistIr, priHistDir);
    gScreenGiIrradOut[id.xy]    = priIrOut;
    gScreenGiDirIrradOut[id.xy] = priDirOut;
    gGiHistIrradOut[id.xy]      = priHistIr;
    gGiHistDirOut[id.xy]        = priHistDir;

    float4 secPa = gScreenGiSecPosArea[id.xy];
    float4 secNi = gScreenGiSecNormInst[id.xy];
    gCurrGiSecPosAreaOut[id.xy]  = secPa;
    gCurrGiSecNormInstOut[id.xy] = secNi;

    float4 secIrOut, secDirOut, secHistIr, secHistDir;
    stabilizeGiFacetTemporal(
        id.xy, secPa, secNi, gScreenGiSecIrradIn[id.xy], gScreenGiSecDirIrradIn[id.xy],
        secIrOut, secDirOut, secHistIr, secHistDir);
    gScreenGiSecIrradOut[id.xy]    = secIrOut;
    gScreenGiSecDirIrradOut[id.xy] = secDirOut;
    gGiHistSecIrradOut[id.xy]      = secHistIr;
    gGiHistSecDirOut[id.xy]        = secHistDir;
}

// ============================================================================
// Pass 5: 64x64 Disoccluded Sheet GI Smoothing (Retained for Planar Glass Rooms)
// ============================================================================

[numthreads(8, 8, 1)]
void csResolveSheetGi(uint3 id : SV_DispatchThreadID)
{
    uint s = id.z;
    if (s >= gSheetControl[0] || any(id.xy >= kGiSheetDim)) return;

    PureGiSheetInfo sh = gSheets[s];
    uint b = kSslpmSheetBoundsBase + s * 4u;
    float uMinRaw = pureGiUnorderedFloat(gSheetControl[b + 0u]);
    float uMaxRaw = pureGiUnorderedFloat(gSheetControl[b + 1u]);
    float vMinRaw = pureGiUnorderedFloat(gSheetControl[b + 2u]);
    float vMaxRaw = pureGiUnorderedFloat(gSheetControl[b + 3u]);
    float cellWorld64 = 8.f / max(sh.invCellSize, 1e-6f);
    // Cover sslpmIsPlanarPatch's 3.2 cm outer stencil inset so photons near box/wall edges are never clipped
    float margin = max(0.75f * cellWorld64, 0.045f);

    uint sheetBase = s * kGiSheetCells;
    float3 sumFlux = 0.f;
    float wSum = 0.f;

    [loop] for (int dy = -6; dy <= 6; ++dy)
    {
        [loop] for (int dx = -6; dx <= 6; ++dx)
        {
            int2 q = int2(id.xy) + int2(dx, dy);
            if (any(q < 0) || any(q >= int(kGiSheetDim))) continue;
            float2 uvWorld = float2(sh.originU, sh.originV) + (float2(q) + 0.5f) * cellWorld64;
            bool insideBounds = uvWorld.x >= (uMinRaw - margin) && uvWorld.x <= (uMaxRaw + margin) &&
                                uvWorld.y >= (vMinRaw - margin) && uvWorld.y <= (vMaxRaw + margin);
            if (!insideBounds && (dx != 0 || dy != 0)) continue;

            float r2 = float(dx * dx + dy * dy);
            float w = exp(-r2 / (2.f * 2.8f * 2.8f));
            sumFlux += w * pureGiReadFlux3(gSheetGiFluxIn, sheetBase + uint(q.y) * kGiSheetDim + uint(q.x));
            wSum += w;
        }
    }

    float cellArea64 = max(sh.cellArea * 64.f, 1e-12f);
    float denom = wSum * cellArea64;
    gSheetGiIrradOut[sheetBase + id.y * kGiSheetDim + id.x] = float4(denom > 1e-12f ? (sumFlux / denom) : 0.f, denom > 1e-12f ? 1.f : 0.f);
}

// ============================================================================
// Pass 6: Full-Res Dual-Facet Upsample + Directional Diffuse & Metallic Response
// ============================================================================

void sampleBestCellFacet(
    int2 q, float wSpatial, float3 posW, float3 normT, uint instFlagT, float giPitch, float3 viewDir, float cosPin, uint stepScale,
    inout SurfaceLookup sum, inout float matchWeight, float matchScale)
{
    if (wSpatial <= 1e-4f)
        return;

    float4 qaPri = gScreenGiPosArea[q];
    float4 irPri = 0.f;
    float wPri = 0.f;
    if (qaPri.w > 1e-16f)
    {
        float4 niPri = gScreenGiNormInst[q];
        wPri = pureGiPairWeight(posW, normT, instFlagT, giPitch, viewDir, cosPin, stepScale, 4.0f, qaPri.xyz, niPri.xyz, asuint(niPri.w), 4.0f);
        if (wPri > 0.04f)
        {
            irPri = gScreenGiIrradIn[q];
            if (irPri.w <= 0.f) wPri = 0.f;
        }
    }

    if (wPri > 0.75f)
    {
        giAccumulateTap(wSpatial * wPri, irPri, gScreenGiDirIrradIn[q], sum);
        matchWeight += wSpatial * saturate(wPri * matchScale);
        return;
    }

    float4 qaSec = gScreenGiSecPosArea[q];
    float4 irSec = 0.f;
    float wSec = 0.f;
    if (qaSec.w > 1e-16f)
    {
        float4 niSec = gScreenGiSecNormInst[q];
        wSec = pureGiPairWeight(posW, normT, instFlagT, giPitch, viewDir, cosPin, stepScale, 4.0f, qaSec.xyz, niSec.xyz, asuint(niSec.w), 4.0f);
        if (wSec > 0.04f)
        {
            irSec = gScreenGiSecIrradIn[q];
            if (irSec.w <= 0.f) wSec = 0.f;
        }
    }

    if (wPri >= wSec && wPri > 0.04f)
    {
        giAccumulateTap(wSpatial * wPri, irPri, gScreenGiDirIrradIn[q], sum);
        matchWeight += wSpatial * saturate(wPri * matchScale);
    }
    else if (wSec > 0.04f)
    {
        giAccumulateTap(wSpatial * wSec, irSec, gScreenGiSecDirIrradIn[q], sum);
        matchWeight += wSpatial * saturate(wSec * matchScale);
    }
}

float3 pureGiSampleScreen(float3 posW, float3 normT, uint instFlagT, float2 uvHint, out float4 avgWiOut, out float trustOut)
{
    avgWiOut = 0.f;
    trustOut = 0.f;
    float2 uv = uvHint;
    if (uv.x < 0.f)
    {
        float4 proj = mul(gViewProj, float4(posW, 1.f));
        if (!all(isfinite(proj)) || proj.w <= 1e-5f) return 0.f;
        float3 ndc = proj.xyz / proj.w;
        if (ndc.z < 0.f || ndc.z > 1.f) return 0.f;
        uv = ndc.xy * float2(0.5f, -0.5f) + 0.5f;
        if (any(uv < 0.f) || any(uv >= 1.f)) return 0.f;
    }

    float dist = max(0.12f, length(posW - gCameraPos));
    float3 viewDir = (gCameraPos - posW) / dist;
    float cosPin = max(0.06f, abs(dot(viewDir, normT)));
    float giCellScale = float(gScreenDim.x) / float(max(1u, gGiDim.x));
    float giPitch = max(1.45f * dist * gPixelWorldScale * giCellScale, 0.005f);

    float2 g = uv * float2(gGiDim) - 0.5f;
    int2 b = int2(floor(g));
    float2 f = clamp(g - float2(b), 0.f, 1.f);

    SurfaceLookup sum = {};
    float matchWeight = 0.f;
    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        int2 q = clamp(b + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gGiDim) - 1);
        float wBilin = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
        sampleBestCellFacet(q, wBilin, posW, normT, instFlagT, giPitch, viewDir, cosPin, 1u, sum, matchWeight, 1.5f);
    }

    if (sum.light.w <= 1e-16f)
    {
        int2 c = clamp(int2(uv * float2(gGiDim)), int2(0), int2(gGiDim) - 1);
        [unroll] for (int dy = -1; dy <= 1; ++dy)
        {
            [unroll] for (int dx = -1; dx <= 1; ++dx)
            {
                int2 q = clamp(c + int2(dx, dy), int2(0), int2(gGiDim) - 1);
                float prevMatch = 0.f;
                sampleBestCellFacet(q, 1.f, posW, normT, instFlagT, giPitch * 1.35f, viewDir, cosPin, 2u, sum, prevMatch, 0.5f);
                matchWeight = max(matchWeight, prevMatch);
            }
        }
    }

    if (sum.light.w <= 1e-16f)
        return 0.f;
    trustOut = saturate(matchWeight);
    avgWiOut = float4(clamp(sum.direction / max(pureGiLum(sum.light.rgb), 1e-25f), -1.f, 1.f), 1.f);
    return max(0.f, sum.light.rgb / sum.light.w);
}

// Distance-scaled normal- and surface-class-consistent Dual-Facet (Pri + Sec) fallback for subcell bevel/molding/foliage/behind-gate slivers.
float3 pureGiSamplePrimarySliverFallback(float3 posW, float3 normT, bool isFol, uint instFlagT, float2 uvHint, out float sliverTrustOut)
{
    sliverTrustOut = 0.f;
    float2 uv;
    if (uvHint.x >= 0.f)
    {
        uv = clamp(uvHint, 0.01f, 0.99f);
    }
    else
    {
        float4 proj = mul(gViewProj, float4(posW, 1.f));
        uv = (all(isfinite(proj)) && proj.w > 1e-5f)
            ? clamp((proj.xy / proj.w) * float2(0.5f, -0.5f) + 0.5f, 0.01f, 0.99f)
            : float2(0.5f, 0.5f);
    }
    int2 c = clamp(int2(uv * float2(gGiDim)), int2(0), int2(gGiDim) - 1);

    float dist = max(0.12f, length(posW - gCameraPos));
    float giCellScale = float(gScreenDim.x) / float(max(1u, gGiDim.x));
    float giPitch = max(1.45f * dist * gPixelWorldScale * giCellScale, 0.005f);
    float inv2SigStrict2 = 1.f / (2.f * max(4.2f * giPitch, 0.22f) * max(4.2f * giPitch, 0.22f));
    float inv2SigHemi2   = 1.f / (2.f * max(6.5f * giPitch, 0.35f) * max(6.5f * giPitch, 0.35f));
    float strictPlaneTol = max(2.0f * giPitch, 0.07f);
    float hemiPlaneTol   = max(4.2f * giPitch, 0.16f);
    uint idT = instFlagT & kPureGiInstMask;

    float3 sumStrict = 0.f, sumHemi = 0.f;
    float wStrict = 0.f, wHemi = 0.f;
    [unroll] for (uint ring = 0u; ring < 2u; ++ring)
    {
        if (ring == 1u && wStrict >= 0.08f) break;
        int stepCells = (ring == 0u) ? 2 : 5;
        [unroll] for (int dy = -1; dy <= 1; ++dy)
        {
            [unroll] for (int dx = -1; dx <= 1; ++dx)
            {
                if (ring == 1u && dx == 0 && dy == 0) continue;
                int2 q = clamp(c + int2(dx, dy) * stepCells, int2(0), int2(gGiDim) - 1);
                [unroll] for (uint facet = 0u; facet < 2u; ++facet)
                {
                    float4 qa = (facet == 0u) ? gScreenGiPosArea[q]  : gScreenGiSecPosArea[q];
                    float4 ir = (facet == 0u) ? gScreenGiIrradIn[q]  : gScreenGiSecIrradIn[q];
                    if (qa.w <= 1e-16f || ir.a <= 0.f) continue;
                    float4 ni = (facet == 0u) ? gScreenGiNormInst[q] : gScreenGiSecNormInst[q];
                    uint qPack = asuint(ni.w);
                    if (((qPack ^ instFlagT) & kPureGiGlassBit) != 0u) continue;
                    bool folQ = (qPack & kPureGiFolBit) != 0u;
                    if (folQ != isFol) continue;
                    uint idQ = qPack & kPureGiInstMask;

                    float nd = dot(normT, ni.xyz);
                    float3 dv = qa.xyz - posW;
                    float d2 = dot(dv, dv);
                    if (isFol)
                    {
                        if (idQ == idT && nd > -0.25f)
                        {
                            float w = (0.35f + 0.65f * saturate(0.5f + 0.5f * nd)) * exp(-d2 * inv2SigStrict2);
                            sumStrict += w * ir.rgb;
                            wStrict += w;
                        }
                        else if (nd > 0.35f)
                        {
                            float w = saturate(nd) * exp(-d2 * inv2SigHemi2) * 0.25f;
                            sumHemi += w * ir.rgb;
                            wHemi += w;
                        }
                    }
                    else
                    {
                        float planeDist = abs(dot(dv, normT));
                        if (nd > 0.72f && planeDist <= strictPlaneTol)
                        {
                            float u = (nd - 0.72f) * (1.f / 0.28f);
                            float w = (u * u) * exp(-d2 * inv2SigStrict2);
                            sumStrict += w * ir.rgb;
                            wStrict += w;
                        }
                        if (nd > 0.45f && planeDist <= hemiPlaneTol)
                        {
                            float uH = (nd - 0.45f) * (1.f / 0.55f);
                            float w = (uH * uH) * exp(-d2 * inv2SigHemi2);
                            sumHemi += w * ir.rgb;
                            wHemi += w;
                        }
                    }
                }
            }
        }
    }
    if (isFol && wStrict <= 1e-6f && wHemi <= 1e-6f)
        return evalBehindGlassCoarseField(posW, normT);
    sliverTrustOut = saturate(wStrict * 6.0f + wHemi * 1.5f);
    float3 eStrict = (wStrict > 1e-6f) ? max(0.f, sumStrict / wStrict) : 0.f;
    float3 eHemi   = (wHemi   > 1e-6f) ? max(0.f, sumHemi   / wHemi)   : eStrict;
    float strictBlend = saturate(wStrict * 16.0f);
    return (wStrict > 1e-6f) ? lerp(eHemi, eStrict, strictBlend) : ((wHemi > 1e-6f) ? eHemi : 0.f);
}

// Fast contiguous 3D 3-representative centroid coarse baked-cluster evaluation ONLY for offscreen reflections or deeply occluded points.
// Averages all 3 baked photon representatives into a single stabilized centroid + normal (1 rsqrt & 1 exitant eval instead of 3).
float3 evalCoarseCluster3Rep(BakedCluster bc, float3 posW, float3 normT, float3 gridSpan, float h5, float regSq, bool isL7)
{
    float3 p0 = emitterUnpackGridPos(bc.rep0PosNorm, gGridOrigin, gridSpan);
    float3 d0 = p0 - posW;
    float hCur = isL7 ? (h5 * 4.f) : h5;
    if (dot(normT, d0) <= -1.8f * hCur)
        return 0.f;
    if (!isL7 && dot(d0, d0) >= 9.f * h5 * h5)
        return 0.f;

    float3 evPos = p0;
    float3 nRawSum = emitterUnpackGridNormRaw(bc.rep0PosNorm);
    if (bc.rep1PosNorm.x != bc.rep0PosNorm.x || bc.rep1PosNorm.y != bc.rep0PosNorm.y)
    {
        float3 p1 = emitterUnpackGridPos(bc.rep1PosNorm, gGridOrigin, gridSpan);
        float3 n1 = emitterUnpackGridNormRaw(bc.rep1PosNorm);
        float3 p2 = p1, n2 = n1;
        if (bc.rep2PosNorm.x != bc.rep1PosNorm.x || bc.rep2PosNorm.y != bc.rep1PosNorm.y)
        {
            p2 = emitterUnpackGridPos(bc.rep2PosNorm, gGridOrigin, gridSpan);
            n2 = emitterUnpackGridNormRaw(bc.rep2PosNorm);
        }
        evPos = (p0 + p1 + p2) * (1.f / 3.f);
        nRawSum += n1 + n2;
    }

    float3 d = evPos - posW;
    float ndRaw = dot(normT, d);
    if (ndRaw <= 1e-4f) return 0.f;
    float r2 = dot(d, d);
    if (!(r2 > 1e-4f)) return 0.f;
    if (!isL7 && r2 >= 4.f * h5 * h5) return 0.f;
    if (isL7  && r2 <= h5 * h5)       return 0.f;
    float invR = rsqrt(r2);
    float r = r2 * invR;
    float wBand = isL7 ? saturate((r - h5) / max(h5, 1e-3f)) : (1.f - saturate((r - h5) / max(h5, 1e-3f)));
    if (!(wBand > 1e-4f)) return 0.f;
    float cosR = ndRaw * invR;
    if (cosR <= 1e-4f) return 0.f;
    float nLen2 = dot(nRawSum, nRawSum);
    float3 nSum = (nLen2 > 1e-8f) ? (nRawSum * rsqrt(nLen2)) : float3(0.f, 1.f, 0.f);
    float3 wi = d * invR;
    return evalBakedClusterRepExitant(bc, nSum, -wi) * (wBand * cosR / (r2 + regSq));
}

float3 evalBehindGlassCoarseField(float3 posW, float3 normT)
{
    float3 irradL7 = 0.f, irradL5 = 0.f;
    float3 gridSpan = pureGiGridSpan();
    float h5 = gGridH0 * 32.f;
    float reg5 = 0.36f * h5 * h5;
    float h7 = gGridH0 * 128.f;
    float reg7 = 0.22f * h7 * h7;

    // 1. Linear scan of pre-compacted global L=7 clusters across all 3 baked representatives
    uint cntL7 = min(gCoarseL7CountIn.Load(0u), kMaxCoarseL7Clusters);
    [loop] for (uint i = 0u; i < cntL7; ++i)
    {
        BakedCluster bc = gBakedClustersIn[gCoarseL7SlotsIn[i]];
        if (bc.totalScaled9e5 == 0u) continue;
        irradL7 += evalCoarseCluster3Rep(bc, posW, normT, gridSpan, h5, reg7, true);
    }

    // 2. Exact +-2*h5 support-bounded L=5 voxels filtered via L2-resident dense L=5 brick bitmask
    float rSup5 = 2.f * h5 + 0.01f;
    int3 cMin5 = max(int3(floor((posW - float3(rSup5, h5 + 0.01f, rSup5) - gGridOrigin) / h5)), int3(0));
    int3 cMax5 = min(int3(floor((posW + float3(rSup5, h5 + 0.01f, rSup5) - gGridOrigin) / h5)), int3(31, 7, 31));
    if (normT.x > 0.92f)       cMin5.x = max(cMin5.x, int(floor((posW.x - 0.10f * h5 - gGridOrigin.x) / h5)));
    else if (normT.x < -0.92f) cMax5.x = min(cMax5.x, int(floor((posW.x + 0.10f * h5 - gGridOrigin.x) / h5)));
    if (normT.z > 0.92f)       cMin5.z = max(cMin5.z, int(floor((posW.z - 0.10f * h5 - gGridOrigin.z) / h5)));
    else if (normT.z < -0.92f) cMax5.z = min(cMax5.z, int(floor((posW.z + 0.10f * h5 - gGridOrigin.z) / h5)));
    float voxelHalfDiag = 0.88f * h5;
    [loop] for (int cz = cMin5.z; cz <= cMax5.z; ++cz)
    {
        [loop] for (int cy = cMin5.y; cy <= cMax5.y; ++cy)
        {
            [loop] for (int cx = cMin5.x; cx <= cMax5.x; ++cx)
            {
                float3 vCenter = gGridOrigin + (float3(cx, cy, cz) + 0.5f) * h5;
                if (dot(normT, vCenter - posW) <= -voxelHalfDiag) continue;
                uint3 c = uint3(cx, cy, cz);
                uint3 b = c >> 2u;
                uint3 loc = c & 3u;
                uint bitIdx = loc.x | (loc.y << 2u) | (loc.z << 4u);
                uint bWord = gDenseBricksIn.Load(emitterDenseBrickIndex(5u, b) * 8u + ((bitIdx >= 32u) ? 4u : 0u));
                if ((bWord & (1u << (bitIdx & 31u))) == 0u) continue;

                uint fMask;
                if (!lookupVoxelFaceMask(5u, c, fMask)) continue;
                [loop] while (fMask != 0u)
                {
                    uint face = firstbitlow(fMask); fMask &= fMask - 1u;
                    uint cSlot;
                    if (!lookupClusterSlot(5u, c, face, cSlot)) continue;
                    BakedCluster bc = gBakedClustersIn[cSlot];
                    if (bc.totalScaled9e5 == 0u) continue;
                    irradL5 += evalCoarseCluster3Rep(bc, posW, normT, gridSpan, h5, reg5, false);
                }
            }
        }
    }
    return max(0.f, irradL5 * 0.62f + irradL7 * 0.32f);
}

float normalResponse(float3 ng, float3 ns, float3 b)
{
    float c = clamp(dot(ns, ng), -1.f, 1.f);
    return max(0.f, 0.5f * (1.f + c) + (2.f / 3.f) * (1.f - acos(c) * M_1_PI) * dot(b, ns));
}

float integratedFrostbite(float r, float nv, float z)
{
    float a = 1.5f * r - 1.f, c = r * nv;
    float p = 1.f - nv, x = p * p * p * p * p;
    const float m0 = 1.f / 21.f, m1 = 1.f / 84.f, m2 = 1.f / 252.f, m3 = 1.f / 630.f;
    float d = a + (2.f / 3.f) * c + 0.25f * r * z;
    float d5 = a * m0 + c * m1 + 0.5f * r * z * (m0 - m2);
    float dd5 = a * a * m0 + 2.f * a * c * m1 + c * c * m2 + 0.5f * r * r * (1.f - nv * nv) * (m0 - m2)
              + r * z * (a * (m0 - m2) + c * (m1 - m3));
    return lerp(1.f, 1.f / 1.51f, r) * (1.f + x * d + d5 + x * dd5);
}

float3 primaryResponse(float4 mat, float3 ng, float3 ns, float3 v, float3 meanWi, float rough)
{
    float nv = saturate(dot(ns, v));
    if (nv <= 0.f) return 0.f;

    float3 b = 4.f * (meanWi - dot(meanWi, ng) * ng);
    b *= rsqrt(max(1.f, dot(b, b)));
    float h = normalResponse(ng, ns, b);

    float3 kd = all(isfinite(mat.xyz)) ? max(0.f, mat.xyz) : 0.f;
    uint packedF0 = asuint(mat.w);
    float3 f0 = float3(packedF0 & 255u, (packedF0 >> 8u) & 255u, (packedF0 >> 16u) & 255u) * (1.f / 255.f);
    if (!any(kd > 0.f) && !any(f0 > 0.f))
        return h;

    float4 t = float4(-1.f, -0.0275f, -0.572f, 0.022f) * rough + float4(1.f, 0.0425f, 1.04f, -0.04f);
    float a004 = min(t.x * t.x, exp2(-9.28f * nv)) * t.x + t.y;
    float2 ab = saturate(float2(-1.04f, 1.04f) * a004 + t.zw);
    float maxF0 = max(f0.x, max(f0.y, f0.z));
    float edge = saturate(50.f * maxF0);
    float3 ks = saturate(f0 * ab.x + edge * ab.y);
    float3 kdEff = kd * (1.f - ks);
    float3 encoded = kdEff + ks;

    float metallicMask = saturate((maxF0 - 0.06f) * 10.f);
    float nvGeo = saturate(dot(ng, v));
    float dielGrazingAtten = lerp(saturate(nvGeo * 2.2f + 0.14f), 1.f, metallicMask);
    float3 ksTrue = ks * lerp(1.f, dielGrazingAtten, saturate((rough - 0.20f) * 2.5f));
    float3 kdTrue = kd * (1.f - ksTrue);

    float diff = any(kdTrue > 1e-6f) ? integratedFrostbite(rough, nv, dot(b, v - ns * nv)) : 1.f;

    // Symmetric GGX spherical-cap horizon visibility + rough microfacet multi-scatter re-injection:
    // prevents grazing rough-dielectric normal maps from turning dark bluish-grey while keeping metallic gates/railings crisp.
    float alpha = rough * rough;
    float3 rMirror = reflect(-v, ns);
    float offSpec = (1.f - alpha) * (sqrt(max(0.f, 1.f - alpha)) + alpha);
    float3 rDom = normalize(lerp(ns, rMirror, offSpec));
    float lobeCap = saturate(0.5f + 0.5f * (dot(rDom, ng) / max(0.22f, rough)));
    float specHorizon = lerp(lobeCap, h, alpha);
    float specAniso = (1.f - alpha) / (1.f + 2.f * alpha);
    float specGain = specHorizon * clamp(1.f + 0.65f * specAniso * dot(b, rDom), 0.35f, 1.75f);
    float3 multiBounce = ksTrue * (1.f - specHorizon) * lerp(kd * (h * diff), f0 * (0.5f * h), metallicMask);

    return (kdTrue * (h * diff) + multiBounce + ksTrue * specGain) / max(encoded, 1e-10f);
}

float3 pureGiResolvePoint(uint2 pixel, float3 posW, float3 normT, uint2 surfT, float transRatio, bool isPrimary, bool isRefl, out float4 avgWiOut)
{
    avgWiOut = 0.f;
    uint ownerT = surfT.x;
    bool isFol = (surfT.y & 0x80000000u) != 0u;
    bool isDyn = (surfT.y & 0x40000000u) != 0u;
    bool isBehindGlass = (!isPrimary && !isRefl);
    uint instFlagT = pureGiPackNormInst(ownerT, isFol, isBehindGlass, isDyn, transRatio);
    float2 uvHint = isRefl ? float2(-1.f, -1.f) : ((float2(pixel) + 0.5f) / float2(gScreenDim));

    float matchTrust = 0.f;
    float3 screenE = pureGiSampleScreen(posW, normT, instFlagT, uvHint, avgWiOut, matchTrust);
    if (!isRefl)
    {
        bool highDivCurvedLens = false;
        if (!isPrimary)
        {
            float4 currH = mul(gViewProj, float4(posW, 1.f));
            if (all(isfinite(currH)) && currH.w > 1e-5f)
            {
                float2 currPinUv = (currH.xy / currH.w) * float2(0.5f, -0.5f) + 0.5f;
                if (length((currPinUv - uvHint) * float2(gScreenDim)) > 6.0f)
                {
                    float footP = max(gTerminalNorm[pixel].w, 0.004f);
                    int2 maxPxT = int2(gScreenDim) - 1;
                    float4 pxPos = gTerminalPos[min(int2(pixel) + int2(1, 0), maxPxT)];
                    float4 pyPos = gTerminalPos[min(int2(pixel) + int2(0, 1), maxPxT)];
                    float divT = 0.f;
                    if (pxPos.w > 0.5f && all(isfinite(pxPos.xyz))) divT = max(divT, distance(posW, pxPos.xyz));
                    if (pyPos.w > 0.5f && all(isfinite(pyPos.xyz))) divT = max(divT, distance(posW, pyPos.xyz));
                    highDivCurvedLens = (divT > 5.5f * footP);
                }
            }
        }

        if (matchTrust >= 0.18f && !highDivCurvedLens)
            return screenE;
        float sliverTrust = 0.f;
        float3 sliverE = pureGiSamplePrimarySliverFallback(posW, normT, isFol, instFlagT, uvHint, sliverTrust);

        // Curved dielectric lens shoulder fallback: prefer local 3x3 DXR-shadow-traced behind-glass cells
        // so sub-cell pixels never explode 60x to unshadowed evalBehindGlassCoarseField inside dark cabinets.
        float3 glassLocalE = 0.f;
        bool hasGlassLocal = false;
        if (!isPrimary)
        {
            int2 cGlass = clamp(int2(uvHint * float2(gGiDim)), int2(0), int2(gGiDim) - 1);
            float3 sumGlassLocal = 0.f;
            float wGlassLocal = 0.f;
            [unroll] for (int dyG = -1; dyG <= 1; ++dyG)
            {
                [unroll] for (int dxG = -1; dxG <= 1; ++dxG)
                {
                    int2 qG = clamp(cGlass + int2(dxG, dyG), int2(0), int2(gGiDim) - 1);
                    [unroll] for (uint fG = 0u; fG < 2u; ++fG)
                    {
                        float4 qaG = (fG == 0u) ? gScreenGiPosArea[qG]  : gScreenGiSecPosArea[qG];
                        float4 irG = (fG == 0u) ? gScreenGiIrradIn[qG]  : gScreenGiSecIrradIn[qG];
                        if (qaG.w <= 1e-16f || irG.a <= 0.f || !all(isfinite(irG.rgb))) continue;
                        uint qPackG = asuint(((fG == 0u) ? gScreenGiNormInst[qG] : gScreenGiSecNormInst[qG]).w);
                        if ((qPackG & kPureGiGlassBit) == 0u) continue;
                        float3 rgbG = max(0.f, irG.rgb);
                        float wG = 1.f / ((1.f + float(dxG * dxG + dyG * dyG)) * (1.f + pureGiLum(rgbG) * 0.45f));
                        sumGlassLocal += wG * rgbG;
                        wGlassLocal += wG;
                    }
                }
            }
            if (wGlassLocal > 1e-4f)
            {
                glassLocalE = sumGlassLocal / wGlassLocal;
                hasGlassLocal = true;
            }
        }

        if (highDivCurvedLens && hasGlassLocal)
        {
            float effLensTrust = min(saturate(matchTrust * (1.f / 0.18f)), 0.45f);
            return lerp(glassLocalE, screenE, effLensTrust);
        }

        if (matchTrust > 1e-4f)
        {
            float3 baseE = sliverE;
            if (!isPrimary && sliverTrust <= 1e-4f)
                baseE = hasGlassLocal ? glassLocalE : evalBehindGlassCoarseField(posW, normT);
            return lerp(baseE, screenE, saturate(matchTrust * (1.f / 0.18f)));
        }
        if (isPrimary || sliverTrust >= 0.25f)
            return sliverE;

        float3 behindFallback = hasGlassLocal ? glassLocalE : evalBehindGlassCoarseField(posW, normT);
        if (!hasGlassLocal)
        {
            float3 sheetFallbackE;
            if (pureGiSampleSheet(posW, normT, ownerT, sheetFallbackE))
                behindFallback += sheetFallbackE;
        }
        return lerp(behindFallback, sliverE, saturate(sliverTrust * 4.f));
    }

    // Fresnel reflection ray (isRefl == true): match exact reflected 3D surface on screen if visible;
    // NEVER steal unrelated foreground screen GI via sliverFallback when reflected surface is offscreen/occluded!
    float edgeTrust = 0.f;
    float4 proj = mul(gViewProj, float4(posW, 1.f));
    if (all(isfinite(proj)) && proj.w > 1e-5f)
    {
        float2 uv = (proj.xy / proj.w) * float2(0.5f, -0.5f) + 0.5f;
        if (all(uv >= 0.f) && all(uv < 1.f))
        {
            float edgePx = min(min(uv.x, 1.f - uv.x) * float(gScreenDim.x), min(uv.y, 1.f - uv.y) * float(gScreenDim.y));
            edgeTrust = saturate(edgePx / 12.f);
        }
    }

    float effScreenTrust = saturate(matchTrust * (1.f / 0.25f)) * edgeTrust;
    if (effScreenTrust >= 0.999f)
        return screenE;

    float3 coarseE = evalBehindGlassCoarseField(posW, normT);
    float3 reflSheetE;
    if (pureGiSampleSheet(posW, normT, ownerT, reflSheetE))
        coarseE += reflSheetE;
    return max(0.f, lerp(coarseE, screenE, effScreenTrust));
}

[numthreads(8, 8, 1)]
void csUpsamplePureGi(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gScreenDim)) return;

#if HRENDER_FRESNEL_REFLECTION
    if (gHasRefl != 0u)
    {
        float4 rPos = gReflPos[id.xy];
        if (rPos.w > 0.5f && all(isfinite(rPos.xyz)))
        {
            float4 rNorm = gReflNorm[id.xy];
            float4 dummyWi;
            gReflIndirectOut[id.xy] = (rNorm.w > 0.f && all(isfinite(rNorm.xyz)))
                ? float4(pureGiResolvePoint(id.xy, rPos.xyz, normalize(rNorm.xyz), gReflSurf[id.xy], 0.f, false, true, dummyWi), 1.f)
                : float4(0.f);
        }
    }
#endif

    float4 pos4 = gTerminalPos[id.xy];
    float4 norm4 = gTerminalNorm[id.xy];
    if (pos4.w <= 0.5f || norm4.w <= 0.f || !all(isfinite(pos4.xyz)) || !all(isfinite(norm4.xyz)))
    {
        if (gCameraPath[id.xy].x >= 2.5f)
        {
            float2 uvPx = (float2(id.xy) + 0.5f) / float2(gScreenDim);
            int2 c = clamp(int2(uvPx * float2(gGiDim)), int2(0), int2(gGiDim) - 1);
            float3 amb = 0.f; float wA = 0.f;
            [unroll] for (int dy = -2; dy <= 2; ++dy)
            {
                [unroll] for (int dx = -2; dx <= 2; ++dx)
                {
                    int2 q = clamp(c + int2(dx, dy) * 8, int2(0), int2(gGiDim) - 1);
                    float4 qIr = gScreenGiIrradIn[q];
                    if (qIr.a > 0.f) { amb += qIr.rgb; wA += 1.f; }
                }
            }
            gPureIndirectOut[id.xy] = (wA >= 18.f) ? float4(max(0.f, amb / wA) * 0.28f, 0.5f) : float4(0.f);
        }
        else
        {
            gPureIndirectOut[id.xy] = 0.f;
        }
        return;
    }

    uint2 surf2 = gTerminalSurf[id.xy];
    bool isFoliage = (surf2.y & 0x80000000u) != 0u;
    bool isPrimary = gCameraPath[id.xy].x < 1.5f;
    float4 mat4 = gCompactMat[id.xy];
    float transRatio = 0.f;
    {
        float ktMax = float(asuint(mat4.w) >> 24u) * (1.f / 255.f);
        float kdMax = max(mat4.x, max(mat4.y, mat4.z));
        if (ktMax > 1e-3f && kdMax > 1e-3f)
            transRatio = clamp(ktMax / kdMax, 0.f, 3.5f);
    }

    float3 geoN = normalize(norm4.xyz);
    float4 angles = 0.f;
    float3 irrad = pureGiResolvePoint(id.xy, pos4.xyz, geoN, surf2, transRatio, isPrimary, false, angles);

    if (isPrimary && angles.w > 0.f && !isFoliage)
    {
        float4 surface = gShadingNorm[id.xy];
        float3 toCam = gCameraPos - pos4.xyz;
        float vLen2 = dot(toCam, toCam);
        if (dot(surface.xyz, surface.xyz) > 0.5f && all(isfinite(surface)) && vLen2 > 1e-10f)
            irrad *= primaryResponse(mat4, geoN, normalize(surface.xyz), toCam * rsqrt(vLen2), angles.xyz, saturate(surface.w));
    }
    gPureIndirectOut[id.xy] = float4(irrad, 1.f);
}
