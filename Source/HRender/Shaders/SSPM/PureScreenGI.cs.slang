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
    float3   gCameraPos;
    float    gPixelWorldScale;
    float3   gLatticeCamAnchor;
    float    gGridH0;
    float3   gGridOrigin;
    uint     gAtrousStep;
    float3   gSceneCenter;
    uint     gHasRefl;
    uint     gRandomSeed;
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

// Decoupled Reservoir Selection -> Visibility Trace intermediate 1/2-res textures
RWTexture2D<uint4>  gGiResPickOut;
RWTexture2D<float4> gGiResWeightOut;
Texture2D<uint4>    gGiResPickIn;
Texture2D<float4>   gGiResWeightIn;

Texture2D<float4>   gScreenGiIrradIn;
Texture2D<float4>   gScreenGiDirIrradIn;
Texture2D<float4>   gScreenGiSecIrradIn;
Texture2D<float4>   gScreenGiSecDirIrradIn;

RWTexture2D<float4> gScreenGiIrradOut;
RWTexture2D<float4> gScreenGiDirIrradOut;
RWTexture2D<float4> gScreenGiSecIrradOut;
RWTexture2D<float4> gScreenGiSecDirIrradOut;

// Single-Frame 8-Level 3D Forward Photon Emitter Tree resources
StructuredBuffer<PhotonEmitterVertex> gPhotonEmittersIn;
ByteAddressBuffer                     gPhotonEmitterCountIn;

RWByteAddressBuffer gDenseBricksOut;
RWByteAddressBuffer gFineBricksOut;
RWByteAddressBuffer gVoxelHashOut;
RWByteAddressBuffer gClusterKeysOut;
RWByteAddressBuffer gClusterDataOut;

ByteAddressBuffer               gDenseBricksIn;
ByteAddressBuffer               gFineBricksIn;
ByteAddressBuffer               gVoxelHashIn;
ByteAddressBuffer               gClusterKeysIn;
ByteAddressBuffer               gClusterDataIn;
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

uint makeWorldSurfaceLatticeSeed(float3 posW, float3 normR, uint packedInst)
{
    float anchorDist = max(0.20f, length(posW - gLatticeCamAnchor));
    int expCell = clamp(int(floor(log2(0.00028f * anchorDist))), -13, -5);
    float invCell = exp2(-float(expCell));

    uint face = emitterDominantFace(normR);
    float2 uvSurface;
    if (face < 2u)      uvSurface = posW.yz;
    else if (face < 4u) uvSurface = posW.xz;
    else                uvSurface = posW.xy;

    int2 q = int2(floor(uvSurface * invCell));
    uint instId = packedInst & 0x00FFFFFFu;
    uint h = emitterHash32(uint(q.x) * 73856093u ^ uint(q.y) * 19349663u ^ (face * 83492791u));
    return emitterHash32(h ^ (instId * 2654435761u) ^ (uint(expCell + 16) * 0x9e3779b9u) ^ gRandomSeed);
}

uint pureGiPackNormInst(uint instId, bool isFol, float transRatio)
{
    uint kt7 = min(127u, uint(round(clamp(transRatio, 0.f, 3.96f) * 32.f)));
    return ((instId + 1u) & 0x00FFFFFFu) | (kt7 << 24u) | (isFol ? 0x80000000u : 0u);
}

float pureGiUnpackTransRatio(uint packedInst)
{
    return float((packedInst >> 24u) & 0x7Fu) * (1.f / 32.f);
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

void binInsertVoxelAndBrick(uint level, uint3 c, uint faceBit)
{
    uint3 b = c >> 2u;
    uint3 loc = c & 3u;
    uint bitIdx = loc.x | (loc.y << 2u) | (loc.z << 4u);
    bool hi = (bitIdx >= 32u);
    uint bitMask = 1u << (bitIdx & 31u);

    if (level >= 4u)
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
        [loop] for (uint probe = 0u; probe < 8u; ++probe)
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
        [loop] for (uint probe = 0u; probe < 8u; ++probe)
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
                if ((gVoxelHashOut.Load(vAddr + 4u) & faceBit) == 0u)
                    gVoxelHashOut.InterlockedOr(vAddr + 4u, faceBit);
                break;
            }
        }
    }
}

bool binAccumulateCluster(uint level, uint3 c, uint face, float yScaled, uint3 repPacks)
{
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
        [loop] for (uint probe = 0u; probe < 8u; ++probe)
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

    uint dAddr = cSlot * 16u;
    clusterAtomicAddWeight(dAddr, yScaled);

    if (repPacks.x > gClusterDataOut.Load(dAddr + 4u))
        gClusterDataOut.InterlockedMax(dAddr + 4u, repPacks.x);
    if (repPacks.y > gClusterDataOut.Load(dAddr + 8u))
        gClusterDataOut.InterlockedMax(dAddr + 8u, repPacks.y);
    if (repPacks.z > gClusterDataOut.Load(dAddr + 12u))
        gClusterDataOut.InterlockedMax(dAddr + 12u, repPacks.z);
    return true;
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

    float yFrontRaw = pureGiLum(psiDiff + psiSpec * M_1_PI);
    float yBackRaw  = pureGiLum(psiTrans);
    bool hasFront = (yFrontRaw > 1e-9f && isfinite(yFrontRaw));
    bool hasBack  = (yBackRaw  > 1e-9f && isfinite(yBackRaw));
    if (!hasFront && !hasBack)
        return;

    uint geomSeed = emitterHash32(asuint(ev.posW.x) ^ emitterHash32(asuint(ev.posW.y) ^ emitterHash32(asuint(ev.posW.z) ^ ev.packedGeoN ^ gRandomSeed)));
    uint3 repFront = 0u;
    if (hasFront)
    {
        float u0 = emitterHashToUnitOpen(geomSeed ^ 0x68bc21ebu);
        float u1 = emitterHashToUnitOpen(geomSeed ^ 0x02e5be93u);
        float u2 = emitterHashToUnitOpen(geomSeed ^ 0x967a889bu);
        repFront = uint3(
            emitterPackGumbelRep(yFrontRaw / max(-log(u0), 1e-6f), id.x),
            emitterPackGumbelRep(yFrontRaw / max(-log(u1), 1e-6f), id.x),
            emitterPackGumbelRep(yFrontRaw / max(-log(u2), 1e-6f), id.x));
    }

    uint3 repBack = 0u;
    if (hasBack)
    {
        float u0 = emitterHashToUnitOpen(geomSeed ^ 0xa511e9b3u);
        float u1 = emitterHashToUnitOpen(geomSeed ^ 0x63d83595u);
        float u2 = emitterHashToUnitOpen(geomSeed ^ 0xb5297a4du);
        repBack = uint3(
            emitterPackGumbelRep(yBackRaw / max(-log(u0), 1e-6f), id.x),
            emitterPackGumbelRep(yBackRaw / max(-log(u1), 1e-6f), id.x),
            emitterPackGumbelRep(yBackRaw / max(-log(u2), 1e-6f), id.x));
    }

    uint faceFront = emitterNormalOctant(geoN);
    uint faceBack  = faceFront ^ 1u;
    uint combinedFaceMask = (hasFront ? (1u << faceFront) : 0u) | (hasBack ? (1u << faceBack) : 0u);
    float yFrontScaled = yFrontRaw * overflowScale;
    float yBackScaled  = yBackRaw  * overflowScale;

    float3 rel = (ev.posW - gGridOrigin) / max(gGridH0, 1e-5f);
    int3 c0 = int3(floor(rel));
    if (any(c0 < 0) || c0.x >= 1024 || c0.y >= 256 || c0.z >= 1024)
        return;

    // Insert ONLY at finest level L = 0 (with lossless overflow fallback to L = 1);
    // coarser levels L = 1..7 are reduced bottom-up by csMipPhotonClusters (zero coarse L2 atomic contention).
    uint3 c = uint3(c0);
    if (hasFront)
    {
        if (binAccumulateCluster(0u, c, faceFront, yFrontScaled, repFront))
            binInsertVoxelAndBrick(0u, c, 1u << faceFront);
        else if (binAccumulateCluster(1u, c >> 1u, faceFront, yFrontScaled, repFront))
            binInsertVoxelAndBrick(1u, c >> 1u, 1u << faceFront);
    }
    if (hasBack)
    {
        if (binAccumulateCluster(0u, c, faceBack, yBackScaled, repBack))
            binInsertVoxelAndBrick(0u, c, 1u << faceBack);
        else if (binAccumulateCluster(1u, c >> 1u, faceBack, yBackScaled, repBack))
            binInsertVoxelAndBrick(1u, c >> 1u, 1u << faceBack);
    }
}

[numthreads(256, 1, 1)]
void csMipPhotonClusters(uint3 id : SV_DispatchThreadID)
{
    uint srcLevel = gAtrousStep;
    uint srcCount = 524288u >> srcLevel;
    if (id.x >= srcCount)
        return;

    uint srcSlot = emitterClusterLevelBase(srcLevel) + id.x;
    uint cKey = gClusterKeysOut.Load(srcSlot * 4u);
    if (cKey == 0u)
        return;

    uint dAddr = srcSlot * 16u;
    float sumWeight = asfloat(gClusterDataOut.Load(dAddr));
    uint rep0 = gClusterDataOut.Load(dAddr + 4u);
    if (!(sumWeight > 1e-12f) || !isfinite(sumWeight) || rep0 == 0u)
        return;
    uint rep1 = gClusterDataOut.Load(dAddr + 8u);
    uint rep2 = gClusterDataOut.Load(dAddr + 12u);

    uint cx   = cKey & 1023u;
    uint cy   = (cKey >> 10u) & 255u;
    uint cz   = (cKey >> 18u) & 1023u;
    uint face = (cKey >> 28u) & 7u;

    uint dstLevel = srcLevel + 1u;
    uint3 cParent = uint3(cx, cy, cz) >> 1u;
    binInsertVoxelAndBrick(dstLevel, cParent, 1u << face);
    binAccumulateCluster(dstLevel, cParent, face, sumWeight, uint3(rep0, rep1, rep2));
}

// ============================================================================
// Pass 1b: Pre-Bake 3 Independent Representative Surface Points per Cluster
//          + Linearly Compact Global L=7 Coarse Cluster Slot List
// ============================================================================

void loadRepSurfaceAndAccumulate(
    uint vplIdx, float share, uint clusterFace, float sumWeight,
    float3 invSpan, out uint2 packedPosNormOut,
    inout float3 accDiff, inout float3 accSpecOverPi,
    out bool isBackOut, out uint packedReflRoughOut)
{
    PhotonEmitterVertex ev = gPhotonEmittersIn[vplIdx];
    float3 gN = emitterUnpackOctNorm16(ev.packedGeoN);
    isBackOut = (emitterNormalOctant(gN) != clusterFace);
    float3 outN = isBackOut ? (-gN) : gN;
    packedPosNormOut = emitterPackGridPosNorm(ev.posW, outN, gGridOrigin, invSpan);
    packedReflRoughOut = isBackOut ? 0u : ev.packedReflRough;

    if (isBackOut)
    {
        float3 psiTrans = emitterUnpackRgb9e5(ev.transPowerRgb9e5);
        float yRaw = pureGiLum(psiTrans);
        if (yRaw > 1e-12f)
            accDiff += psiTrans * (share * (sumWeight / yRaw));
    }
    else
    {
        float3 psiDiff = emitterUnpackRgb9e5(ev.diffPowerRgb9e5);
        float3 psiSpecOverPi = emitterUnpackRgb9e5(ev.specPowerRgb9e5) * M_1_PI;
        float yRaw = pureGiLum(psiDiff + psiSpecOverPi);
        if (yRaw > 1e-12f)
        {
            float scale = share * (sumWeight / yRaw);
            accDiff += psiDiff * scale;
            accSpecOverPi += psiSpecOverPi * scale;
        }
    }
}

[numthreads(256, 1, 1)]
void csBakeClusters(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= kValidClusterSlotLimit)
        return;

    uint cKey = gClusterKeysIn.Load(id.x * 4u);
    if (cKey == 0u)
        return;

    uint4 raw = gClusterDataIn.Load4(id.x * 16u);
    float sumWeight = asfloat(raw.x);
    if (!(sumWeight > 1e-12f) || !isfinite(sumWeight) || raw.y == 0u)
    {
        BakedCluster emptyBc = {};
        gBakedClustersOut[id.x] = emptyBc;
        return;
    }

    uint clusterFace = (cKey >> 28u) & 7u;
    uint idx0 = raw.y & 0xFFFFFu;
    uint idx1 = (raw.z != 0u) ? (raw.z & 0xFFFFFu) : idx0;
    uint idx2 = (raw.w != 0u) ? (raw.w & 0xFFFFFu) : idx0;

    float3 invSpan = pureGiInvGridSpan();
    float3 accDiff = 0.f, accSpecOverPi = 0.f;
    uint2 pn0 = 0u, pn1 = 0u, pn2 = 0u;
    bool back0 = false, dummyBack = false;
    uint reflRough0 = 0u, dummyRefl = 0u;

    loadRepSurfaceAndAccumulate(idx0, 1.f / 3.f, clusterFace, sumWeight, invSpan, pn0, accDiff, accSpecOverPi, back0, reflRough0);
    if (idx1 == idx0)
    {
        pn1 = pn0;
        // Double idx0's contribution instead of re-fetching global memory
        accDiff *= 2.f;
        accSpecOverPi *= 2.f;
    }
    else
    {
        loadRepSurfaceAndAccumulate(idx1, 1.f / 3.f, clusterFace, sumWeight, invSpan, pn1, accDiff, accSpecOverPi, dummyBack, dummyRefl);
    }

    if (idx2 == idx0)
    {
        pn2 = pn0;
        // Add one more 1/3 share of idx0
        bool bTmp; uint rTmp; uint2 pnTmp;
        loadRepSurfaceAndAccumulate(idx0, 1.f / 3.f, clusterFace, sumWeight, invSpan, pnTmp, accDiff, accSpecOverPi, bTmp, rTmp);
    }
    else if (idx2 == idx1)
    {
        pn2 = pn1;
        bool bTmp; uint rTmp; uint2 pnTmp;
        loadRepSurfaceAndAccumulate(idx1, 1.f / 3.f, clusterFace, sumWeight, invSpan, pnTmp, accDiff, accSpecOverPi, bTmp, rTmp);
    }
    else
    {
        loadRepSurfaceAndAccumulate(idx2, 1.f / 3.f, clusterFace, sumWeight, invSpan, pn2, accDiff, accSpecOverPi, dummyBack, dummyRefl);
    }

    float3 accTotal = accDiff + accSpecOverPi;
    float lumTot = pureGiLum(accTotal);
    BakedCluster bc = {};
    if (lumTot > 1e-12f && isfinite(lumTot))
    {
        bc.rep0PosNorm    = pn0;
        bc.rep1PosNorm    = pn1;
        bc.rep2PosNorm    = pn2;
        bc.totalScaled9e5 = emitterPackRgb9e5(accTotal * 0.125f);
        float specShare = saturate(pureGiLum(accSpecOverPi) / lumTot);
        if (specShare > 0.08f && !back0)
        {
            float3 rDir; float rough;
            emitterUnpackReflRough(reflRough0, rDir, rough);
            if (rough < 0.65f)
                bc.specPack = emitterPackSpecLobe(specShare, rDir, rough);
        }
    }
    gBakedClustersOut[id.x] = bc;

    // Level 7 clusters reside in disjoint dense slice [1040384 .. 1041407].
    if (id.x >= 1040384u && id.x < 1041408u && bc.totalScaled9e5 != 0u && lumTot > 0.015f)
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
    float3 pA, float3 nA, float footA, uint instA, bool folA,
    float3 pB, float3 nB, uint instB, bool folB)
{
    if (folA && folB && instA == instB)
        return distance(pB, pA) <= max(3.0f * footA, 0.09f) && dot(nB, nA) >= 0.30f;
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

[numthreads(8, 8, 1)]
void csInitScreenGiGrid(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gGiDim))
        return;

    uint2 basePx = id.xy * 3u;
    bool   valid[9];
    float3 pos[9];
    float3 norm[9];
    float  foot[9];
    float  leafA[9];
    uint   inst[9];
    bool   fol[9];
    float  tRatio[9];

    [unroll] for (uint k = 0u; k < 9u; ++k)
    {
        valid[k]  = false;
        pos[k]    = 0.f;
        norm[k]   = 0.f;
        foot[k]   = 0.01f;
        leafA[k]  = 0.f;
        inst[k]   = 0u;
        fol[k]    = false;
        tRatio[k] = 0.f;

        uint2 px = basePx + uint2(k % 3u, k / 3u);
        if (all(px < gScreenDim))
        {
            float4 n4 = gReceiverNorm[px];
            float a = gSslpmLeafArea[px.y * gScreenDim.x + px.x];
            if (n4.w > 0.f && a > 1e-16f && all(isfinite(n4)))
            {
                float3 p = gReceiverPos[px].xyz;
                if (all(isfinite(p)))
                {
                    uint2 s2 = gReceiverSurf[px];
                    valid[k] = true;
                    pos[k]   = p;
                    norm[k]  = normalize(n4.xyz);
                    foot[k]  = n4.w;
                    leafA[k] = a;
                    inst[k]  = s2.x;
                    fol[k]   = (s2.y & 0x80000000u) != 0u;
                    if (fol[k])
                    {
                        float4 mat4 = gCompactMat[px];
                        float ktMax = float(asuint(mat4.w) >> 24u) * (1.f / 255.f);
                        float kdMax = max(mat4.x, max(mat4.y, mat4.z));
                        if (ktMax > 1e-3f && kdMax > 1e-3f)
                            tRatio[k] = clamp(ktMax / kdMax, 0.f, 3.5f);
                    }
                }
            }
        }
    }

    int bestSeed = -1;
    uint bestCount = 0u;
    [unroll] for (uint s = 0u; s < 9u; ++s)
    {
        if (!valid[s]) continue;
        uint cnt = 0u;
        [unroll] for (uint k = 0u; k < 9u; ++k)
        {
            if (valid[k] && pureGiSameSubcellFacet(pos[s], norm[s], foot[s], inst[s], fol[s], pos[k], norm[k], inst[k], fol[k]))
                ++cnt;
        }
        if (cnt > bestCount)
        {
            bestCount = cnt;
            bestSeed = int(s);
        }
    }

    if (bestSeed < 0)
    {
        gScreenGiPosAreaOut[id.xy]     = 0.f;
        gScreenGiNormInstOut[id.xy]    = 0.f;
        gScreenGiSecPosAreaOut[id.xy]  = 0.f;
        gScreenGiSecNormInstOut[id.xy] = 0.f;
        return;
    }

    bool inPri[9];
    float priArea = 0.f, priCnt = 0.f, priTRatio = 0.f;
    float3 priPosSum = 0.f, priNormSum = 0.f;
    [unroll] for (uint k = 0u; k < 9u; ++k)
    {
        inPri[k] = false;
        if (valid[k] && pureGiSameSubcellFacet(
                pos[bestSeed], norm[bestSeed], foot[bestSeed], inst[bestSeed], fol[bestSeed],
                pos[k], norm[k], inst[k], fol[k]))
        {
            inPri[k] = true;
            priArea += leafA[k];
            priPosSum += pos[k];
            priNormSum += norm[k];
            priTRatio += tRatio[k];
            priCnt += 1.f;
        }
    }

    float3 priCentroid = priPosSum / max(1.f, priCnt);
    float3 priAnchorPos = pos[bestSeed];
    float priBestDist2 = 1e30f;
    [unroll] for (uint k = 0u; k < 9u; ++k)
    {
        if (inPri[k])
        {
            float d2 = dot(pos[k] - priCentroid, pos[k] - priCentroid);
            if (d2 < priBestDist2) { priBestDist2 = d2; priAnchorPos = pos[k]; }
        }
    }
    float3 priNorm = dot(priNormSum, priNormSum) > 1e-12f ? normalize(priNormSum) : norm[bestSeed];
    uint priPack = pureGiPackNormInst(inst[bestSeed], fol[bestSeed], priTRatio / max(1.f, priCnt));
    gScreenGiPosAreaOut[id.xy]  = float4(priAnchorPos, priArea);
    gScreenGiNormInstOut[id.xy] = float4(priNorm, asfloat(priPack));

    int secSeed = -1;
    uint bestSecCount = 0u;
    [unroll] for (uint s = 0u; s < 9u; ++s)
    {
        if (!valid[s] || inPri[s] || (fol[bestSeed] && fol[s])) continue;
        uint cnt = 0u;
        [unroll] for (uint k = 0u; k < 9u; ++k)
        {
            if (valid[k] && !inPri[k] && pureGiSameSubcellFacet(pos[s], norm[s], foot[s], inst[s], fol[s], pos[k], norm[k], inst[k], fol[k]))
                ++cnt;
        }
        if (cnt > bestSecCount)
        {
            bestSecCount = cnt;
            secSeed = int(s);
        }
    }

    if (secSeed < 0)
    {
        gScreenGiSecPosAreaOut[id.xy]  = 0.f;
        gScreenGiSecNormInstOut[id.xy] = 0.f;
        return;
    }

    bool inSec[9];
    float secArea = 0.f, secCnt = 0.f, secTRatio = 0.f;
    float3 secPosSum = 0.f, secNormSum = 0.f;
    [unroll] for (uint k = 0u; k < 9u; ++k)
    {
        inSec[k] = false;
        if (valid[k] && !inPri[k] && pureGiSameSubcellFacet(
                pos[secSeed], norm[secSeed], foot[secSeed], inst[secSeed], fol[secSeed],
                pos[k], norm[k], inst[k], fol[k]))
        {
            inSec[k] = true;
            secArea += leafA[k];
            secPosSum += pos[k];
            secNormSum += norm[k];
            secTRatio += tRatio[k];
            secCnt += 1.f;
        }
    }

    float3 secCentroid = secPosSum / max(1.f, secCnt);
    float3 secAnchorPos = pos[secSeed];
    float secBestDist2 = 1e30f;
    [unroll] for (uint k = 0u; k < 9u; ++k)
    {
        if (inSec[k])
        {
            float d2 = dot(pos[k] - secCentroid, pos[k] - secCentroid);
            if (d2 < secBestDist2) { secBestDist2 = d2; secAnchorPos = pos[k]; }
        }
    }
    float3 secNorm = dot(secNormSum, secNormSum) > 1e-12f ? normalize(secNormSum) : norm[secSeed];
    uint secPack = pureGiPackNormInst(inst[secSeed], fol[secSeed], secTRatio / max(1.f, secCnt));
    gScreenGiSecPosAreaOut[id.xy]  = float4(secAnchorPos, secArea);
    gScreenGiSecNormInstOut[id.xy] = float4(secNorm, asfloat(secPack));
}

// ============================================================================
// Pass 3a: Cooperative 8x8 Tile SRAM Cluster Preload & Reservoir Selection
// ============================================================================

static const uint kMaxTileClusters     = 160u;
static const uint kMaxNonEmptyBricks   = 48u;

struct TileCluster
{
    uint2 rep0PosNorm;
    uint2 rep1PosNorm;
    uint2 rep2PosNorm;
    float totalLum;
    uint  meta;     // bits 0..19: cSlot, bits 20..23: level (0..7), bits 24..27: subBoxMask (bits 0..3)
    uint  specPack;
};

groupshared uint        gsTileValidCount;
groupshared uint        gsTileMinDistOrd;
groupshared uint        gsTileMaxDistOrd;
groupshared uint        gsNumBoxes;
groupshared float       gsSqrtMinD;
groupshared float       gsSqrtScale;
groupshared uint        gsBoxCount[4];
groupshared uint        gsBoxHasTrans[4];
groupshared uint        gsBoxMinDistOrd[4];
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
groupshared float3      gsUnionMin;
groupshared float3      gsUnionMax;
groupshared uint        gsTileClusterCount;
groupshared uint        gsNonEmptyBrickCount;
groupshared uint3       gsNonEmptyBricks[kMaxNonEmptyBricks];
groupshared TileCluster gsTileClusters[kMaxTileClusters];

bool lookupVoxelFaceMask(uint level, uint3 c, out uint faceMask)
{
    faceMask = 0u;
    if (level >= 7u)
        return false;
    uint vKey = emitterPackVoxelKey(level, c);
    uint base = emitterVoxelLevelBase(level);
    uint mask = emitterVoxelLevelMask(level);
    uint vBase = emitterHash32(vKey);
    [loop] for (uint probe = 0u; probe < 4u; ++probe)
    {
        uint2 kf = gVoxelHashIn.Load2((base + ((vBase + probe) & mask)) * 8u);
        if (kf.x == vKey) { faceMask = kf.y; return faceMask != 0u; }
        if (kf.x == 0u)   return false;
    }
    return false;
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
    [loop] for (uint probe = 0u; probe < 4u; ++probe)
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
    [loop] for (uint probe = 0u; probe < 4u; ++probe)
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

// Scalar exitant luminous intensity factor (multiplied by precomputed totalLum) without SFU pow(log2+exp2).
float evalTileClusterRepExitantLum(float totalLum, uint specPack, float3 repOutwardN, float3 woToReceiver)
{
    float cosE = dot(repOutwardN, woToReceiver);
    if (cosE <= 1e-4f)
        return 0.f;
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
    const BakedCluster bc, uint level, float hL, float3 gridSpan, out float totalLumOut)
{
    totalLumOut = 0.f;
    if (bc.totalScaled9e5 == 0u)
        return false;
    totalLumOut = pureGiLum(emitterUnpackRgb9e5(bc.totalScaled9e5) * 8.f);
    if (!(totalLumOut > 1e-12f))
        return false;

    bool checkRMin = (level > 0u);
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

bool clusterCanAffectSubBox(uint subBox, const BakedCluster bc, uint level, float hL, float3 gridSpan, out float totalLumOut)
{
    totalLumOut = 0.f;
    if (gsBoxCount[subBox] == 0u)
        return false;
    return clusterCanAffectArbitraryBox(
        gsBoxMin[subBox], gsBoxMax[subBox], gsBoxNormMin[subBox], gsBoxNormMax[subBox], gsBoxHasTrans[subBox] == 0u,
        bc, level, hL, gridSpan, totalLumOut);
}

TileCluster makeTileCluster(const BakedCluster bc, float totalLum, uint cSlot, uint level, uint subBoxMask)
{
    TileCluster tc;
    tc.rep0PosNorm = bc.rep0PosNorm;
    tc.rep1PosNorm = bc.rep1PosNorm;
    tc.rep2PosNorm = bc.rep2PosNorm;
    tc.totalLum    = totalLum;
    tc.meta        = (cSlot & 0xFFFFFu) | ((level & 0xFu) << 20u) | ((subBoxMask & 0xFu) << 24u);
    tc.specPack    = bc.specPack;
    return tc;
}

void considerTileClusterRep<let K : uint>(
    uint2 repPosNorm, float totalLum, uint specPack, uint cSlot, uint repIdx, uint level, float hL,
    float rMinSq, float rMaxSq, float invKappaH0Sq, float minEll,
    float3 gridSpan, float3 posR, float3 normR, float transRatio, float r0Sq, float3 tR, inout uint rngState,
    inout float resW[K], inout uint resPick[K])
{
    if (level == 0u && minEll > 0.5f)
        return;
    float3 evPos = emitterUnpackGridPos(repPosNorm, gGridOrigin, gridSpan);
    float3 d = evPos - posR;
    float r2 = dot(d, d);
    float effRMinSq = (level == 1u && minEll > 0.5f) ? 1e-8f : rMinSq;
    if (!(r2 > effRMinSq) || (level + 1u < kEmitterLevels && r2 >= rMaxSq))
        return;

    float ndRaw = dot(normR, d);
    if (transRatio <= 1e-4f && ndRaw <= 1e-5f)
        return;

    float ell = clamp(0.5f * log2(max(r2, 1e-8f) * invKappaH0Sq), minEll, float(kEmitterLevels - 1u));
    float wL = 1.f - abs(ell - float(level));
    if (!(wL > 1e-5f))
        return;

    float invR = rsqrt(r2);
    float3 wi = d * invR;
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

    float3 evOutN = emitterUnpackGridNorm(repPosNorm);
    float lumI = evalTileClusterRepExitantLum(totalLum, specPack, evOutN, -wi);
    if (!(lumI > 1e-12f))
        return;

    // Regularize only L=0 finite voxel-patch solid angle (eliminates 1-2 cm corner point singularities without darkening L=1..7).
    float frontRegSq = (level == 0u) ? max(r0Sq, 0.13f * hL * hL) : r0Sq;
    float backRegSq  = max(r0Sq, 0.25f * hL * hL);
    float geomKernel = 1.f / (r2 + (receiverBackTrans ? backRegSq : frontRegSq));
    float candLum = lumI * (wL * geomKernel * cosR);
    if (!(candLum > 1e-10f) || !isfinite(candLum))
        return;

    uint q = (K == 2u && dot(wi, tR) < 0.f) ? 1u : 0u;
    resW[q] += candLum;

    uint pickTag = (cSlot & 0xFFFFFu) | ((repIdx & 3u) << 20u) | (receiverBackTrans ? 0x80000000u : 0u);
    rngState = emitterHash32(rngState ^ (pickTag * 0x85ebca6bu));
    float u = (float(rngState >> 8u) + 0.5f) * (1.f / 16777216.f);
    if (u * resW[q] < candLum)
        resPick[q] = pickTag;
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
    if (L > 0u)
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
void csSelectGiReservoirs(uint3 id : SV_DispatchThreadID, uint groupIdx : SV_GroupIndex)
{
    if (groupIdx == 0u)
    {
        gsTileValidCount = 0u;
        gsTileMinDistOrd = 0xFFFFFFFFu;
        gsTileMaxDistOrd = 0u;
    }
    if (groupIdx < 4u)
    {
        gsBoxCount[groupIdx]       = 0u;
        gsBoxHasTrans[groupIdx]    = 0u;
        gsBoxMinDistOrd[groupIdx]  = 0xFFFFFFFFu;
        [unroll] for (uint a = 0u; a < 3u; ++a)
        {
            gsBoxMinOrd[groupIdx][a]     = 0xFFFFFFFFu;
            gsBoxMaxOrd[groupIdx][a]     = 0u;
            gsBoxNormMinOrd[groupIdx][a] = 0xFFFFFFFFu;
            gsBoxNormMaxOrd[groupIdx][a] = 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    bool inBounds = all(id.xy < gGiDim);
    float4 priPa = 0.f, priNi = 0.f;
    float4 secPa = 0.f, secNi = 0.f;
    bool hasPri = false, hasSec = false;
    float priTransRatio = 0.f, secTransRatio = 0.f;
    float priCamDist = 0.f, secCamDist = 0.f;

    if (inBounds)
    {
        priPa = gScreenGiPosArea[id.xy];
        if (priPa.w > 1e-16f)
        {
            hasPri = true;
            priNi = gScreenGiNormInst[id.xy];
            priTransRatio = pureGiUnpackTransRatio(asuint(priNi.w));
            priCamDist = max(0.10f, length(priPa.xyz - gCameraPos));
            uint dOrd = pureGiOrderedUint(priCamDist);
            InterlockedMin(gsTileMinDistOrd, dOrd);
            InterlockedMax(gsTileMaxDistOrd, dOrd);
            InterlockedAdd(gsTileValidCount, 1u);
        }

        secPa = gScreenGiSecPosArea[id.xy];
        if (secPa.w > 1e-16f)
        {
            hasSec = true;
            secNi = gScreenGiSecNormInst[id.xy];
            secTransRatio = pureGiUnpackTransRatio(asuint(secNi.w));
            secCamDist = max(0.10f, length(secPa.xyz - gCameraPos));
            uint dOrd = pureGiOrderedUint(secCamDist);
            InterlockedMin(gsTileMinDistOrd, dOrd);
            InterlockedMax(gsTileMaxDistOrd, dOrd);
            InterlockedAdd(gsTileValidCount, 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gsTileValidCount == 0u)
    {
        if (inBounds)
        {
            gGiResPickOut[id.xy]   = uint4(0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0u);
            gGiResWeightOut[id.xy] = 0.f;
        }
        return;
    }

    if (groupIdx == 0u)
    {
        float minD = max(0.10f, pureGiUnorderedFloat(gsTileMinDistOrd));
        float maxD = max(minD, pureGiUnorderedFloat(gsTileMaxDistOrd));
        if (maxD - minD > 2.5f * gGridH0)
        {
            gsNumBoxes  = 4u;
            gsSqrtMinD  = sqrt(minD);
            gsSqrtScale = 3.999f / max(sqrt(maxD) - gsSqrtMinD, 1e-4f);
        }
        else
        {
            gsNumBoxes  = 1u;
            gsSqrtMinD  = 0.f;
            gsSqrtScale = 0.f;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint priBox = 0u, secBox = 0u;
    if (hasPri)
    {
        priBox = (gsNumBoxes > 1u) ? uint(clamp(int(floor((sqrt(priCamDist) - gsSqrtMinD) * gsSqrtScale)), 0, 3)) : 0u;
        tileExpandSubBox(priBox, priPa.xyz, priNi.xyz, priTransRatio, pureGiOrderedUint(priCamDist));
    }
    if (hasSec)
    {
        secBox = (gsNumBoxes > 1u) ? uint(clamp(int(floor((sqrt(secCamDist) - gsSqrtMinD) * gsSqrtScale)), 0, 3)) : 0u;
        tileExpandSubBox(secBox, secPa.xyz, secNi.xyz, secTransRatio, pureGiOrderedUint(secCamDist));
    }
    GroupMemoryBarrierWithGroupSync();

    if (groupIdx < 4u && gsBoxCount[groupIdx] > 0u)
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
    GroupMemoryBarrierWithGroupSync();

    if (groupIdx == 0u)
    {
        float3 uMin = float3(1e30f), uMax = float3(-1e30f);
        [unroll] for (uint sb = 0u; sb < 4u; ++sb)
        {
            if (gsBoxCount[sb] > 0u)
            {
                uMin = min(uMin, gsBoxMin[sb]);
                uMax = max(uMax, gsBoxMax[sb]);
            }
        }
        gsUnionMin = uMin;
        gsUnionMax = uMax;
    }
    GroupMemoryBarrierWithGroupSync();

    float priW[2] = { 0.f, 0.f };
    uint  priP[2] = { 0x7FFFFFFFu, 0x7FFFFFFFu };
    float priR0Sq = 0.f;
    float3 priTR = 0.f;
    uint priLatSeed = 0u;
    uint priBoxBit = 1u << (24u + priBox);
    if (hasPri)
    {
        float r0 = emitterVcmRadius(priPa.xyz, gCameraPos);
        priR0Sq = r0 * r0;
        priTR = buildWorldTangentAxis(priNi.xyz);
        priLatSeed = makeWorldSurfaceLatticeSeed(priPa.xyz, priNi.xyz, asuint(priNi.w));
    }

    float secW[2] = { 0.f, 0.f };
    uint  secP[2] = { 0x7FFFFFFFu, 0x7FFFFFFFu };
    float secR0Sq = 0.f;
    float3 secTR = 0.f;
    uint secLatSeed = 0u;
    uint secBoxBit = 1u << (24u + secBox);
    if (hasSec)
    {
        float r0 = emitterVcmRadius(secPa.xyz, gCameraPos);
        secR0Sq = r0 * r0;
        secTR = buildWorldTangentAxis(secNi.xyz);
        secLatSeed = makeWorldSurfaceLatticeSeed(secPa.xyz, secNi.xyz, asuint(secNi.w));
    }

    float priMinEll = (priCamDist > 10.0f) ? 1.0f : 0.0f;
    float secMinEll = (secCamDist > 10.0f) ? 1.0f : 0.0f;
    float tileMinDist = pureGiUnorderedFloat(gsTileMinDistOrd);
    float3 gridSpan = pureGiGridSpan();
    float invKappaH0 = 1.f / max(kEmitterRadialKappa * gGridH0, 1e-5f);
    float invKappaH0Sq = invKappaH0 * invKappaH0;
    uint cntL7 = min(gCoarseL7CountIn.Load(0u), kMaxCoarseL7Clusters);
    uint numBoxes = gsNumBoxes;
    uint tileSalt = ((id.x >> 3u) * 3u) + ((id.y >> 3u) * 5u);

    // Bounded O(1) brick-compacted 64-lane parallel SRAM sweep with low VGPR footprint (<11 KB SRAM, zero divergent tail).
    [loop] for (int Li = 7; Li >= 0; --Li)
    {
        uint L = uint(Li);
        if (L == 0u && tileMinDist > 10.0f)
            continue;
        float hL = gGridH0 * float(1u << L);
        float rMinL = (L > 0u) ? (0.5f * kEmitterRadialKappa * hL) : 1e-4f;
        float rMaxL = 2.0f * kEmitterRadialKappa * hL;
        float rMinSqL = rMinL * rMinL;
        float rMaxSqL = rMaxL * rMaxL;
        uint priRng = priLatSeed ^ ((L + 1u) * 0x9e3779b9u);
        uint secRng = secLatSeed ^ ((L + 1u) * 0x9e3779b9u);

        if (L == 7u)
        {
            if (groupIdx == 0u)
                gsTileClusterCount = 0u;
            GroupMemoryBarrierWithGroupSync();

            [loop] for (uint i = groupIdx; i < cntL7; i += 64u)
            {
                uint cSlot = gCoarseL7SlotsIn[i];
                BakedCluster bc = gBakedClustersIn[cSlot];
                uint subMask = 0u;
                float totLum = 0.f;
                [loop] for (uint sb = 0u; sb < numBoxes; ++sb)
                {
                    float tLum = 0.f;
                    if (clusterCanAffectSubBox(sb, bc, 7u, hL, gridSpan, tLum))
                    {
                        subMask |= (1u << sb);
                        totLum = tLum;
                    }
                }
                if (subMask != 0u)
                {
                    uint dst = 0u;
                    InterlockedAdd(gsTileClusterCount, 1u, dst);
                    if (dst < kMaxTileClusters)
                        gsTileClusters[dst] = makeTileCluster(bc, totLum, cSlot, 7u, subMask);
                }
            }
            GroupMemoryBarrierWithGroupSync();

            uint rawCnt7 = gsTileClusterCount;
            uint evalCnt7 = min(rawCnt7, kMaxTileClusters);
            float cScale7 = (rawCnt7 > kMaxTileClusters) ? (float(rawCnt7) / float(kMaxTileClusters)) : 1.f;
            if (evalCnt7 > 0u && (hasPri || hasSec))
            {
                [loop] for (uint i = 0u; i < evalCnt7; ++i)
                {
                    TileCluster tc = gsTileClusters[i];
                    float scaledLum = tc.totalLum * cScale7;
                    uint cSlot = tc.meta & 0xFFFFFu;
                    if (hasPri && (tc.meta & priBoxBit) != 0u)
                    {
                        uint mPri = (priLatSeed + cSlot) % 3u;
                        uint2 pnPri = (mPri == 0u) ? tc.rep0PosNorm : ((mPri == 1u) ? tc.rep1PosNorm : tc.rep2PosNorm);
                        considerTileClusterRep<2u>(
                            pnPri, scaledLum, tc.specPack, cSlot, mPri, 7u, hL,
                            rMinSqL, rMaxSqL, invKappaH0Sq, priMinEll, gridSpan,
                            priPa.xyz, priNi.xyz, priTransRatio, priR0Sq, priTR, priRng,
                            priW, priP);
                    }
                    if (hasSec && (tc.meta & secBoxBit) != 0u)
                    {
                        uint mSec = (secLatSeed + cSlot) % 3u;
                        uint2 pnSec = (mSec == 0u) ? tc.rep0PosNorm : ((mSec == 1u) ? tc.rep1PosNorm : tc.rep2PosNorm);
                        considerTileClusterRep<2u>(
                            pnSec, scaledLum, tc.specPack, cSlot, mSec, 7u, hL,
                            rMinSqL, rMaxSqL, invKappaH0Sq, secMinEll, gridSpan,
                            secPa.xyz, secNi.xyz, secTransRatio, secR0Sq, secTR, secRng,
                            secW, secP);
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
            continue;
        }

        float rPad = 1.85f * kEmitterRadialKappa * hL + 0.004f;
        float rMinShell0 = (L > 0u) ? rMinL : 0.f;
        float rMinSq0 = rMinShell0 * rMinShell0;
        int3 gridDim = int3(1024 >> L, 256 >> L, 1024 >> L);

        if (groupIdx == 0u)
        {
            gsNonEmptyBrickCount = 0u;
            gsTileClusterCount   = 0u;
        }
        if (groupIdx < 4u)
        {
            bool skipFarL0 = (L == 0u) && (pureGiUnorderedFloat(gsBoxMinDistOrd[groupIdx]) > 10.0f);
            if (groupIdx < numBoxes && gsBoxCount[groupIdx] > 0u && !skipFarL0)
            {
                gsBoxCMin[groupIdx] = max(int3(floor((gsBoxMin[groupIdx] - rPad - gGridOrigin) / hL)), int3(0));
                gsBoxCMax[groupIdx] = min(int3(floor((gsBoxMax[groupIdx] + rPad - gGridOrigin) / hL)), gridDim - 1);
            }
            else
            {
                gsBoxCMin[groupIdx] = int3(1);
                gsBoxCMax[groupIdx] = int3(0);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        int3 uMin = max(int3(floor((gsUnionMin - rPad - gGridOrigin) / hL)), int3(0));
        int3 uMax = min(int3(floor((gsUnionMax + rPad - gGridOrigin) / hL)), gridDim - 1);
        uint numUnionBricks = 0u;
        uint3 ubMin = 0u, ubSpan = 0u;
        if (all(uMin <= uMax))
        {
            ubMin = uint3(uMin) >> 2u;
            uint3 ubMax = uint3(uMax) >> 2u;
            ubSpan = ubMax - ubMin + 1u;
            numUnionBricks = ubSpan.x * ubSpan.y * ubSpan.z;
        }

        // Only sweep the union AABB when numBoxes == 1 or coarse union <= 32 bricks;
        // on silhouette depth discontinuities at fine levels, quarter-warps sweep their own tight sub-boxes.
        bool useUnionBricks = (numBoxes <= 1u) || (numUnionBricks <= 32u);
        if (useUnionBricks)
        {
            if (numUnionBricks > 0u)
            {
                uint bStride = (numUnionBricks > 256u) ? min(64u, (numUnionBricks + 255u) >> 8u) : 1u;
                uint bStart  = (bStride > 1u) ? ((tileSalt + L * 7u) % bStride) : 0u;
                uint bxy     = ubSpan.x * ubSpan.y;
                [loop] for (uint bIdx = bStart + groupIdx * bStride; bIdx < numUnionBricks; bIdx += 64u * bStride)
                {
                    uint bzOff = bIdx / bxy;
                    uint rem   = bIdx - bzOff * bxy;
                    uint byOff = rem / ubSpan.x;
                    uint bxOff = rem - byOff * ubSpan.x;
                    uint3 b    = ubMin + uint3(bxOff, byOff, bzOff);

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
                    if (bSubMask == 0u || ((subLo | subHi) == 0u))
                        continue;

                    uint2 bMask = 0u;
                    if (L >= 4u)
                        bMask = gDenseBricksIn.Load2(emitterDenseBrickIndex(L, b) * 8u);
                    else if (!lookupFineBrickMask(L, b, bMask))
                        continue;

                    bMask.x &= subLo;
                    bMask.y &= subHi;
                    if ((bMask.x | bMask.y) == 0u)
                        continue;

                    uint dst = 0u;
                    InterlockedAdd(gsNonEmptyBrickCount, 1u, dst);
                    if (dst < kMaxNonEmptyBricks)
                    {
                        uint packB = (b.x & 0xFFu) | ((b.z & 0xFFu) << 8u) | ((b.y & 0x3Fu) << 16u)
                                   | ((bSubMask & 0xFu) << 22u) | (min(bStride - 1u, 63u) << 26u);
                        gsNonEmptyBricks[dst] = uint3(packB, bMask.x, bMask.y);
                    }
                }
            }
        }
        else
        {
            uint sb    = groupIdx >> 4u;
            uint lane  = groupIdx & 15u;
            int3 sbMinC = gsBoxCMin[sb];
            int3 sbMaxC = gsBoxCMax[sb];
            if (gsBoxCount[sb] > 0u && all(sbMinC <= sbMaxC))
            {
                uint3 sbBMin  = uint3(sbMinC) >> 2u;
                uint3 sbBMax  = uint3(sbMaxC) >> 2u;
                uint3 sbBSpan = sbBMax - sbBMin + 1u;
                uint numSbBricks = sbBSpan.x * sbBSpan.y * sbBSpan.z;
                if (numSbBricks > 0u)
                {
                    uint bStride = (numSbBricks > 128u) ? min(64u, (numSbBricks + 127u) >> 7u) : 1u;
                    uint bStart  = (bStride > 1u) ? ((tileSalt + L * 7u + sb) % bStride) : 0u;
                    uint bxy     = sbBSpan.x * sbBSpan.y;
                    uint sbBit   = 1u << sb;
                    [loop] for (uint bIdx = bStart + lane * bStride; bIdx < numSbBricks; bIdx += 16u * bStride)
                    {
                        uint bzOff = bIdx / bxy;
                        uint rem   = bIdx - bzOff * bxy;
                        uint byOff = rem / sbBSpan.x;
                        uint bxOff = rem - byOff * sbBSpan.x;
                        uint3 b    = sbBMin + uint3(bxOff, byOff, bzOff);

                        float3 bMinPad = gGridOrigin + float3(b << 2u) * hL - 0.003f;
                        float3 bMaxPad = bMinPad + 4.f * hL + 0.006f;
                        if (!brickCanAffectSubBox(sb, bMinPad, bMaxPad, L, rMinSq0, rMaxSqL))
                            continue;

                        uint subLo, subHi;
                        computeBrickRangeSubmask(b, sbMinC, sbMaxC, subLo, subHi);
                        if ((subLo | subHi) == 0u)
                            continue;

                        uint2 bMask = 0u;
                        if (L >= 4u)
                            bMask = gDenseBricksIn.Load2(emitterDenseBrickIndex(L, b) * 8u);
                        else if (!lookupFineBrickMask(L, b, bMask))
                            continue;

                        bMask.x &= subLo;
                        bMask.y &= subHi;
                        if ((bMask.x | bMask.y) == 0u)
                            continue;

                        uint dst = 0u;
                        InterlockedAdd(gsNonEmptyBrickCount, 1u, dst);
                        if (dst < kMaxNonEmptyBricks)
                        {
                            uint packB = (b.x & 0xFFu) | ((b.z & 0xFFu) << 8u) | ((b.y & 0x3Fu) << 16u)
                                       | ((sbBit & 0xFu) << 22u) | (min(bStride - 1u, 63u) << 26u);
                            gsNonEmptyBricks[dst] = uint3(packB, bMask.x, bMask.y);
                        }
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        uint rawBricks = gsNonEmptyBrickCount;
        uint brickCnt = min(rawBricks, kMaxNonEmptyBricks);
        float brickCapScale = (rawBricks > kMaxNonEmptyBricks) ? (float(rawBricks) / float(kMaxNonEmptyBricks)) : 1.f;

        // Bijective odd-stride permutation over 0..63 visits all 0..brickCnt-1 bricks without barriers inside the loop.
        [loop] for (uint biRaw = 0u; biRaw < 64u; ++biRaw)
        {
            uint bi = (biRaw * 29u + L * 7u) & 63u;
            if (bi >= brickCnt)
                continue;

            uint3 nb = gsNonEmptyBricks[bi];
            uint bSubMask = (nb.x >> 22u) & 0xFu;
            float bWeight = float(((nb.x >> 26u) & 0x3Fu) + 1u) * brickCapScale;
            uint word = (groupIdx < 32u) ? nb.y : nb.z;
            if ((word & (1u << (groupIdx & 31u))) != 0u)
            {
                uint3 b = uint3(nb.x & 0xFFu, (nb.x >> 16u) & 0x3Fu, (nb.x >> 8u) & 0xFFu);
                uint3 c = (b << 2u) + uint3(groupIdx & 3u, (groupIdx >> 2u) & 3u, groupIdx >> 4u);
                float3 vMinPad = gGridOrigin + float3(c) * hL - 0.003f;
                float3 vMaxPad = vMinPad + hL + 0.006f;

                uint vSubMask = 0u;
                [loop] for (uint m = bSubMask; m != 0u; m &= m - 1u)
                {
                    uint sb = firstbitlow(m);
                    if (brickCanAffectSubBox(sb, vMinPad, vMaxPad, L, rMinSq0, rMaxSqL))
                        vSubMask |= (1u << sb);
                }

                uint fMask;
                if (vSubMask != 0u && lookupVoxelFaceMask(L, c, fMask))
                {
                    [loop] while (fMask != 0u)
                    {
                        uint face = firstbitlow(fMask);
                        fMask &= fMask - 1u;
                        uint cSlot;
                        if (lookupClusterSlot(L, c, face, cSlot))
                        {
                            BakedCluster bc = gBakedClustersIn[cSlot];
                            uint cSubMask = 0u;
                            float totLum = 0.f;
                            [loop] for (uint m = vSubMask; m != 0u; m &= m - 1u)
                            {
                                uint sb = firstbitlow(m);
                                float tLum = 0.f;
                                if (clusterCanAffectSubBox(sb, bc, L, hL, gridSpan, tLum))
                                {
                                    cSubMask |= (1u << sb);
                                    totLum = tLum;
                                }
                            }
                            if (cSubMask != 0u)
                            {
                                uint dst = 0u;
                                InterlockedAdd(gsTileClusterCount, 1u, dst);
                                if (dst < kMaxTileClusters)
                                    gsTileClusters[dst] = makeTileCluster(bc, totLum * bWeight, cSlot, L, cSubMask);
                            }
                        }
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        uint curCnt = gsTileClusterCount;
        if (curCnt > 0u && (hasPri || hasSec))
        {
            uint evalCnt = min(curCnt, kMaxTileClusters);
            float cScale = (curCnt > kMaxTileClusters) ? (float(curCnt) / float(kMaxTileClusters)) : 1.f;
            [loop] for (uint i = 0u; i < evalCnt; ++i)
            {
                TileCluster tc = gsTileClusters[i];
                float scaledLum = tc.totalLum * cScale;
                uint cSlot = tc.meta & 0xFFFFFu;
                if (hasPri && (tc.meta & priBoxBit) != 0u)
                {
                    uint mPri = (priLatSeed + cSlot) % 3u;
                    uint2 pnPri = (mPri == 0u) ? tc.rep0PosNorm : ((mPri == 1u) ? tc.rep1PosNorm : tc.rep2PosNorm);
                    considerTileClusterRep<2u>(
                        pnPri, scaledLum, tc.specPack, cSlot, mPri, L, hL,
                        rMinSqL, rMaxSqL, invKappaH0Sq, priMinEll, gridSpan,
                        priPa.xyz, priNi.xyz, priTransRatio, priR0Sq, priTR, priRng,
                        priW, priP);
                }
                if (hasSec && (tc.meta & secBoxBit) != 0u)
                {
                    uint mSec = (secLatSeed + cSlot) % 3u;
                    uint2 pnSec = (mSec == 0u) ? tc.rep0PosNorm : ((mSec == 1u) ? tc.rep1PosNorm : tc.rep2PosNorm);
                    considerTileClusterRep<2u>(
                        pnSec, scaledLum, tc.specPack, cSlot, mSec, L, hL,
                        rMinSqL, rMaxSqL, invKappaH0Sq, secMinEll, gridSpan,
                        secPa.xyz, secNi.xyz, secTransRatio, secR0Sq, secTR, secRng,
                        secW, secP);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (!inBounds)
        return;

    uint4 picks = uint4(0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu);
    float4 weights = 0.f;
    if (hasPri)
    {
        picks.xy   = uint2(priP[0], priP[1]);
        weights.xy = float2(priW[0], priW[1]);
    }
    if (hasSec)
    {
        picks.zw   = uint2(secP[0], secP[1]);
        weights.zw = float2(secW[0], secW[1]);
    }

    gGiResPickOut[id.xy]   = picks;
    gGiResWeightOut[id.xy] = weights;
}

// ============================================================================
// Pass 3b: Slim Single-RayQuery Visibility Trace + Short-Range VCM Merge
// ============================================================================

#if HRENDER_GI_ENABLE_RAYQUERY
bool traceGiVisibilityRay(float3 posR, float3 normR, float cellSide, float3 dir, float dist, out float hitDistOut)
{
    hitDistOut = dist;
    float bias = min(0.0025f, max(5e-4f, 0.15f * cellSide));
    float tMax = dist - max(0.005f, 0.003f * dist);
    if (tMax <= 2e-4f)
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

    uint4 picks     = gGiResPickIn[id.xy];
    float4 weights  = gGiResWeightIn[id.xy];
    uint selfIdx    = id.y * gGiDim.x + id.x;
    float3 gridSpan = pureGiGridSpan();

    // Unified single-RayQuery loop over Primary (facet 0, K=2) and Secondary (facet 1, K=2) facets.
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

        float3 normR = (facet == 0u) ? gScreenGiNormInst[id.xy].xyz : gScreenGiSecNormInst[id.xy].xyz;
        float camDist = max(length(pa.xyz - gCameraPos), 0.12f);
        float pxSide = max(gPixelWorldScale, 5e-4f) * camDist;
        float effArea = max(pa.w, max(pxSide * pxSide, 1e-7f));
        float cellSide = sqrt(effArea);

        uint2 fPicks   = (facet == 0u) ? picks.xy   : picks.zw;
        float2 fWeight = (facet == 0u) ? weights.xy : weights.zw;

        float3 eConn = 0.f, mConn = 0.f;
        float hitWSum = 0.f, hitSqrtSum = 0.f;
        [loop] for (uint q = 0u; q < 2u; ++q)
        {
            float w = (q == 0u) ? fWeight.x : fWeight.y;
            uint pick = (q == 0u) ? fPicks.x : fPicks.y;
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
            bool vis = traceGiVisibilityRay(pa.xyz, receiverBackTrans ? (-normR) : normR, cellSide, wi, dist, hitDist);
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
        float3 eMerge = rawMergeFlux / effArea;
        if (!all(isfinite(eMerge))) eMerge = 0.f;
        float yMerge = pureGiLum(eMerge);
        float mergeCap = max(0.85f * (fWeight.x + fWeight.y), 0.18f);
        float mergeScale = (yMerge > mergeCap) ? (mergeCap / yMerge) : 1.f;
        eMerge *= mergeScale;

        uint4 dirRaw = (facet == 0u) ? gScreenGiDirFluxIn.Load4(16u * selfIdx) : gScreenGiSecDirFluxIn.Load4(16u * selfIdx);
        float yMergeFlux = pureGiLum(rawMergeFlux);
        float3 mMerge = (yMergeFlux > 1e-18f && all(isfinite(asfloat(dirRaw.xyz))))
            ? (((asfloat(dirRaw.xyz) * 2.f - yMergeFlux) / effArea) * mergeScale)
            : 0.f;

        float3 eTot = max(0.f, eMerge + eConn);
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
    bool folP = (instFlagP & 0x80000000u) != 0u;
    bool folQ = (instFlagQ & 0x80000000u) != 0u;
    uint idP = instFlagP & 0x00FFFFFFu;
    uint idQ = instFlagQ & 0x00FFFFFFu;

    if (folP && folQ && idP != 0u && idP == idQ)
    {
        float nd = dot(nP, nQ);
        if (nd <= 0.35f) return 0.f;
        float dLen = distance(posQ, posP);
        float sigmaF = min(max(1.6f * giPitchP * float(stepScale), 0.025f), 0.065f);
        float wDist = exp(-(dLen * dLen) / (2.f * sigmaF * sigmaF));
        return wDist * pow(saturate(nd), 3.f);
    }
    if (folP != folQ)
        return 0.f;

    float ndot = dot(nP, nQ);
    if (ndot <= 0.86f)
        return 0.f;
    float uN = saturate((ndot - 0.86f) / 0.14f);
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
    if (dEff > 3.2f * sigmaW || dLen > max(5.5f * sigmaW, 0.38f))
        return 0.f;
    float wWorldDist = exp(-(dEff * dEff) / (2.f * sigmaW * sigmaW));

    float sinHalf = sqrt(max(0.f, 0.5f * (1.f - min(1.f, ndot))));
    float planeErr = max(0.f, max(abs(dot(d, nP)), abs(dot(d, nQ))) - 1.05f * dLen * sinHalf);
    float sigmaP = clamp(1.15f * giPitchP * sqrt(float(max(1u, stepScale))), 0.0035f, 0.017f);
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
    float4 irPri = gScreenGiIrradIn[q];
    float4 dirPri = 0.f;
    float wPri = 0.f;
    if (qaPri.w > 1e-16f && irPri.w > 1e-16f)
    {
        float4 niPri = gScreenGiNormInst[q];
        dirPri = gScreenGiDirIrradIn[q];
        wPri = pureGiPairWeight(posP, nP, instP, giPitchP, viewDirP, cosViewP, stepScale, centerHitT, qaPri.xyz, niPri.xyz, asuint(niPri.w), dirPri.w);
    }

    float4 qaSec = gScreenGiSecPosArea[q];
    float4 irSec = gScreenGiSecIrradIn[q];
    float4 dirSec = 0.f;
    float wSec = 0.f;
    if (qaSec.w > 1e-16f && irSec.w > 1e-16f)
    {
        float4 niSec = gScreenGiSecNormInst[q];
        dirSec = gScreenGiSecDirIrradIn[q];
        wSec = pureGiPairWeight(posP, nP, instP, giPitchP, viewDirP, cosViewP, stepScale, centerHitT, qaSec.xyz, niSec.xyz, asuint(niSec.w), dirSec.w);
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
    float cosViewP = max(0.24f, abs(dot(nP, viewDirP)));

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

    // Narrow bevels, reveals, sills, and diagonal (~25-30 deg) moldings miss most 3x3 axis/45-deg taps at wide steps:
    // probe intermediate knight's-move angles (26.6 / 63.4 / 116.6 / 153.4 deg) + half-step axial taps ONLY when under-supported.
    if (gAtrousStep >= 2u && neighMatchSum < 0.28f)
    {
        int hs = max(1, int(gAtrousStep) / 2);
        static const int2 kExtraOffsets[12] = {
            int2( 2,  1), int2(-2, -1), int2( 2, -1), int2(-2,  1),
            int2( 1,  2), int2(-1, -2), int2( 1, -2), int2(-1,  2),
            int2( 1,  0), int2(-1,  0), int2( 0,  1), int2( 0, -1)
        };
        [unroll] for (uint e = 0u; e < 12u; ++e)
        {
            int2 q = int2(coord) + kExtraOffsets[e] * hs;
            evalManifoldNeighborTap(
                q, 0.08f, posP, nP, instP, giPitchP, viewDirP, cosViewP,
                gAtrousStep, centerHitT, neighAcc, neighMatchSum);
        }
    }

    SurfaceLookup acc = neighAcc;
    if (centerIr.w > 1e-16f)
    {
        float4 cIr = centerIr;
        if (gAtrousStep == 1u && neighAcc.light.w > 1e-16f && neighMatchSum >= 0.10f)
        {
            float neighLum = pureGiLum(neighAcc.light.rgb / neighAcc.light.w);
            float cLum = pureGiLum(cIr.rgb);
            float maxLum = neighLum * 6.0f + 1.5f;
            if (cLum > maxLum)
                cIr.rgb *= (maxLum / cLum);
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

    float4 priIr, priDir;
    filterFacetManifold(id.xy, gScreenGiPosArea[id.xy], gScreenGiNormInst[id.xy], false, priIr, priDir);
    gScreenGiIrradOut[id.xy]    = priIr;
    gScreenGiDirIrradOut[id.xy] = priDir;

    float4 secIr, secDir;
    filterFacetManifold(id.xy, gScreenGiSecPosArea[id.xy], gScreenGiSecNormInst[id.xy], true, secIr, secDir);
    gScreenGiSecIrradOut[id.xy]    = secIr;
    gScreenGiSecDirIrradOut[id.xy] = secDir;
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
    float margin = 0.25f * cellWorld64;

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

bool pureGiSampleSheet(float3 posW, float3 normT, uint ownerT, out float3 sheetE)
{
    sheetE = 0.f;
    uint numSheets = gSheetControl[0];
    if (numSheets == 0u) return false;
    if ((gSheetControl[1] & (1u << (ownerT & 31u))) == 0u) return false;

    float3 rel = posW - gSceneCenter;
    [loop] for (uint s = 0u; s < numSheets; ++s)
    {
        PureGiSheetInfo sh = gSheets[s];
        if (sh.owner != ownerT) continue;
        if (dot(sh.normal, normT) < 0.965f) continue;
        if (abs(dot(rel, sh.normal) - sh.planeD) > sh.planeTol) continue;

        float2 chart64 = ((float2(dot(rel, sh.tu), dot(rel, sh.tv)) - float2(sh.originU, sh.originV)) * sh.invCellSize) * 0.125f;
        if (any(chart64 < 0.25f) || any(chart64 >= float(kGiSheetDim) - 0.25f)) continue;

        float2 g = chart64 - 0.5f;
        int2 b = int2(floor(g));
        float2 f = clamp(g - float2(b), 0.f, 1.f);
        uint baseIdx = s * kGiSheetCells;
        float3 sumE = 0.f;
        float wSum = 0.f;
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            int2 q = clamp(b + int2(int(k & 1u), int(k >> 1u)), int2(0), int(kGiSheetDim) - 1);
            float4 ir = gSheetGiIrradIn[baseIdx + uint(q.y) * kGiSheetDim + uint(q.x)];
            if (ir.a > 0.f)
            {
                float w = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
                sumE += w * ir.rgb;
                wSum += w;
            }
        }
        if (wSum > 1e-5f)
        {
            sheetE = max(0.f, sumE / wSum);
            return true;
        }
    }
    return false;
}

void sampleBestCellFacet(
    int2 q, float wSpatial, float3 posW, float3 normT, uint instFlagT, float giPitch, float3 viewDir, float cosPin, uint stepScale,
    inout SurfaceLookup sum, inout float matchWeight, float matchScale)
{
    float4 qaPri = gScreenGiPosArea[q];
    float4 irPri = gScreenGiIrradIn[q];
    float wPri = 0.f;
    if (qaPri.w > 1e-16f && irPri.w > 0.f)
    {
        float4 niPri = gScreenGiNormInst[q];
        wPri = pureGiPairWeight(posW, normT, instFlagT, giPitch, viewDir, cosPin, stepScale, 4.0f, qaPri.xyz, niPri.xyz, asuint(niPri.w), 4.0f);
    }

    float4 qaSec = gScreenGiSecPosArea[q];
    float4 irSec = gScreenGiSecIrradIn[q];
    float wSec = 0.f;
    if (qaSec.w > 1e-16f && irSec.w > 0.f)
    {
        float4 niSec = gScreenGiSecNormInst[q];
        wSec = pureGiPairWeight(posW, normT, instFlagT, giPitch, viewDir, cosPin, stepScale, 4.0f, qaSec.xyz, niSec.xyz, asuint(niSec.w), 4.0f);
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
    float cosPin = max(0.18f, abs(dot(viewDir, normT)));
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

// Normal-consistent Dual-Facet (Pri + Sec) fallback for rare 1-pixel subcell bevel slivers (never bleeds from perpendicular sunlit walls).
float3 pureGiSamplePrimarySliverFallback(float3 posW, float3 normT)
{
    float4 proj = mul(gViewProj, float4(posW, 1.f));
    float2 uv = (all(isfinite(proj)) && proj.w > 1e-5f)
        ? clamp((proj.xy / proj.w) * float2(0.5f, -0.5f) + 0.5f, 0.01f, 0.99f)
        : float2(0.5f, 0.5f);
    int2 c = clamp(int2(uv * float2(gGiDim)), int2(0), int2(gGiDim) - 1);
    float3 sumStrict = 0.f, sumHemi = 0.f;
    float wStrict = 0.f, wHemi = 0.f;
    [unroll] for (int dy = -2; dy <= 2; ++dy)
    {
        [unroll] for (int dx = -2; dx <= 2; ++dx)
        {
            int2 q = clamp(c + int2(dx, dy), int2(0), int2(gGiDim) - 1);
            float4 qaP = gScreenGiPosArea[q];
            float4 irP = gScreenGiIrradIn[q];
            if (qaP.w > 1e-16f && irP.a > 0.f)
            {
                float nd = dot(normT, gScreenGiNormInst[q].xyz);
                float d = distance(qaP.xyz, posW);
                if (nd > 0.72f)
                {
                    float u = (nd - 0.72f) * (1.f / 0.28f);
                    float w = (u * u) * exp(-(d * d) / (2.f * 0.22f * 0.22f));
                    sumStrict += w * irP.rgb;
                    wStrict += w;
                }
                else if (nd > 0.05f)
                {
                    float w = (nd * nd) * exp(-(d * d) / (2.f * 0.35f * 0.35f));
                    sumHemi += w * irP.rgb;
                    wHemi += w;
                }
            }
            float4 qaS = gScreenGiSecPosArea[q];
            float4 irS = gScreenGiSecIrradIn[q];
            if (qaS.w > 1e-16f && irS.a > 0.f)
            {
                float nd = dot(normT, gScreenGiSecNormInst[q].xyz);
                float d = distance(qaS.xyz, posW);
                if (nd > 0.72f)
                {
                    float u = (nd - 0.72f) * (1.f / 0.28f);
                    float w = (u * u) * exp(-(d * d) / (2.f * 0.22f * 0.22f));
                    sumStrict += w * irS.rgb;
                    wStrict += w;
                }
                else if (nd > 0.05f)
                {
                    float w = (nd * nd) * exp(-(d * d) / (2.f * 0.35f * 0.35f));
                    sumHemi += w * irS.rgb;
                    wHemi += w;
                }
            }
        }
    }
    if (wStrict > 1e-6f) return max(0.f, sumStrict / wStrict);
    return (wHemi > 1e-6f) ? max(0.f, sumHemi / wHemi) : 0.f;
}

// Fast contiguous 3D coarse baked-cluster evaluation ONLY for refracted behind-glass interior objects lacking a planar 64x64 sheet.
float3 evalBehindGlassCoarseField(float3 posW, float3 normT)
{
    float3 irrad = 0.f;
    float3 gridSpan = pureGiGridSpan();
    float h5 = gGridH0 * 32.f;
    float reg5 = 0.35f * h5 * h5;
    float h7 = gGridH0 * 128.f;
    float reg7 = 0.20f * h7 * h7;

    // 1. Linear scan of pre-compacted global L=7 clusters
    uint cntL7 = min(gCoarseL7CountIn.Load(0u), kMaxCoarseL7Clusters);
    [loop] for (uint i = 0u; i < cntL7; ++i)
    {
        BakedCluster bc = gBakedClustersIn[gCoarseL7SlotsIn[i]];
        if (bc.totalScaled9e5 == 0u) continue;
        float3 evPos, evOutN;
        emitterUnpackGridPosNorm(bc.rep0PosNorm, gGridOrigin, gridSpan, evPos, evOutN);
        float3 d = evPos - posW;
        float r2 = dot(d, d);
        if (!(r2 > 1e-4f)) continue;
        float r = sqrt(r2);
        float w7 = saturate((r - 0.5f * h5) / max(h5, 1e-3f));
        if (!(w7 > 1e-4f)) continue;
        float3 wi = d / r;
        float cosR = dot(normT, wi);
        if (cosR <= 1e-4f) continue;
        irrad += evalBakedClusterRepExitant(bc, evOutN, -wi) * (w7 * cosR / (r2 + reg7));
    }

    // 2. Local 3x3x3 L=5 voxels for smooth room bounce on non-planar behind-glass objects (< 0.8% of pixels)
    int3 cr5 = int3(floor((posW - gGridOrigin) / h5));
    int3 cMin5 = max(cr5 - 1, int3(0));
    int3 cMax5 = min(cr5 + 1, int3(31, 7, 31));
    [loop] for (int cz = cMin5.z; cz <= cMax5.z; ++cz)
    {
        [loop] for (int cy = cMin5.y; cy <= cMax5.y; ++cy)
        {
            [loop] for (int cx = cMin5.x; cx <= cMax5.x; ++cx)
            {
                uint3 c = uint3(cx, cy, cz);
                uint fMask;
                if (!lookupVoxelFaceMask(5u, c, fMask)) continue;
                [loop] while (fMask != 0u)
                {
                    uint face = firstbitlow(fMask); fMask &= fMask - 1u;
                    uint cSlot;
                    if (!lookupClusterSlot(5u, c, face, cSlot)) continue;
                    BakedCluster bc = gBakedClustersIn[cSlot];
                    if (bc.totalScaled9e5 == 0u) continue;
                    float3 evPos, evOutN;
                    emitterUnpackGridPosNorm(bc.rep0PosNorm, gGridOrigin, gridSpan, evPos, evOutN);
                    float3 d = evPos - posW;
                    float r2 = dot(d, d);
                    if (!(r2 > 1e-4f)) continue;
                    float r = sqrt(r2);
                    float w5 = 1.f - saturate((r - 0.5f * h5) / max(h5, 1e-3f));
                    if (!(w5 > 1e-4f)) continue;
                    float3 wi = d / r;
                    float cosR = dot(normT, wi);
                    if (cosR <= 1e-4f) continue;
                    irrad += evalBakedClusterRepExitant(bc, evOutN, -wi) * (w5 * cosR / (r2 + reg5));
                }
            }
        }
    }
    return max(0.f, irrad * 0.34f);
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

float3 primaryResponse(uint2 pixel, float3 ng, float3 ns, float3 v, float3 meanWi, float rough)
{
    float nv = saturate(dot(ns, v));
    if (nv <= 0.f) return 0.f;

    float3 b = 4.f * (meanWi - dot(meanWi, ng) * ng);
    b *= rsqrt(max(1.f, dot(b, b)));
    float h = normalResponse(ng, ns, b);

    float4 mat = gCompactMat[pixel];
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
    uint instFlagT = pureGiPackNormInst(ownerT, isFol, isFol ? transRatio : 0.f);
    float2 uvHint = isPrimary ? ((float2(pixel) + 0.5f) / float2(gScreenDim)) : float2(-1.f, -1.f);

    float matchTrust = 0.f;
    float3 screenE = pureGiSampleScreen(posW, normT, instFlagT, uvHint, avgWiOut, matchTrust);
    if (isPrimary && matchTrust > 1e-4f)
        return screenE;
    if (isPrimary)
        return pureGiSamplePrimarySliverFallback(posW, normT);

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
    float sheetTrust = matchTrust * edgeTrust;
    if (sheetTrust >= 0.999f)
        return screenE;

    float3 finalE = screenE;
    bool hasSheet = false;
    if (!isFol)
    {
        float3 sheetE;
        if (pureGiSampleSheet(posW, normT, ownerT, sheetE))
        {
            hasSheet = true;
            finalE = (sheetTrust > 0.f) ? lerp(sheetE, screenE, sheetTrust) : sheetE;
        }
    }

    if (!hasSheet && matchTrust <= 1e-4f)
        finalE = isRefl ? pureGiSamplePrimarySliverFallback(posW, normT) : evalBehindGlassCoarseField(posW, normT);
    return max(0.f, finalE);
}

[numthreads(8, 8, 1)]
void csUpsamplePureGi(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gScreenDim)) return;

#if HRENDER_FRESNEL_REFLECTION
    if (gHasRefl != 0u)
    {
        float4 rPos = gReflPos[id.xy];
        float4 rNorm = gReflNorm[id.xy];
        float4 dummyWi;
        if (rPos.w > 0.5f && rNorm.w > 0.f && all(isfinite(rPos.xyz)) && all(isfinite(rNorm.xyz)))
            gReflIndirectOut[id.xy] = float4(pureGiResolvePoint(id.xy, rPos.xyz, normalize(rNorm.xyz), gReflSurf[id.xy], 0.f, false, true, dummyWi), 1.f);
        else
            gReflIndirectOut[id.xy] = 0.f;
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
    float transRatio = 0.f;
    if (isFoliage)
    {
        float4 mat4 = gCompactMat[id.xy];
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
        float3 v = gViewWorld[id.xy].xyz;
        if (dot(surface.xyz, surface.xyz) > 0.5f && all(isfinite(surface)) && dot(v, v) > 1e-10f)
            irrad *= primaryResponse(id.xy, geoN, normalize(surface.xyz), normalize(v), angles.xyz, saturate(surface.w));
    }
    gPureIndirectOut[id.xy] = float4(irrad, 1.f);
}
