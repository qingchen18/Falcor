// Pure Screen-Space Game GI:
// 1. csInitPyramidAndClear : Clear Caustic L0..L6, Indirect GI SH1 L2..L7, & Pilot moments
// 2. csBuildPyramidCoarse  : Build bilateral coarse pyramid metadata L1..L7 + homogeneous 2x2 quad flags
// 3. csPrepareGuideBounds  : Finalize Visible Receiver Sphere & clear 32x1024 Pilot Histograms
// 4. csBuildGuideCdf       : Build 2D defensive-mixture directional guiding CDFs per light / emissive cluster
// 5. csTracePhotons        : Inline RayQuery Pilot & Guided Photon Tracer (All Light Types, Nested Volumes, Normal-Map Beams)

#ifndef GAME_GI_NEED_SCENE
#define GAME_GI_NEED_SCENE 1
#endif

#define INTERIOR_LIST_SLOT_COUNT 4
#if GAME_GI_NEED_SCENE
#include "Scene/SceneDefines.slangh"
#endif
#include "Utils/Math/MathConstants.slangh"

#if GAME_GI_NEED_SCENE
import Scene.RaytracingInline;
import Scene.HitInfo;
import Scene.Lights.LightCollection;
import Rendering.Materials.IMaterialInstance;
import Rendering.Materials.InteriorListHelpers;
import Rendering.Lights.EnvMapSampler;
import Rendering.Lights.EmissivePowerSampler;
import Rendering.Lights.LightHelpers;
import Utils.Math.MathHelpers;
import Utils.Color.ColorHelpers;
import Utils.Sampling.TinyUniformSampleGenerator;
#endif

#include "GameGICommon.slangh"

#ifndef USE_ENV_LIGHT
#define USE_ENV_LIGHT 0
#endif
#ifndef USE_EMISSIVE_LIGHTS
#define USE_EMISSIVE_LIGHTS 0
#endif
#ifndef USE_ANALYTIC_LIGHTS
#define USE_ANALYTIC_LIGHTS 0
#endif

cbuffer PerFrameCB
{
    GameGIFrameCB gFrame;
#if GAME_GI_NEED_SCENE && USE_ENV_LIGHT
    EnvMapSampler gEnvMapSampler;
#endif
#if GAME_GI_NEED_SCENE && USE_EMISSIVE_LIGHTS
    EmissivePowerSampler gEmissiveSampler;
#endif
};

cbuffer TracePassCB
{
    uint gCurrentLevel;
    uint gGuidePhase;      // 1 = Pilot, 2 = Main
    uint gCausticCapacity;
    uint gAllAnalyticCount;
};

StructuredBuffer<uint>    gAllAnalyticIds;
StructuredBuffer<float>   gAllAnalyticPowerCdf; // size = gAllAnalyticCount + 1

RWStructuredBuffer<uint2> gPyrMeta;
RWStructuredBuffer<float> gPyrArea;

RWByteAddressBuffer       gCausticMonoFlux;     // 4B/cell across L0..L6
RWByteAddressBuffer       gCausticRgbFlux;      // 12B/cell across L0..L6
RWByteAddressBuffer       gCausticPilotMoments; // 16B/tile on pilotDim

// Indirect GI Pyramid L2..L7: 24 bytes/cell = (fluxR, fluxG, fluxB, lum*wi.x, lum*wi.y, lum*wi.z)
RWByteAddressBuffer       gGiFluxSH1;

// Caustic beam buffer & dispatch args
RWStructuredBuffer<GiCausticBeamRecord> gCausticBeams;
RWByteAddressBuffer       gCausticArgs; // [0]: count, [4]: hasColoredFlux

// Visible bounds & Bloom filter + Disocclusion Micro-Hash
RWStructuredBuffer<uint>  gVisibleBounds;
StructuredBuffer<uint>    gActiveCasterMask;
StructuredBuffer<uint2>   gDisoccKeys;
RWByteAddressBuffer       gDisoccFlux;

// Guiding buffers
RWStructuredBuffer<float4> gEmitterBounds; // [0]: (visCenter.xyz, visRadius)
RWStructuredBuffer<uint>   gGuideHist;     // kMaxGuidedGroups * 1024
RWStructuredBuffer<float>  gGuideCdf;      // kMaxGuidedGroups * (1024 + 2)

// ============================================================================
// 1. Fast Buffer Clear (Caustic Pyramid + GI SH1 Pyramid + Pilot Moments)
// ============================================================================
[numthreads(256, 1, 1)]
void csClearPyramids(uint3 dtid : SV_DispatchThreadID)
{
    uint idx = dtid.x;
    uint causticCells = giPyrOffset(gFrame, 7u); // L0..L6 cells
    if (idx < causticCells)
    {
        gCausticMonoFlux.Store(idx * 4u, 0u);
        // Clear RGB only when previous frame had colored caustics (stored in gCausticArgs[8]) or frame 0
        if (gFrame.frameIndex == 0u || gCausticArgs.Load(8u) != 0u)
            gCausticRgbFlux.Store3(idx * 12u, uint3(0u, 0u, 0u));
    }
    if (idx < gFrame.totalGiCells)
    {
        uint baseB = idx * 24u;
        gGiFluxSH1.Store4(baseB, uint4(0u, 0u, 0u, 0u));
        gGiFluxSH1.Store2(baseB + 16u, uint2(0u, 0u));
    }
    uint pilotTiles = gFrame.pilotDim.x * gFrame.pilotDim.y;
    if (idx < pilotTiles)
    {
        gCausticPilotMoments.Store4(idx * 16u, uint4(0u, 0u, 0u, 0u));
    }
    if (idx == 0u)
    {
        uint prevColored = gCausticArgs.Load(4u);
        gCausticArgs.Store(0u, 0u);          // beam count = 0
        gCausticArgs.Store(4u, 0u);          // curr colored = 0
        gCausticArgs.Store(8u, prevColored); // prev colored
    }
}

// ============================================================================
// 2. Build Coarse Bilateral Pyramid Metadata (L1..L7) & Homogeneous Quad Bits
// ============================================================================
[numthreads(8, 8, 1)]
void csBuildPyramidCoarse(uint3 dtid : SV_DispatchThreadID)
{
    uint l = gCurrentLevel;
    uint2 dstDim = giPyrDim(gFrame, l);
    if (any(dtid.xy >= dstDim)) return;

    uint2 srcDim = giPyrDim(gFrame, l - 1u);
    uint srcOff = giPyrOffset(gFrame, l - 1u);
    uint dstIdx = giPyrOffset(gFrame, l) + dtid.y * dstDim.x + dtid.x;

    bool hasRef = false;
    float3 refRel = 0.f, refNorm = 0.f;
    float refTol = 0.f;
    float3 relSum = 0.f, normSum = 0.f;
    float areaSum = 0.f;

    [unroll] for (uint dy = 0u; dy < 2u; ++dy)
    {
        [unroll] for (uint dx = 0u; dx < 2u; ++dx)
        {
            uint2 cp = dtid.xy * 2u + uint2(dx, dy);
            if (any(cp >= srcDim)) continue;
            uint cIdx = srcOff + cp.y * srcDim.x + cp.x;
            float3 cNorm; float cH;
            if (!giUnpackSurfaceKey(gPyrMeta[cIdx], cNorm, cH)) continue;
            float cArea = gPyrArea[cIdx];
            if (!(cArea > 0.f)) continue;
            float3 cRel = giReconstructRelPos(gFrame, cp, l - 1u, cNorm, cH);
            float cTol = giCellTol(gFrame, cRel, cNorm, l - 1u);

            if (!hasRef)
            {
                hasRef = true;
                refRel = cRel;
                refNorm = cNorm;
                refTol = cTol;
                relSum = cRel * cArea;
                normSum = cNorm * cArea;
                areaSum = cArea;
            }
            else if (giCellsCoplanar(refRel, refNorm, refTol * 1.5f, cRel, cNorm, cTol * 1.5f))
            {
                relSum += cRel * cArea;
                normSum += cNorm * cArea;
                areaSum += cArea;
            }
        }
    }

    if (hasRef && areaSum > 1e-16f)
    {
        gPyrMeta[dstIdx] = giPackSurfaceKey(normalize(normSum), relSum / areaSum);
        gPyrArea[dstIdx] = areaSum;
    }
    else
    {
        gPyrMeta[dstIdx] = uint2(0u, 0u);
        gPyrArea[dstIdx] = 0.f;
    }
}

[numthreads(8, 8, 1)]
void csMarkHomogQuads(uint3 dtid : SV_DispatchThreadID)
{
    uint l = gCurrentLevel;
    uint2 dim = giPyrDim(gFrame, l);
    if (dtid.x + 1u >= dim.x || dtid.y + 1u >= dim.y) return;

    uint off = giPyrOffset(gFrame, l);
    uint idx0 = off + dtid.y * dim.x + dtid.x;
    uint2 key0 = gPyrMeta[idx0];
    float3 n0; float h0;
    if (!giUnpackSurfaceKey(key0, n0, h0)) return;
    float3 r0 = giReconstructRelPos(gFrame, dtid.xy, l, n0, h0);
    float t0 = giCellTol(gFrame, r0, n0, l) * 0.65f;

    [unroll] for (uint k = 1u; k < 4u; ++k)
    {
        uint2 q = dtid.xy + uint2(k & 1u, k >> 1u);
        float3 nk; float hk;
        if (!giUnpackSurfaceKey(gPyrMeta[off + q.y * dim.x + q.x], nk, hk)) return;
        if (dot(n0, nk) < 0.992f) return;
        float3 rk = giReconstructRelPos(gFrame, q, l, nk, hk);
        float3 d = rk - r0;
        if (max(abs(dot(d, n0)), abs(dot(d, nk))) > t0) return;
    }
    gPyrMeta[idx0] = uint2(key0.x | kGiKeyHomogQuadBit, key0.y);
}

// ============================================================================
// 3. Finalize Visible Receiver Bounding Sphere & Clear Pilot Histograms
// ============================================================================
[numthreads(256, 1, 1)]
void csPrepareGuideBounds(uint3 dtid : SV_DispatchThreadID)
{
    uint idx = dtid.x;
    if (idx < kMaxGuidedGroups * kGuideBinsPerLight)
    {
        gGuideHist[idx] = 0u;
    }
    if (idx == 0u)
    {
        float minX = giUnorderedFloat(gVisibleBounds[0]);
        float maxX = giUnorderedFloat(gVisibleBounds[1]);
        float minY = giUnorderedFloat(gVisibleBounds[2]);
        float maxY = giUnorderedFloat(gVisibleBounds[3]);
        float minZ = giUnorderedFloat(gVisibleBounds[4]);
        float maxZ = giUnorderedFloat(gVisibleBounds[5]);

        float3 vCenter = gFrame.sceneCenter;
        float  vRadius = gFrame.sceneRadius;
        if (minX <= maxX && minY <= maxY && minZ <= maxZ)
        {
            vCenter = 0.5f * float3(minX + maxX, minY + maxY, minZ + maxZ);
            float3 halfExt = 0.5f * float3(maxX - minX, maxY - minY, maxZ - minZ);
            // Add 20% bounce margin around visible receivers, clamped to scene sphere
            vRadius = clamp(length(halfExt) * 1.25f + gFrame.indirectWorldRadius * 2.f, 0.75f, max(1.f, gFrame.sceneRadius));
        }
        gEmitterBounds[0] = float4(vCenter, vRadius);

        float cMinX = giUnorderedFloat(gVisibleBounds[16]);
        float cMaxX = giUnorderedFloat(gVisibleBounds[17]);
        float cMinY = giUnorderedFloat(gVisibleBounds[18]);
        float cMaxY = giUnorderedFloat(gVisibleBounds[19]);
        float cMinZ = giUnorderedFloat(gVisibleBounds[20]);
        float cMaxZ = giUnorderedFloat(gVisibleBounds[21]);
        if (cMinX <= cMaxX && cMinY <= cMaxY && cMinZ <= cMaxZ)
        {
            float3 cCenter = 0.5f * float3(cMinX + cMaxX, cMinY + cMaxY, cMinZ + cMaxZ);
            float3 cHalf   = 0.5f * float3(cMaxX - cMinX, cMaxY - cMinY, cMaxZ - cMinZ);
            float  cRad    = max(0.05f, length(cHalf) * 1.15f + 0.03f);
            gEmitterBounds[1] = float4(cCenter, cRad);
        }
        else
        {
            gEmitterBounds[1] = float4(0.f, 0.f, 0.f, 0.f);
        }
    }
}

// ============================================================================
// 4. Build 2D Directional Guiding CDFs (82% Guided + 18% Defensive Uniform)
// ============================================================================
groupshared float gsBinWeights[kGuideBinsPerLight];
groupshared float gsRowSums[32];

[numthreads(256, 1, 1)]
void csBuildGuideCdf(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint g = groupID.x;
    if (g >= kMaxGuidedGroups) return;

    uint histBase = g * kGuideBinsPerLight;
    uint cdfBase  = g * (kGuideBinsPerLight + 2u);

    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        uint bin = lane * 4u + k;
        gsBinWeights[bin] = float(gGuideHist[histBase + bin]);
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane < 32u)
    {
        float rowSum = 0.f;
        [unroll] for (uint x = 0u; x < 32u; ++x)
            rowSum += gsBinWeights[lane * 32u + x];
        gsRowSums[lane] = rowSum;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u)
    {
        float totalHits = 0.f;
        [unroll] for (uint r = 0u; r < 32u; ++r) totalHits += gsRowSums[r];

        // Adaptive mixture: only engage guiding when pilot discovered >= 8 valid arrivals
        float guideMix = (totalHits >= 8.f) ? 0.82f : 0.f;
        gGuideCdf[cdfBase + 0u] = 0.f;
        float accum = 0.f;
        float invTotal = (totalHits > 0.f) ? (1.f / totalHits) : 0.f;
        float uniProb = 1.f / float(kGuideBinsPerLight);

        [loop] for (uint b = 0u; b < kGuideBinsPerLight; ++b)
        {
            float p = guideMix * (gsBinWeights[b] * invTotal) + (1.f - guideMix) * uniProb;
            accum += p;
            gGuideCdf[cdfBase + 1u + b] = accum;
        }
        gGuideCdf[cdfBase + kGuideBinsPerLight] = 1.f;
        gGuideCdf[cdfBase + kGuideBinsPerLight + 1u] = guideMix;
    }
}

float evalGuidedDensity2D(uint groupIdx, float2 uCoord)
{
    if (groupIdx >= kMaxGuidedGroups) return 1.f;
    uint cdfBase = groupIdx * (kGuideBinsPerLight + 2u);
    float guideMix = gGuideCdf[cdfBase + kGuideBinsPerLight + 1u];
    if (guideMix <= 1e-4f) return 1.f;
    uint2 b2 = min(uint2(saturate(uCoord) * 32.f), uint2(31u));
    uint bin = b2.y * 32u + b2.x;
    return max(1e-6f, (gGuideCdf[cdfBase + bin + 1u] - gGuideCdf[cdfBase + bin]) * float(kGuideBinsPerLight));
}

void makeLocalBasis(float3 axis, out float3 t, out float3 b)
{
    t = normalize(cross(axis, abs(axis.x) < 0.99f ? float3(1, 0, 0) : float3(0, 1, 0)));
    b = cross(t, axis);
}

float3 sampleCosineStandard(float2 u, out float pdf)
{
    float r = sqrt(saturate(u.x));
    float phi = kGiTwoPi * u.y;
    float s, c;
    sincos(phi, s, c);
    float z = sqrt(max(0.f, 1.f - u.x));
    pdf = z * kGiInvPi;
    return float3(r * c, r * s, z);
}

float2 invertCosineStandard(float3 localDir)
{
    float ux = saturate(1.f - localDir.z * localDir.z);
    float uy = frac(atan2(localDir.y, localDir.x) * (1.f / kGiTwoPi) + 1.f);
    return float2(ux, uy);
}
float2 sampleGuided2D(uint groupIdx, float2 uRaw, out float density)
{
    density = 1.f;
    if (groupIdx >= kMaxGuidedGroups) return uRaw;
    uint cdfBase = groupIdx * (kGuideBinsPerLight + 2u);
    float guideMix = gGuideCdf[cdfBase + kGuideBinsPerLight + 1u];
    if (guideMix <= 1e-4f) return uRaw;

    // Binary search 1024-entry CDF
    uint lo = 0u, hi = kGuideBinsPerLight;
    [unroll] for (uint iter = 0u; iter < 10u; ++iter)
    {
        uint mid = (lo + hi) >> 1u;
        if (uRaw.x >= gGuideCdf[cdfBase + mid]) lo = mid;
        else hi = mid;
    }
    uint bin = min(lo, kGuideBinsPerLight - 1u);
    float c0 = gGuideCdf[cdfBase + bin];
    float c1 = gGuideCdf[cdfBase + bin + 1u];
    float binProb = max(c1 - c0, 1e-7f);
    float fracX = saturate((uRaw.x - c0) / binProb);

    uint bx = bin & 31u;
    uint by = bin >> 5u;
    density = binProb * float(kGuideBinsPerLight);
    return float2((float(bx) + fracX) * (1.f / 32.f), (float(by) + uRaw.y) * (1.f / 32.f));
}

#if GAME_GI_NEED_SCENE
// ============================================================================
// 5. Normal-Map-Aware Ray Differential Scatter + Pyramid & Micro-Hash Deposits
// ============================================================================
void scatterPhotonBeam(
    inout GiRayBeam b,
    TriangleHit triHit,
    uint materialID,
    float3 shadingNorm,
    float3 incident,
    float3 outgoing,
    float eta,
    bool transmission)
{
    if (!b.active) return;
    uint3 indices = gScene.getIndices(triHit.instanceID, triHit.primitiveIndex);
    StaticVertexData va = gScene.getVertex(indices.x);
    StaticVertexData vb = gScene.getVertex(indices.y);
    StaticVertexData vc = gScene.getVertex(indices.z);

    float3x3 world = (float3x3)gScene.getWorldMatrix(triHit.instanceID);
    float3 e1 = mul(world, vb.position - va.position);
    float3 e2 = mul(world, vc.position - va.position);
    float3 crossE = cross(e1, e2);
    float det = dot(crossE, crossE);
    if (det < 1e-20f) { b.active = false; return; }
    float3 grad1 = cross(e2, crossE) / det;
    float3 grad2 = cross(crossE, e1) / det;

    float3x3 nt = gScene.getInverseTransposeWorldMatrix(triHit.instanceID);
    float3 n0 = mul(nt, va.normal);
    float3 dn1 = mul(nt, vb.normal - va.normal);
    float3 dn2 = mul(nt, vc.normal - va.normal);
    float3 rawInterp = n0 + dn1 * triHit.barycentrics.x + dn2 * triHit.barycentrics.y;
    float interpLen = length(rawInterp);
    if (interpLen < 1e-8f) { b.active = false; return; }
    float3 interpN = rawInterp / interpLen;
    if (dot(incident, interpN) >= 0.f) interpN = -interpN;

    float3 n = normalize(shadingNorm);
    if (dot(incident, n) >= 0.f) n = -n;

    // If normal-mapped (shading normal deviates from interpolated vertex normal, e.g. PSMS-2025-Plane / Water),
    // compute finite-difference shading normals across barycentrics!
    if (abs(dot(n, interpN)) < 0.9998f)
    {
        const float eps = 2.5e-4f;
        TriangleHit h1 = triHit;
        TriangleHit h2 = triHit;
        h1.barycentrics = float2(triHit.barycentrics.x + eps, triHit.barycentrics.y);
        h2.barycentrics = float2(triHit.barycentrics.x, triHit.barycentrics.y + eps);
        ShadingData sd1 = gScene.materials.prepareShadingData(gScene.getVertexData(h1), materialID, -incident);
        ShadingData sd2 = gScene.materials.prepareShadingData(gScene.getVertexData(h2), materialID, -incident);
        float3 n1 = dot(incident, sd1.frame.N) < 0.f ? sd1.frame.N : -sd1.frame.N;
        float3 n2 = dot(incident, sd2.frame.N) < 0.f ? sd2.frame.N : -sd2.frame.N;
        dn1 = (n1 - n) * (1.f / eps);
        dn2 = (n2 - n) * (1.f / eps);
        dn1 -= n * dot(n, dn1);
        dn2 -= n * dot(n, dn2);
    }
    else
    {
        float signedScale = sign(dot(rawInterp, n)) / interpLen;
        dn1 = (dn1 - n * dot(n, dn1)) * signedScale;
        dn2 = (dn2 - n * dot(n, dn2)) * signedScale;
    }

    float c = dot(incident, n);
    float root2 = 1.f - eta * eta * (1.f - c * c);
    if (transmission && root2 < 1e-4f) { b.active = false; return; }
    float root = sqrt(max(0.f, root2));
    float3 nominal = transmission ? (eta * incident - (eta * c + root) * n) : reflect(incident, n);
    if (dot(nominal, outgoing) < 0.995f) { b.active = false; return; }

    b.directionU = giScatterDiff(b.directionU, b.originU, dn1, dn2, grad1, grad2, incident, n, eta, root, transmission);
    b.directionV = giScatterDiff(b.directionV, b.originV, dn1, dn2, grad1, grad2, incident, n, eta, root, transmission);
    b.active = all(isfinite(b.directionU)) && all(isfinite(b.directionV));
}

bool checkDisoccBloom(float3 posW)
{
    float bloomScale = 1.f / max(0.25f, gFrame.sceneRadius * 0.04f);
    int3 bCell = int3(floor((posW - gFrame.sceneCenter) * bloomScale));
    uint bit = giDisoccBloomBit(bCell);
    return ((gVisibleBounds[6u + (bit >> 5u)] >> (bit & 31u)) & 1u) != 0u;
}

void depositToDisoccHash(float3 posW, float3 geoNorm, float3 flux, int scExp, bool isCaustic)
{
    if (all(flux <= 0.f) || !checkDisoccBloom(posW)) return;
    float3 relScene = posW - gFrame.sceneCenter;
    float cellSize = giScaleExpToSize(scExp);
    float2 uvGrid; int szMain; int szAdj; uint axisId; float cellArea;
    giDisoccProject(relScene, geoNorm, cellSize, uvGrid, szMain, szAdj, axisId, cellArea);
    bool frontSign = (axisId == 1u) ? (geoNorm.y >= 0.f) : ((axisId == 0u) ? (geoNorm.x >= 0.f) : (geoNorm.z >= 0.f));

    int2 cellUv = int2(floor(uvGrid));
    uint2 key = giPackDisoccKey2D(cellUv, szMain, axisId, frontSign, scExp, isCaustic);
    uint baseSlot = giDisoccHashSlot(key);
    [loop] for (uint p = 0u; p < kDisoccMaxProbe; ++p)
    {
        uint slot = (baseSlot + p) & kDisoccMask;
        uint2 existing = gDisoccKeys[slot];
        if (existing.y == 0u) break;
        if (existing.x == key.x && existing.y == key.y)
        {
            uint addr = slot * 12u;
            giAtomicAddF32(gDisoccFlux, addr + 0u, flux.x);
            giAtomicAddF32(gDisoccFlux, addr + 4u, flux.y);
            giAtomicAddF32(gDisoccFlux, addr + 8u, flux.z);
            break;
        }
    }
}

void depositGiPyramidLevel(uint l, float2 filmPos, float3 relPtW, float3 geoNorm, float tapTol, float3 flux, float3 wi)
{
    if (all(flux <= 0.f) || l < 2u || l >= kGiPyramidLevels) return;
    uint2 dim = giPyrDim(gFrame, l);
    uint metaOff = giPyrOffset(gFrame, l);
    uint giOff   = giCompactOffset(gFrame, l);

    float s = float(1u << l);
    float2 g = filmPos / s - 0.5f;
    int2 base = int2(floor(g));
    float2 f = g - float2(base);

    float cw[4] = { 0.f, 0.f, 0.f, 0.f };
    uint  cGiIdx[4] = { 0u, 0u, 0u, 0u };
    float rawSum = 0.f;

    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        int2 q = base + int2(int(k & 1u), int(k >> 1u));
        if (any(q < 0) || any(q >= int2(dim))) continue;
        float w = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
        if (w <= 0.02f) continue;
        uint cellLocal = uint(q.y) * dim.x + uint(q.x);
        if (giPointMatchesCell(gFrame, relPtW, geoNorm, tapTol * 1.35f, uint2(q), gPyrMeta[metaOff + cellLocal], l))
        {
            cw[k] = w;
            cGiIdx[k] = giOff + cellLocal;
            rawSum += w;
        }
    }

    if (rawSum <= 1e-5f) return;
    float invW = 1.f / max(rawSum, 0.35f);
    float3 lumDir = luminance(flux) * wi;

    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        if (cw[k] <= 0.f) continue;
        float wk = cw[k] * invW;
        float3 flxK = flux * wk;
        float3 dirK = lumDir * wk;
        uint addr = cGiIdx[k] * 24u;
        giAtomicAddF32(gGiFluxSH1, addr + 0u,  flxK.x);
        giAtomicAddF32(gGiFluxSH1, addr + 4u,  flxK.y);
        giAtomicAddF32(gGiFluxSH1, addr + 8u,  flxK.z);
        giAtomicAddF32(gGiFluxSH1, addr + 12u, dirK.x);
        giAtomicAddF32(gGiFluxSH1, addr + 16u, dirK.y);
        giAtomicAddF32(gGiFluxSH1, addr + 20u, dirK.z);
    }
}

void depositIndirectGI(float3 posW, float3 geoNorm, float3 flux, float3 wi)
{
    if (!all(isfinite(flux)) || all(flux <= 0.f)) return;

    // 1. Disocclusion Micro-Hash 2x2 bilinear deposit at exact canonical GI scale (smooth underwater/mirror GI!)
    if (checkDisoccBloom(posW))
    {
        int scExpG = giDisoccGiScaleExp(gFrame);
        float cSize = giScaleExpToSize(scExpG);
        float3 tu, tv;
        giMakeTangents(geoNorm, tu, tv);
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            float ox = ((k & 1u) != 0u ? 0.35f : -0.35f) * cSize;
            float oy = ((k & 2u) != 0u ? 0.35f : -0.35f) * cSize;
            depositToDisoccHash(posW + tu * ox + tv * oy, geoNorm, flux * 0.25f, scExpG, false);
        }
    }

    // 2. Screen-Space Scale-Space Pyramid (L2..L7) deposit
    float3 rel = posW - gFrame.cameraPos;
    float dist = length(rel);
    if (dot(-rel, geoNorm) <= 0.f) return;

    float4 clip = mul(gFrame.viewProj, float4(posW, 1.f));
    if (clip.w <= 1e-4f || !all(isfinite(clip))) return;
    float invW = 1.f / clip.w;
    float zc = clip.z * invW;
    if (zc <= 0.f || zc >= 1.f) return;

    float2 filmPos = (clip.xy * invW * float2(0.5f, -0.5f) + 0.5f) * float2(gFrame.screenDim);
    if (any(filmPos < -32.f) || any(filmPos >= float2(gFrame.screenDim) + 32.f)) return;

    float pxWorld = max(1e-5f, dist * gFrame.pixelWorldScale);
    float rPx = clamp(gFrame.indirectWorldRadius / pxWorld, 6.f, 96.f);
    float lvCont = clamp(log2(rPx / 1.5f), 2.f, 7.f);
    uint lo = clamp(uint(floor(lvCont)), 2u, 6u);
    uint hi = lo + 1u;
    float wHi = saturate(lvCont - float(lo));
    float wLo = 1.f - wHi;

    float cosTh = max(0.12f, abs(dot(rel, geoNorm)) / max(dist, 1e-6f));
    float tapTol = 2.2f * pxWorld / cosTh + 2e-4f * max(gFrame.sceneRadius, 1.f);

    if (wLo > 0.f) depositGiPyramidLevel(lo, filmPos, rel, geoNorm, tapTol, flux * wLo, wi);
    if (wHi > 0.f) depositGiPyramidLevel(hi, filmPos, rel, geoNorm, tapTol, flux * wHi, wi);
}

void depositCausticPhoton(float3 posW, float3 geoNorm, float3 flux, GiRayBeam beam, float lastSpecDist)
{
    if (!all(isfinite(flux)) || all(flux <= 0.f)) return;

    float3 uw = beam.originU;
    float3 vw = beam.originV;
    if (!beam.active || (dot(uw, uw) + dot(vw, vw)) < 1e-12f)
    {
        float3 tu, tv;
        giMakeTangents(geoNorm, tu, tv);
        float fallbackR = clamp(lastSpecDist * 0.012f, 0.003f, 0.05f);
        uw = tu * fallbackR;
        vw = tv * fallbackR;
    }

    // Clamp extreme grazing beam footprints so single aberrant rays never smear energy across entire rooms
    float maxFoot = max(0.12f, gFrame.indirectWorldRadius * 1.5f);
    float uLen = length(uw), vLen = length(vw);
    if (uLen > maxFoot) uw *= maxFoot / uLen;
    if (vLen > maxFoot) vw *= maxFoot / vLen;

    // 1. Deposit into active Disocclusion Micro-Hash cells at canonical caustic scale (2D anisotropic beam splat!)
    if (checkDisoccBloom(posW))
    {
        int scExpC = giDisoccCausticScaleExp(gFrame);
        float cSize = giScaleExpToSize(scExpC);
        float3 scaledU = uw * gFrame.causticBeamScale;
        float3 scaledV = vw * gFrame.causticBeamScale;
        uint nU = clamp(uint(ceil(2.f * length(scaledU) / max(cSize, 1e-4f))), 1u, 3u);
        uint nV = clamp(uint(ceil(2.f * length(scaledV) / max(cSize, 1e-4f))), 1u, 3u);
        float3 tapFlux = flux / float(nU * nV);
        [loop] for (uint iv = 0u; iv < nV; ++iv)
        {
            float tv = (nV == 1u) ? 0.f : ((float(iv) / float(nV - 1u)) * 1.3f - 0.65f);
            [loop] for (uint iu = 0u; iu < nU; ++iu)
            {
                float tu = (nU == 1u) ? 0.f : ((float(iu) / float(nU - 1u)) * 1.3f - 0.65f);
                depositToDisoccHash(posW + scaledU * tu + scaledV * tv, geoNorm, tapFlux, scExpC, true);
            }
        }
    }

    // 2. Append GiCausticBeamRecord for SS-LPM screen pyramid reconstruction
    uint slot = 0u;
    gCausticArgs.InterlockedAdd(0u, 1u, slot);
    if (slot >= gCausticCapacity) return;

    GiCausticBeamRecord rec;
    rec.center = posW;
    rec.fluxLum = luminance(flux);
    rec.major = uw;
    rec.planeDist = dot(geoNorm, posW);
    rec.minor = vw;
    rec.flags = 1u;
    rec.normal = geoNorm;
    rec.pad0 = 0u;
    rec.flux = flux;
    rec.pad1 = 0u;
    gCausticBeams[slot] = rec;
}

float3 evalVolumeTransPhoton(uint topMaterialID, float hitT)
{
    if (topMaterialID == InteriorList::kNoMaterial || hitT <= 0.f) return float3(1.f);
    if (gScene.materials.isBasicMaterial(topMaterialID))
    {
        BasicMaterialData md = gScene.materials.getBasicMaterialData(topMaterialID);
        float3 sigmaT = max(float3(0.f), float3(md.volumeAbsorption) + float3(md.volumeScattering));
        if (any(sigmaT > 0.f)) return exp(-sigmaT * hitT);
    }
    return float3(1.f);
}

bool isPhotonSpecularCaster(const ShadingData sd, const BSDFProperties props)
{
    if (props.roughness >= 0.06f) return false;
    if (props.isTransmissive) return true;
    return all(props.diffuseReflectionAlbedo <= 1e-4f) && any(props.specularReflectionAlbedo > 1e-3f);
}

float3 localToWorld(float3 axis, float3 localDir)
{
    float3 t = normalize(cross(axis, abs(axis.x) < 0.99f ? float3(1, 0, 0) : float3(0, 1, 0)));
    float3 b = cross(t, axis);
    return localDir.x * t + localDir.y * b + localDir.z * axis;
}

// ============================================================================
// 6. Main Pilot & Guided Photon RayQuery Kernel
// ============================================================================
[numthreads(64, 1, 1)]
void csTracePhotons(uint3 dtid : SV_DispatchThreadID)
{
    uint photonId = dtid.x;
    uint totalPhotons = (gGuidePhase == 1u) ? gFrame.pilotBudget : gFrame.photonBudget;
    if (photonId >= totalPhotons || totalPhotons == 0u) return;

    uint seedBase = giHash(photonId ^ (gFrame.frameIndex * 0x9e3779b9u) ^ gFrame.randomSeed ^ (gGuidePhase * 0x85ebca6bu));
    TinyUniformSampleGenerator sg = TinyUniformSampleGenerator(uint2(photonId & 0xFFFFu, photonId >> 16u), seedBase);

    float4 visSphere    = gEmitterBounds[0];
    float3 visCenter    = visSphere.xyz;
    float  visRadius    = max(0.5f, visSphere.w);
    float4 casterSphere = gEmitterBounds[1];
    float3 casterCenter = casterSphere.xyz;
    float  casterRadius = casterSphere.w;

    float pAna = (gAllAnalyticCount > 0u) ? gFrame.probAnalytic : 0.f;
    float pEmi = USE_EMISSIVE_LIGHTS ? gFrame.probEmissive : 0.f;
    float pEnv = USE_ENV_LIGHT ? gFrame.probEnv : 0.f;
    float pSum = pAna + pEmi + pEnv;
    if (pSum <= 1e-6f) return;
    pAna /= pSum;
    pEmi /= pSum;
    pEnv /= pSum;

    // Stratified emitter-class selection across photonId
    float uClass = frac((float(photonId) + sampleNext1D(sg)) / float(totalPhotons));

    Ray ray;
    float3 photonFlux = 0.f;
    GiRayBeam beam = {};
    uint guideGroup = 0xFFFFFFFFu;
    uint guideBin   = 0u;

    if (uClass < pAna && gAllAnalyticCount > 0u)
    {
#if USE_ANALYTIC_LIGHTS
        float uLight = (uClass / max(pAna, 1e-6f));
        uint pick = 0u;
        [loop] for (uint i = 0u; i < gAllAnalyticCount; ++i)
        {
            if (uLight >= gAllAnalyticPowerCdf[i] && uLight < gAllAnalyticPowerCdf[i + 1u])
            {
                pick = i;
                break;
            }
        }
        float lightPickProb = max(1e-6f, pAna * (gAllAnalyticPowerCdf[pick + 1u] - gAllAnalyticPowerCdf[pick]));
        LightData ld = gScene.getLight(gAllAnalyticIds[pick]);
        float2 uRaw = sampleNext2D(sg);

        if (ld.type == uint(LightType::Directional))
        {
            float2 disk2 = sample_disk(uRaw) * visRadius;
            float3 tu, tv;
            giMakeTangents(ld.dirW, tu, tv);
            float3 spawnCenter = visCenter - ld.dirW * (gFrame.sceneRadius * 2.f);
            float3 pos = spawnCenter + tu * disk2.x + tv * disk2.y;
            float diskArea = kGiPi * visRadius * visRadius;
            float effPhotons = float(totalPhotons) * lightPickProb;
            photonFlux = ld.intensity * (diskArea / max(effPhotons, 1.f));
            ray = Ray(pos, ld.dirW, 1e-3f, gFrame.sceneRadius * 5.f);
            beam = giEmittedDirectionalBeam(ld.dirW, visRadius, effPhotons);
        }
        else if (ld.type == uint(LightType::Point))
        {
            guideGroup = min(pick, 23u);
            uint2 bin2 = min(uint2(uRaw * 32.f), uint2(31u));
            guideBin = bin2.y * 32u + bin2.x;
            float guideDensity = 1.f;
            float2 uDir = (gGuidePhase == 2u) ? sampleGuided2D(guideGroup, uRaw, guideDensity) : uRaw;

            float3 localDir;
            float dirPdf = 0.f;
            if (ld.openingAngle < kGiPi * 0.5f)
            {
                float cosOpen = cos(ld.openingAngle - ld.penumbraAngle * sampleNext1D(sg));
                localDir = sample_cone(uDir, cosOpen);
                dirPdf = 1.f / max(1e-6f, kGiTwoPi * (1.f - cosOpen));
            }
            else
            {
                localDir = sample_sphere(uDir);
                dirPdf = kGiInv4Pi;
            }
            float3 dirW = localToWorld(ld.dirW, localDir);
            float effPhotons = float(totalPhotons) * lightPickProb;
            float solidAngle = 1.f / max(effPhotons * dirPdf * guideDensity, 1e-6f);
            photonFlux = ld.intensity * solidAngle;
            ray = Ray(ld.posW + dirW * 1e-3f, dirW, 1e-3f, 1e5f);
            beam = giEmittedPointBeam(dirW, solidAngle);
        }
        else
        {
            // Rect / Sphere / Disc / Distant analytic lights
            AnalyticLightSample dummy = {};
            float3 dirW = normalize(localToWorld(ld.dirW, sample_cosine_hemisphere_concentric(uRaw, dummy.pdf)));
            float effPhotons = float(totalPhotons) * lightPickProb;
            photonFlux = ld.intensity * max(ld.surfaceArea, 1.f) * kGiPi / max(effPhotons, 1.f);
            ray = Ray(ld.posW + dirW * 1e-3f, dirW, 1e-3f, 1e5f);
            beam = giEmittedAreaBeam(ld.dirW, dirW, max(ld.surfaceArea, 0.01f) / max(effPhotons, 1.f), kGiPi / max(effPhotons, 1.f));
        }
#endif
    }
    else if (uClass < pAna + pEmi)
    {
#if USE_EMISSIVE_LIGHTS
        if (gScene.lightCollection.isEmpty()) return;
        uint triCount = gScene.lightCollection.triangleCount;
        uint slotIdx = min(uint(sampleNext1D(sg) * float(triCount)), triCount - 1u);
        uint2 packed = gEmissiveSampler._emissivePower.triangleAliasTable[slotIdx];
        float thresh = f16tof32(packed.x >> 16u);
        uint selAbove = ((packed.x & 0xFFFFu) << 8u) | ((packed.y >> 24u) & 0xFFu);
        uint selBelow = packed.y & 0xFFFFFFu;
        uint triIdx = (sampleNext1D(sg) >= thresh) ? selAbove : selBelow;

        float triProb = gScene.lightCollection.fluxData[triIdx].flux * gEmissiveSampler._emissivePower.invWeightsSum;
        if (triProb <= 1e-12f) return;

        EmissiveTriangle tri = gScene.lightCollection.getTriangle(triIdx);
        float3 bary = sample_triangle(sampleNext2D(sg));
        float3 posW = tri.getPosition(bary);
        float3 Le = gScene.materials.evalEmissive(tri.materialID, tri.getTexCoord(bary));
        if (all(Le <= 0.f)) return;

        // Unbiased distance Russian Roulette for emissive lights far outside the visible camera frustum (e.g. Bistro back rooms!)
        float3 relE = posW - visCenter;
        float distVis = length(relE);
        float keepProb = 1.f;
        if (distVis > visRadius * 1.25f)
        {
            float ratio = (visRadius * 1.25f) / distVis;
            keepProb = clamp(ratio * ratio, 0.08f, 1.f);
            if (sampleNext1D(sg) >= keepProb) return;
        }

        // Spatial octant around visCenter gives 8 guided emissive clusters [24..31]
        uint octIdx = (relE.x >= 0.f ? 1u : 0u) | (relE.y >= 0.f ? 2u : 0u) | (relE.z >= 0.f ? 4u : 0u);
        guideGroup = 24u + octIdx;

        float3 basisT, basisB;
        makeLocalBasis(tri.normal, basisT, basisB);

        // Check if visible specular casters subtend a compact cone in front of this emissive triangle
        float3 toCaster = casterCenter - posW;
        float  distCaster = length(toCaster);
        float  cosOpenC = 1.f;
        float3 coneAxis = float3(0, 1, 0);
        bool   useCasterCone = false;
        if (gGuidePhase == 2u && gFrame.enableCaustics != 0u && casterRadius > 1e-3f && distCaster > casterRadius * 1.05f)
        {
            coneAxis = toCaster / distCaster;
            float sinMax = clamp(casterRadius / distCaster, 0.f, 0.98f);
            cosOpenC = sqrt(max(0.f, 1.f - sinMax * sinMax));
            if (cosOpenC > 0.45f && dot(tri.normal, coneAxis) > -sinMax)
                useCasterCone = true;
        }

        float alphaCone = useCasterCone ? 0.28f : 0.f;
        float2 uRaw = sampleNext2D(sg);
        float3 dirW;
        float  pdfDir = 0.f;

        if (useCasterCone && sampleNext1D(sg) < alphaCone)
        {
            float3 cT, cB;
            makeLocalBasis(coneAxis, cT, cB);
            float3 cLocal = sample_cone(uRaw, cosOpenC);
            dirW = normalize(cLocal.x * cT + cLocal.y * cB + cLocal.z * coneAxis);
            if (dot(dirW, tri.normal) <= 1e-5f) return;
        }
        else
        {
            uint2 bin2 = min(uint2(uRaw * 32.f), uint2(31u));
            guideBin = bin2.y * 32u + bin2.x;
            float guideDensity = 1.f;
            float2 uDir = (gGuidePhase == 2u) ? sampleGuided2D(guideGroup, uRaw, guideDensity) : uRaw;
            float cosPdf = 0.f;
            float3 localDir = sampleCosineStandard(uDir, cosPdf);
            if (cosPdf <= 1e-6f) return;
            dirW = normalize(localDir.x * basisT + localDir.y * basisB + localDir.z * tri.normal);
        }

        float cosEmit = dot(dirW, tri.normal);
        if (cosEmit <= 1e-5f) return;
        float3 localCheck = float3(dot(dirW, basisT), dot(dirW, basisB), cosEmit);
        float gDensEval = (gGuidePhase == 2u) ? evalGuidedDensity2D(guideGroup, invertCosineStandard(localCheck)) : 1.f;
        float pdfBase = (cosEmit * kGiInvPi) * gDensEval;
        float pdfCone = (useCasterCone && dot(dirW, coneAxis) >= cosOpenC)
                        ? (1.f / max(kGiTwoPi * (1.f - cosOpenC), 1e-6f))
                        : 0.f;
        pdfDir = (1.f - alphaCone) * pdfBase + alphaCone * pdfCone;
        if (pdfDir <= 1e-9f) return;

        float effPhotons = float(totalPhotons) * pEmi * triProb * keepProb;
        photonFlux = (Le * cosEmit * tri.area) / max(effPhotons * pdfDir, 1e-7f);
        ray = Ray(posW + tri.normal * 1e-4f, dirW, 0.f, 1e5f);
        beam = giEmittedAreaBeam(tri.normal, dirW, tri.area / max(effPhotons, 1.f), 1.f / max(effPhotons * pdfDir, 1.f));
#endif
    }
    else
    {
#if USE_ENV_LIGHT
        EnvMapSample els = {};
        if (!gEnvMapSampler.sample(sampleNext2D(sg), els) || els.pdf <= 1e-9f || all(els.Le <= 0.f)) return;
        float3 inDir = -els.dir;
        float2 disk2 = sample_disk(sampleNext2D(sg)) * visRadius;
        float3 tu, tv;
        giMakeTangents(inDir, tu, tv);
        float3 spawnCenter = visCenter + els.dir * (gFrame.sceneRadius * 2.2f);
        float3 pos = spawnCenter + tu * disk2.x + tv * disk2.y;
        float diskArea = kGiPi * visRadius * visRadius;
        float effPhotons = float(totalPhotons) * pEnv;
        photonFlux = (els.Le / els.pdf) * (diskArea / max(effPhotons, 1.f));
        ray = Ray(pos, inDir, 1e-3f, gFrame.sceneRadius * 5.f);
        beam = giEmittedDirectionalBeam(inDir, visRadius, effPhotons);
#endif
    }

    if (!all(isfinite(photonFlux)) || all(photonFlux <= 0.f)) return;

    float3 thp = float3(1.f);
    InteriorList interiorList = {};
    bool wasSpecular = false;
    bool hadDiffuseBounce = false;
    bool hitActiveCaster = false;
    float lastSpecDist = 0.f;

    uint maxSteps = (gGuidePhase == 1u) ? 4u : gFrame.maxBounces;
    [loop] for (uint bounce = 0u; bounce < maxSteps; ++bounce)
    {
        float hitT = 0.f;
        HitInfo hit = traceSceneRay<1>(ray, hitT, RAY_FLAG_NONE, 0xffu, false);
        if (!hit.isValid() || hit.getType() != HitType::Triangle) break;

        thp *= evalVolumeTransPhoton(interiorList.getTopMaterialID(), hitT);
        if (all(thp <= 1e-5f) || !all(isfinite(thp))) break;

        TriangleHit triHit = hit.getTriangleHit();
        VertexData v = gScene.getVertexData(triHit);
        uint matID = gScene.getMaterialID(triHit.instanceID);
        ShadingData sd = gScene.materials.prepareShadingData(v, matID, -ray.dir);

        uint nestedPriority = sd.mtl.getNestedPriority();
        if (!interiorList.isTrueIntersection(nestedPriority))
        {
            interiorList.handleIntersection(matID, nestedPriority, sd.frontFacing);
            ray = Ray(sd.computeRayOrigin(false), ray.dir, 0.f, 1e5f);
            continue;
        }

        sd.IoR = computeOutsideIoR(interiorList, matID, sd.frontFacing);
        let mi = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), (uint)MaterialInstanceHints::AdjustShadingNormal);
        let props = mi.getProperties(sd);
        float3 geoN = sd.getOrientedFaceNormal();

        if (beam.active)
            giIntersectBeam(beam, ray.dir, hitT, geoN);
        if (wasSpecular)
            lastSpecDist += hitT;

        bool isSpecCaster = isPhotonSpecularCaster(sd, props);
        if (isSpecCaster)
        {
            uint instIdx = triHit.instanceID.index & 4095u;
            if (((gActiveCasterMask[instIdx >> 5u] >> (instIdx & 31u)) & 1u) != 0u)
                hitActiveCaster = true;
        }

        // Pilot phase: record whether this emitter direction reached visible frustum or an active specular caster!
        if (gGuidePhase == 1u && !isSpecCaster)
        {
            if (guideGroup < kMaxGuidedGroups)
            {
                float4 clipP = mul(gFrame.viewProj, float4(v.posW, 1.f));
                bool inFrustum = clipP.w > 1e-4f &&
                                 abs(clipP.x) <= 1.12f * clipP.w &&
                                 abs(clipP.y) <= 1.12f * clipP.w &&
                                 clipP.z >= -0.05f * clipP.w && clipP.z <= 1.05f * clipP.w;
                if (inFrustum || hitActiveCaster)
                {
                    uint reward = (inFrustum && hitActiveCaster) ? 32u : (hitActiveCaster ? 12u : 2u);
                    InterlockedAdd(gGuideHist[guideGroup * kGuideBinsPerLight + guideBin], reward);
                }
            }
            break;
        }

        // Main phase: Deposit pure L-S+-D Caustics (!hadDiffuseBounce && wasSpecular) or Multi-Bounce Indirect GI (all bounce >= 1 diffuse/post-diffuse paths!)
        if (gGuidePhase == 2u && !isSpecCaster)
        {
            float3 arrivalFlux = photonFlux * thp;
            if (!hadDiffuseBounce && wasSpecular)
            {
                if (gFrame.enableCaustics != 0u)
                    depositCausticPhoton(v.posW, geoN, arrivalFlux, beam, lastSpecDist);
            }
            else if (bounce >= 1u)
            {
                if (gFrame.enableGlobalGI != 0u)
                    depositIndirectGI(v.posW, geoN, arrivalFlux, -ray.dir);
            }
            hadDiffuseBounce = true;
            wasSpecular = false;
            beam.active = false;
            lastSpecDist = 0.f;
        }

        // Scatter photon via native BSDF + importance adjoint transport correction
        // Note: Falcor sets bs.pdf = 0.f for Dirac Delta lobes (DeltaReflection / DeltaTransmission)!
        BSDFSample bs = {};
        if (!mi.sample(sd, sg, bs, true) || (!bs.isLobe(LobeType::Delta) && bs.pdf <= 0.f) || all(bs.weight <= 0.f)) break;

        bool isTrans = bs.isLobe(LobeType::Transmission);
        float iorIn = float(sd.mtl.getIoR());
        float eta = sd.frontFacing ? (sd.IoR / max(iorIn, 1e-4f)) : (iorIn / max(sd.IoR, 1e-4f));

        // Convert StandardMaterial radiance transmission weight to photon importance weight (divide by eta^2)
        float3 stepWeight = bs.weight;
        if (isTrans && (bs.isLobe(LobeType::SpecularTransmission) || bs.isLobe(LobeType::DeltaTransmission)) &&
            sd.mtl.getMaterialType() == MaterialType::Standard && !sd.mtl.isThinSurface())
        {
            stepWeight /= max(eta * eta, 1e-4f);
        }

        // Veach shading-normal adjoint symmetry factor (gently bounded at extreme grazing angles)
        float3 ns = normalize(props.guideNormal);
        float numAdj = abs(dot(sd.V, ns) * dot(bs.wo, sd.faceN));
        float denAdj = abs(dot(sd.V, sd.faceN) * dot(bs.wo, ns));
        if (denAdj > 1e-4f)
            stepWeight *= clamp(numAdj / denAdj, 0.1f, 6.f);

        if (isSpecCaster)
        {
            wasSpecular = true;
            scatterPhotonBeam(beam, triHit, matID, ns, ray.dir, bs.wo, isTrans ? eta : 1.f, isTrans);
        }

        thp *= stepWeight;
        if (!all(isfinite(thp)) || all(thp <= 1e-5f)) break;

        if (isTrans && !sd.mtl.isThinSurface())
            interiorList.handleIntersection(matID, nestedPriority, sd.frontFacing);

        // Russian roulette after bounce >= 2
        if (bounce >= 2u && gGuidePhase == 2u)
        {
            float contProb = clamp(max(thp.x, max(thp.y, thp.z)), 0.1f, 0.95f);
            if (sampleNext1D(sg) >= contProb) break;
            thp /= contProb;
        }

        ray = Ray(sd.computeRayOrigin(!isTrans), bs.wo, 0.f, 1e5f);
    }
}
#endif // GAME_GI_NEED_SCENE
