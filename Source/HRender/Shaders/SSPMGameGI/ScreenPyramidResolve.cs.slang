// Pure Screen-Space Game GI:
// 1. csPrepareCausticDispatch : Indirect dispatch args for SS-LPM caustic pilot & beam scatter
// 2. csCountCausticPilot      : 1/8th beam pilot moments on 2x2 tiles
// 3. csSmoothCausticPilot     : Compound-Poisson 3x3 pilot variance filter
// 4. csScatterCausticBeams    : Anisotropic Chebyshev line-to-pyramid splatting into L0..L6
// 5. csSmoothCausticCoarse    : Bilateral 3x3 B-spline irradiance normalization on L1..L6
// 6. csSmoothGiCoarse         : Bilateral 3x3 B-spline irradiance + SH1 incident direction normalization on L2..L7
// 7. csResolveScreenLighting  : Full-res SH1 Normal-Mapped Diffuse + GGX Glossy Indirect GI + Caustics + Disocclusion Micro-Hash

#include "Utils/Math/MathConstants.slangh"
import Rendering.Materials.IsotropicGGX;
import Utils.Color.ColorHelpers;

#include "GameGICommon.slangh"

cbuffer PerFrameCB
{
    GameGIFrameCB gFrame;
};

cbuffer ResolveLevelCB
{
    uint gCurrentLevel;
    uint gPad0;
    uint gPad1;
    uint gPad2;
};

StructuredBuffer<uint2>   gPyrMeta;
StructuredBuffer<float>   gPyrArea;

StructuredBuffer<GiCausticBeamRecord> gCausticBeams;
RWByteAddressBuffer       gCausticArgs;         // [0]: count, [4]: hasColoredFlux
RWByteAddressBuffer       gCausticIndirectArgs; // [0..11]: full scatter, [16..27]: pilot

RWByteAddressBuffer       gCausticMonoFlux;
RWByteAddressBuffer       gCausticRgbFlux;
RWByteAddressBuffer       gCausticPilotMoments;
RWTexture2D<float4>       gCausticPilotSmoothOut;
Texture2D<float4>         gCausticPilotSmooth;
SamplerState              gLinearSampler;

RWStructuredBuffer<float4> gCausticCoarseIrrad; // indexed by (cellIdx - pyrOffsets0.y)

ByteAddressBuffer          gGiFluxSH1;          // 24B/cell across L2..L7
RWStructuredBuffer<float4> gGiCoarseIrrad;      // totalGiCells: .rgb = irradiance, .a = valid
RWStructuredBuffer<float4> gGiCoarseSH1;        // totalGiCells: .xyz = mean unit wi * kappa, .w = kappa

// Disocclusion Micro-Hash
StructuredBuffer<uint2>   gDisoccKeys;
ByteAddressBuffer         gDisoccFlux;

// Terminal & Reflection G-Buffers
Texture2D<float4>         gTermPosW;
Texture2D<float4>         gTermViewDir;
Texture2D<float4>         gTermNormRough;
Texture2D<float4>         gTermGeoNormArea;
Texture2D<float4>         gTermSpecAlbedo;
Texture2D<float4>         gDirectOut;           // .rgb = direct, .a = GTAO

Texture2D<float4>         gReflPosW;
Texture2D<float4>         gReflViewDir;
Texture2D<float4>         gReflGeoNorm;

// Demodulated outputs for Dual-Speed Temporal Filter
RWTexture2D<float4>       gIndirectDiffOut;     // .rgb = demodulated diffuse indirect irradiance (with normal-map & GTAO)
RWTexture2D<float4>       gIndirectSpecOut;     // .rgb = indirect glossy radiance
RWTexture2D<float4>       gCausticIrradOut;     // .rgb = demodulated caustic irradiance
RWTexture2D<float4>       gReflIndirectCausticOut; // .rgb = reflected indirect + caustic irradiance

[numthreads(1, 1, 1)]
void csPrepareCausticDispatch()
{
    uint count = min(gCausticArgs.Load(0u), gFrame.photonBudget * 2u);
    uint groups = (count + 63u) / 64u;
    uint pilotGroups = (((count + 7u) / 8u) + 63u) / 64u;
    gCausticIndirectArgs.Store3(0u, uint3(min(groups, 4096u), (groups + 4095u) / 4096u, 1u));
    gCausticIndirectArgs.Store3(16u, uint3(min(pilotGroups, 4096u), (pilotGroups + 4095u) / 4096u, 1u));
}

[numthreads(64, 1, 1)]
void csCountCausticPilot(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint id = ((group.y * 4096u + group.x) * 64u + lane) * 8u;
    uint count = min(gCausticArgs.Load(0u), gFrame.photonBudget * 2u);
    if (id >= count) return;

    GiCausticBeamRecord beam = gCausticBeams[id];
    float3 relC = beam.center - gFrame.cameraPos;
    if (dot(-relC, beam.normal) <= 0.f) return;

    float4 clip = mul(gFrame.viewProj, float4(beam.center, 1.f));
    if (clip.w <= 1e-4f) return;
    float invW = 1.f / clip.w;
    float z = clip.z * invW;
    if (z <= 0.f || z >= 1.f) return;
    float2 film = (clip.xy * invW * float2(0.5f, -0.5f) + 0.5f) * float2(gFrame.screenDim);
    if (any(film < 0.f) || any(film >= float2(gFrame.screenDim))) return;

    uint2 pix = min(uint2(film), gFrame.screenDim - 1u);
    float dist = length(relC);
    float cosTh = max(0.12f, abs(dot(relC, beam.normal)) / max(dist, 1e-6f));
    float tapTol = 2.2f * dist * gFrame.pixelWorldScale / cosTh + 2e-4f * max(gFrame.sceneRadius, 1.f);
    if (!giPointMatchesCell(gFrame, relC, beam.normal, tapTol, pix, gPyrMeta[pix.y * gFrame.screenDim.x + pix.x], 0u))
        return;

    float pwr = max(beam.flux.x, max(beam.flux.y, beam.flux.z));
    if (!(pwr > 0.f) || !isfinite(pwr)) return;

    uint2 tile = min(pix >> 1u, gFrame.pilotDim - 1u);
    uint fold = ((id * 0x7feb352du) >> 16u) & 1u;
    uint addr = (tile.y * gFrame.pilotDim.x + tile.x) * 16u + fold * 8u;
    giAtomicAddF32(gCausticPilotMoments, addr, pwr);
    giAtomicAddF32(gCausticPilotMoments, addr + 4u, pwr * pwr);
}

[numthreads(8, 8, 1)]
void csSmoothCausticPilot(uint3 dtid : SV_DispatchThreadID)
{
    if (any(dtid.xy >= gFrame.pilotDim)) return;
    static const float kw[3] = { 0.20f, 0.60f, 0.20f };
    float4 sumM = 0.f;
    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            int2 q = clamp(int2(dtid.xy) + int2(dx, dy), int2(0), int2(gFrame.pilotDim) - 1);
            uint addr = (uint(q.y) * gFrame.pilotDim.x + uint(q.x)) * 16u;
            float w = kw[dx + 1] * kw[dy + 1];
            float4 raw = asfloat(gCausticPilotMoments.Load4(addr));
            sumM += float4(w * raw.x, (w * w) * raw.y, w * raw.z, (w * w) * raw.w);
        }
    }
    gCausticPilotSmoothOut[dtid.xy] = sumM;
}

void depositCausticPyrLevel(uint l, float2 filmPos, float3 relPtW, float3 normW, float tapTol, float3 flx, bool isMono)
{
    if (all(flx <= 0.f) || l >= kGiCausticLevels) return;
    uint2 dim = giPyrDim(gFrame, l);
    uint off = giPyrOffset(gFrame, l);
    float s = float(1u << l);
    float2 g = filmPos / s - 0.5f;
    int2 base = int2(floor(g));
    float2 f = g - float2(base);

    float cw[4] = { 0.f, 0.f, 0.f, 0.f };
    uint cIdx[4] = { 0u, 0u, 0u, 0u };
    float rawSum = 0.f;

    if (base.x >= 0 && base.y >= 0 && base.x + 1 < int(dim.x) && base.y + 1 < int(dim.y))
    {
        uint idx0 = off + uint(base.y) * dim.x + uint(base.x);
        uint2 key0 = gPyrMeta[idx0];
        if ((key0.x & kGiKeyHomogQuadBit) != 0u)
        {
            if (!giPointMatchesCell(gFrame, relPtW, normW, tapTol, uint2(base), key0, l)) return;
            [unroll] for (uint k = 0u; k < 4u; ++k)
            {
                float w = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
                cw[k] = (w > 0.025f) ? w : 0.f;
                cIdx[k] = idx0 + ((k & 2u) ? dim.x : 0u) + (k & 1u);
                rawSum += cw[k];
            }
            if (rawSum <= 1e-5f) return;
            float invWh = 1.f / rawSum;
            if (isMono)
            {
                [unroll] for (uint k = 0u; k < 4u; ++k)
                    if (cw[k] > 0.f) giAtomicAddF32(gCausticMonoFlux, cIdx[k] * 4u, flx.x * (cw[k] * invWh));
            }
            else
            {
                [unroll] for (uint k = 0u; k < 4u; ++k)
                {
                    if (cw[k] <= 0.f) continue;
                    float3 c = flx * (cw[k] * invWh);
                    uint addr = cIdx[k] * 12u;
                    giAtomicAddF32(gCausticRgbFlux, addr + 0u, c.x);
                    giAtomicAddF32(gCausticRgbFlux, addr + 4u, c.y);
                    giAtomicAddF32(gCausticRgbFlux, addr + 8u, c.z);
                }
            }
            return;
        }
    }

    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        int2 q = base + int2(int(k & 1u), int(k >> 1u));
        if (any(q < 0) || any(q >= int2(dim))) continue;
        float w = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
        if (w <= 0.025f) continue;
        uint idx = off + uint(q.y) * dim.x + uint(q.x);
        if (giPointMatchesCell(gFrame, relPtW, normW, tapTol, uint2(q), gPyrMeta[idx], l))
        {
            cw[k] = w;
            cIdx[k] = idx;
            rawSum += w;
        }
    }
    if (rawSum <= 1e-5f) return;
    float invW = 1.f / max(rawSum, 0.35f);
    if (isMono)
    {
        [unroll] for (uint k = 0u; k < 4u; ++k)
            if (cw[k] > 0.f) giAtomicAddF32(gCausticMonoFlux, cIdx[k] * 4u, flx.x * (cw[k] * invW));
    }
    else
    {
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            if (cw[k] <= 0.f) continue;
            float3 c = flx * (cw[k] * invW);
            uint addr = cIdx[k] * 12u;
            giAtomicAddF32(gCausticRgbFlux, addr + 0u, c.x);
            giAtomicAddF32(gCausticRgbFlux, addr + 4u, c.y);
            giAtomicAddF32(gCausticRgbFlux, addr + 8u, c.z);
        }
    }
}

[numthreads(64, 1, 1)]
void csScatterCausticBeams(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint id = (group.y * 4096u + group.x) * 64u + lane;
    uint count = min(gCausticArgs.Load(0u), gFrame.photonBudget * 2u);
    if (id >= count) return;

    GiCausticBeamRecord beam = gCausticBeams[id];
    if (!all(isfinite(beam.flux)) || all(beam.flux <= 0.f)) return;

    float maxCh = max(beam.flux.x, max(beam.flux.y, beam.flux.z));
    bool isMono = (abs(beam.flux.x - beam.flux.y) + abs(beam.flux.x - beam.flux.z)) <= 1e-5f * maxCh;
    if (WaveActiveAnyTrue(!isMono) && WaveIsFirstLane())
        gCausticArgs.Store(4u, 1u);

    float3 relC = beam.center - gFrame.cameraPos;
    if (dot(-relC, beam.normal) <= 0.f) return;

    float4 clip = mul(gFrame.viewProj, float4(beam.center, 1.f));
    if (clip.w <= 1e-4f || !all(isfinite(clip))) return;
    float invW = 1.f / clip.w;
    float zc = clip.z * invW;
    if (zc <= -0.05f || zc >= 1.05f) return;

    float2 filmScale = float2(0.5f, -0.5f) * float2(gFrame.screenDim);
    float2 filmC = (clip.xy * invW * float2(0.5f, -0.5f) + 0.5f) * float2(gFrame.screenDim);

    float3 uw = beam.major * gFrame.causticBeamScale;
    float3 vw = beam.minor * gFrame.causticBeamScale;
    float4 cu = mul(gFrame.viewProj, float4(uw, 0.f));
    float4 cv = mul(gFrame.viewProj, float4(vw, 0.f));
    float2 pu = (cu.xy - clip.xy * (cu.w * invW)) * invW * filmScale;
    float2 pv = (cv.xy - clip.xy * (cv.w * invW)) * invW * filmScale;
    if (!all(isfinite(pu)) || !all(isfinite(pv))) return;

    float maxExt = length(pu) + length(pv) + 8.f;
    if (filmC.x + maxExt < 0.f || filmC.x - maxExt >= float(gFrame.screenDim.x) ||
        filmC.y + maxExt < 0.f || filmC.y - maxExt >= float(gFrame.screenDim.y))
        return;

    float xx = pu.x * pu.x + pv.x * pv.x;
    float yy = pu.y * pu.y + pv.y * pv.y;
    float xy = pu.x * pu.y + pv.x * pv.y;
    float gap = length(float2(xx - yy, 2.f * xy));
    float l1 = 0.5f * (xx + yy + gap);
    float det = abs(pu.x * pv.y - pu.y * pv.x);
    float semiA = min(sqrt(max(l1, 1e-12f)), 160.f);
    float semiB = min(det / max(semiA, 1e-6f), 160.f);

    float pilotFloor = 0.55f;
    if (all(filmC >= 0.f) && all(filmC < float2(gFrame.screenDim)))
    {
        float2 pilotUV = filmC / (float2(gFrame.pilotDim) * 2.f);
        float4 pm = gCausticPilotSmooth.SampleLevel(gLinearSampler, pilotUV, 0.f);
        float meanP = pm.x + pm.z;
        float varP = pm.y + pm.w;
        float nEff = (varP > 1e-20f) ? ((meanP * meanP) / varP) : 0.f;
        float crossDiff = abs(pm.x - pm.z) / max(meanP, 1e-12f);
        pilotFloor = lerp(0.55f, 2.6f, saturate(1.f - nEff / 4.2f) * smoothstep(0.20f, 0.70f, crossDiff));
        if (semiB < 1.35f && semiA > 2.2f * max(semiB, 0.25f))
            pilotFloor = min(pilotFloor, 0.72f);
    }

    float sa = length(float2(semiA, pilotFloor));
    float sb = length(float2(semiB, pilotFloor));
    float lineFrac = sqrt(max(0.f, 1.f - (sb * sb) / (sa * sa)));
    uint nTaps = clamp(uint(ceil(2.f * sa * lineFrac / (1.50f * sb))), 1u, kGiMaxLineTaps);
    float bEff = max(sb, 0.85f * (2.f * sa * lineFrac) / float(nTaps + 1u));
    float tapVar = bEff * bEff;

    uint hi = kGiCausticLevels - 1u;
    [unroll] for (uint l = 1u; l < kGiCausticLevels; ++l)
    {
        if (tapVar <= giScaleVariance(l)) { hi = l; break; }
    }
    uint lo = hi - 1u;
    float varLo = giScaleVariance(lo);
    float varHi = giScaleVariance(hi);
    float wHi = smoothstep(0.14f, 0.86f, saturate((tapVar - varLo) / max(varHi - varLo, 1e-6f)));
    float wLo = 1.f - wHi;

    float distC = length(relC);
    float cosC = max(0.12f, abs(dot(relC, beam.normal)) / max(distC, 1e-6f));
    float tapTol = 2.2f * distC * gFrame.pixelWorldScale / cosC + 2e-4f * max(gFrame.sceneRadius, 1.f);

    if (nTaps == 1u)
    {
        if (wLo > 0.f) depositCausticPyrLevel(lo, filmC, relC, beam.normal, tapTol, beam.flux * wLo, isMono);
        if (wHi > 0.f) depositCausticPyrLevel(hi, filmC, relC, beam.normal, tapTol, beam.flux * wHi, isMono);
        return;
    }

    float alpha = 0.5f * atan2(2.f * dot(pu, pv), dot(pu, pu) - dot(pv, pv));
    float sAng, cAng;
    sincos(alpha, sAng, cAng);
    float3 step3D = (cAng * uw + sAng * vw) * lineFrac;
    float invChebNorm = (nTaps >= 3u) ? (8.f / (3.f * float(nTaps + 1u))) : 1.f;

    [loop] for (uint j = 1u; j <= nTaps; ++j)
    {
        float tj = 0.f, wj = 1.f;
        if (nTaps == 2u) { tj = (j == 1u) ? -0.40824829f : 0.40824829f; wj = 0.5f; }
        else
        {
            float theta = kGiPi * float(j) / float(nTaps + 1u);
            float st, ct; sincos(theta, st, ct);
            tj = ct;
            float st2 = st * st;
            wj = st2 * st2 * invChebNorm;
        }
        float3 relT = relC + step3D * tj;
        float4 clipT = mul(gFrame.viewProj, float4(gFrame.cameraPos + relT, 1.f));
        if (clipT.w <= 1e-4f) continue;
        float invWT = 1.f / clipT.w;
        float zT = clipT.z * invWT;
        if (zT <= 0.f || zT >= 1.f) continue;
        float2 filmT = (clipT.xy * invWT * float2(0.5f, -0.5f) + 0.5f) * float2(gFrame.screenDim);
        if (any(filmT < -float(1u << hi)) || any(filmT >= float2(gFrame.screenDim) + float(1u << hi))) continue;

        float3 tapFlx = beam.flux * wj;
        if (wLo > 0.f) depositCausticPyrLevel(lo, filmT, relT, beam.normal, tapTol, tapFlx * wLo, isMono);
        if (wHi > 0.f) depositCausticPyrLevel(hi, filmT, relT, beam.normal, tapTol, tapFlx * wHi, isMono);
    }
}

[numthreads(8, 8, 1)]
void csSmoothCausticCoarse(uint3 dtid : SV_DispatchThreadID)
{
    uint l = gCurrentLevel;
    uint2 dim = giPyrDim(gFrame, l);
    if (any(dtid.xy >= dim)) return;

    uint off = giPyrOffset(gFrame, l);
    uint cIdx = off + dtid.y * dim.x + dtid.x;
    uint coarseIdx = cIdx - gFrame.pyrOffsets0.y;

    float3 cNorm; float cH;
    if (!giUnpackSurfaceKey(gPyrMeta[cIdx], cNorm, cH))
    {
        gCausticCoarseIrrad[coarseIdx] = 0.f;
        return;
    }

    float3 cRel = giReconstructRelPos(gFrame, dtid.xy, l, cNorm, cH);
    float cTol = giCellTol(gFrame, cRel, cNorm, l) * 1.4f;
    bool hasColor = gCausticArgs.Load(4u) != 0u;

    static const float kw[3] = { 0.25f, 0.50f, 0.25f };
    float3 sumFlux = 0.f;
    float sumArea = 0.f;

    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            int2 q = int2(dtid.xy) + int2(dx, dy);
            if (any(q < 0) || any(q >= int2(dim))) continue;
            uint qIdx = off + uint(q.y) * dim.x + uint(q.x);
            float3 qNorm; float qH;
            if (!giUnpackSurfaceKey(gPyrMeta[qIdx], qNorm, qH)) continue;
            float qArea = gPyrArea[qIdx];
            if (!(qArea > 0.f)) continue;
            float3 qRel = giReconstructRelPos(gFrame, uint2(q), l, qNorm, qH);
            float qTol = giCellTol(gFrame, qRel, qNorm, l) * 1.4f;
            if (!giCellsCoplanar(cRel, cNorm, cTol, qRel, qNorm, qTol)) continue;

            float w = kw[dx + 1] * kw[dy + 1];
            float3 flx = asfloat(gCausticMonoFlux.Load(qIdx * 4u)).xxx;
            if (hasColor) flx += asfloat(gCausticRgbFlux.Load3(qIdx * 12u));
            sumFlux += w * flx;
            sumArea += w * qArea;
        }
    }

    float distC = length(cRel);
    float cosC  = max(0.12f, abs(dot(cRel, cNorm)) / max(distC, 1e-6f));
    float spanC = distC * gFrame.pixelWorldScale * float(1u << l);
    float idealAreaC = (spanC * spanC) / cosC;

    gCausticCoarseIrrad[coarseIdx] = (sumArea > 1e-16f) ? float4(sumFlux / max(sumArea, 0.25f * idealAreaC), 1.f) : float4(0.f);
}

[numthreads(8, 8, 1)]
void csSmoothGiCoarse(uint3 dtid : SV_DispatchThreadID)
{
    uint l = gCurrentLevel;
    uint2 dim = giPyrDim(gFrame, l);
    if (any(dtid.xy >= dim)) return;

    uint metaOff = giPyrOffset(gFrame, l);
    uint giOff   = giCompactOffset(gFrame, l);
    uint cellLocal = dtid.y * dim.x + dtid.x;
    uint giIdx = giOff + cellLocal;

    float3 cNorm; float cH;
    if (!giUnpackSurfaceKey(gPyrMeta[metaOff + cellLocal], cNorm, cH))
    {
        gGiCoarseIrrad[giIdx] = 0.f;
        gGiCoarseSH1[giIdx] = 0.f;
        return;
    }

    float3 cRel = giReconstructRelPos(gFrame, dtid.xy, l, cNorm, cH);
    float distC = length(cRel);
    float cosC  = max(0.12f, abs(dot(cRel, cNorm)) / max(distC, 1e-6f));
    float spanC = distC * gFrame.pixelWorldScale * float(1u << l);
    float idealCellArea = (spanC * spanC) / cosC;
    float cTol = giCellTol(gFrame, cRel, cNorm, l) * 1.8f;

    // 5x5 B-spline kernel [1, 4, 6, 4, 1]/16 eliminates coarse block artifacts at < 0.08 ms cost!
    static const float kw5[5] = { 0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f };
    float3 sumFlux = 0.f;
    float3 sumDir  = 0.f;
    float  sumArea = 0.f;

    [unroll] for (int dy = -2; dy <= 2; ++dy)
    {
        [unroll] for (int dx = -2; dx <= 2; ++dx)
        {
            int2 q = int2(dtid.xy) + int2(dx, dy);
            if (any(q < 0) || any(q >= int2(dim))) continue;
            uint qLocal = uint(q.y) * dim.x + uint(q.x);
            float3 qNorm; float qH;
            if (!giUnpackSurfaceKey(gPyrMeta[metaOff + qLocal], qNorm, qH)) continue;
            float qArea = gPyrArea[metaOff + qLocal];
            if (!(qArea > 0.f)) continue;
            float3 qRel = giReconstructRelPos(gFrame, uint2(q), l, qNorm, qH);
            float qTol = giCellTol(gFrame, qRel, qNorm, l) * 1.8f;
            if (!giCellsCoplanar(cRel, cNorm, cTol, qRel, qNorm, qTol)) continue;

            float w = kw5[dx + 2] * kw5[dy + 2];
            uint addr = (giOff + qLocal) * 24u;
            uint4 raw0 = gGiFluxSH1.Load4(addr);
            uint2 raw1 = gGiFluxSH1.Load2(addr + 16u);
            sumFlux += w * asfloat(raw0.xyz);
            sumDir  += w * float3(asfloat(raw0.w), asfloat(raw1.x), asfloat(raw1.y));
            sumArea += w * qArea;
        }
    }

    if (sumArea > 1e-16f)
    {
        float denomArea = max(sumArea, 0.30f * idealCellArea);
        float3 irrad = sumFlux / denomArea;
        float lumF = max(luminance(sumFlux), 1e-6f);
        float3 avgWi = sumDir / lumF;
        float kappa = saturate(length(avgWi));
        float3 unitWi = kappa > 1e-4f ? (avgWi / kappa) : cNorm;
        gGiCoarseIrrad[giIdx] = float4(irrad, 1.f);
        gGiCoarseSH1[giIdx]   = float4(unitWi * kappa, kappa);
    }
    else
    {
        gGiCoarseIrrad[giIdx] = 0.f;
        gGiCoarseSH1[giIdx]   = 0.f;
    }
}

// ============================================================================
// 7. Full-Resolution Screen Pyramid + Disocclusion Micro-Hash Resolve
// ============================================================================
float3 lookupDisoccCellFlux(uint2 key)
{
    uint baseSlot = giDisoccHashSlot(key);
    [loop] for (uint p = 0u; p < kDisoccMaxProbe; ++p)
    {
        uint slot = (baseSlot + p) & kDisoccMask;
        uint2 existing = gDisoccKeys[slot];
        if (existing.y == 0u) break;
        if (existing.x == key.x && existing.y == key.y)
            return asfloat(gDisoccFlux.Load3(slot * 12u));
    }
    return 0.f;
}

float3 sampleDisoccIrradiance(float3 posW, float3 geoNorm, float fpWidth, bool isCaustic)
{
    float3 relScene = posW - gFrame.sceneCenter;
    int scExp = isCaustic ? giDisoccCausticScaleExp(gFrame) : giDisoccGiScaleExp(gFrame);
    float cellSize = giScaleExpToSize(scExp);
    float2 uvGrid; int szMain; int szAdj; uint axisId; float cellArea;
    giDisoccProject(relScene, geoNorm, cellSize, uvGrid, szMain, szAdj, axisId, cellArea);
    bool frontSign = (axisId == 1u) ? (geoNorm.y >= 0.f) : ((axisId == 0u) ? (geoNorm.x >= 0.f) : (geoNorm.z >= 0.f));

    float2 g = uvGrid - 0.5f;
    int2 baseUv = int2(floor(g));
    float2 f = g - float2(baseUv);

    float3 sumFlux = 0.f;
    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        int2 qUv = baseUv + int2(int(k & 1u), int(k >> 1u));
        float w = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
        float3 flx = lookupDisoccCellFlux(giPackDisoccKey2D(qUv, szMain, axisId, frontSign, scExp, isCaustic)) +
                     lookupDisoccCellFlux(giPackDisoccKey2D(qUv, szAdj,  axisId, frontSign, scExp, isCaustic));
        sumFlux += w * flx;
    }
    return sumFlux / max(cellArea, 1e-8f);
}

void samplePrimaryScreenPyramid(
    bool   isPrimaryHit,
    uint2  primaryPx,
    bool   hasAnyCaustics,
    float3 posW,
    float3 geoNorm,
    out float trust,
    out float3 giIrrad,
    out float3 giWeightedWi,
    out float3 causticIrrad)
{
    trust = 0.f;
    giIrrad = 0.f;
    giWeightedWi = 0.f;
    causticIrrad = 0.f;

    float3 relT = posW - gFrame.cameraPos;
    float distT = length(relT);
    float cosPin = dot(-relT, geoNorm) / max(distT, 1e-6f);
    float tapTol = 2.2f * distT * gFrame.pixelWorldScale / max(0.12f, abs(cosPin)) + 2e-4f * max(gFrame.sceneRadius, 1.f);

    float2 filmPos;
    if (isPrimaryHit)
    {
        // Primary hit is directly visible at primaryPx: zero silhouette rejection, zero 12-tap ring search!
        filmPos = float2(primaryPx) + 0.5f;
        trust = 1.f;
        if (hasAnyCaustics)
        {
            uint idx = primaryPx.y * gFrame.screenDim.x + primaryPx.x;
            float area = gPyrArea[idx];
            if (area > 1e-16f)
            {
                bool hasColor = gCausticArgs.Load(4u) != 0u;
                float3 flx = asfloat(gCausticMonoFlux.Load(idx * 4u)).xxx;
                if (hasColor) flx += asfloat(gCausticRgbFlux.Load3(idx * 12u));
                causticIrrad += flx / area;
            }
        }
    }
    else
    {
        if (cosPin <= 0.10f) return;
        float4 clip = mul(gFrame.viewProj, float4(posW, 1.f));
        if (clip.w <= 1e-4f || !all(isfinite(clip))) return;
        float invW = 1.f / clip.w;
        float zc = clip.z * invW;
        if (zc <= 0.f || zc >= 1.f) return;
        filmPos = (clip.xy * invW * float2(0.5f, -0.5f) + 0.5f) * float2(gFrame.screenDim);
        if (any(filmPos < 0.5f) || any(filmPos >= float2(gFrame.screenDim) - 0.5f)) return;

        int2 base0 = int2(floor(filmPos - 0.5f));
        float2 f0 = (filmPos - 0.5f) - float2(base0);
        bool allMatch0 = true;
        bool hasColor = hasAnyCaustics && (gCausticArgs.Load(4u) != 0u);
        float3 l0Caustic = 0.f;
        float  l0W = 0.f;

        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            int2 q = clamp(base0 + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gFrame.screenDim) - 1);
            uint idx = uint(q.y) * gFrame.screenDim.x + uint(q.x);
            if (!giPointMatchesCell(gFrame, relT, geoNorm, tapTol * 1.6f, uint2(q), gPyrMeta[idx], 0u))
            {
                allMatch0 = false;
            }
            else if (hasAnyCaustics)
            {
                float area = gPyrArea[idx];
                if (area > 1e-16f)
                {
                    float w = ((k & 1u) ? f0.x : (1.f - f0.x)) * ((k & 2u) ? f0.y : (1.f - f0.y));
                    float3 flx = asfloat(gCausticMonoFlux.Load(idx * 4u)).xxx;
                    if (hasColor) flx += asfloat(gCausticRgbFlux.Load3(idx * 12u));
                    l0Caustic += w * (flx / area);
                    l0W += w;
                }
            }
        }
        if (!allMatch0) return;
        if (l0W > 1e-5f) causticIrrad += l0Caustic / l0W;

        static const int2 kDirs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        static const int kSteps[3] = { 2, 5, 8 };
        static const float kScores[3] = { 0.25f, 0.55f, 0.85f };
        float ringScore = 1.f;
        [unroll] for (uint d = 0u; d < 4u; ++d)
        {
            [unroll] for (uint r = 0u; r < 3u; ++r)
            {
                int2 qr = clamp(int2(filmPos) + kDirs[d] * kSteps[r], int2(0), int2(gFrame.screenDim) - 1);
                uint2 keyR = gPyrMeta[uint(qr.y) * gFrame.screenDim.x + uint(qr.x)];
                float3 rNorm; float rH;
                if (giUnpackSurfaceKey(keyR, rNorm, rH) &&
                    !giPointMatchesCell(gFrame, relT, geoNorm, tapTol * (1.8f + 0.5f * float(r)), uint2(qr), keyR, 0u))
                {
                    if (length(giReconstructRelPos(gFrame, uint2(qr), 0u, rNorm, rH)) < distT)
                    {
                        ringScore = min(ringScore, kScores[r]);
                        break;
                    }
                }
            }
        }
        float borderDist = min(min(filmPos.x, float(gFrame.screenDim.x) - filmPos.x),
                               min(filmPos.y, float(gFrame.screenDim.y) - filmPos.y));
        trust = ringScore * smoothstep(0.5f, 8.5f, borderDist) * smoothstep(0.10f, 0.25f, cosPin);
    }

    // Sum Caustic coarse levels L1..L6 (skipped completely when scene has 0 caustic beams!)
    if (hasAnyCaustics)
    {
        [unroll] for (uint l = 1u; l < kGiCausticLevels; ++l)
        {
            uint2 dim = giPyrDim(gFrame, l);
            uint off = giPyrOffset(gFrame, l);
            float2 g = filmPos / float(1u << l) - 0.5f;
            int2 base = int2(floor(g));
            float2 f = g - float2(base);
            float3 lvSum = 0.f;
            float  lvW = 0.f;
            [unroll] for (uint k = 0u; k < 4u; ++k)
            {
                int2 q = clamp(base + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(dim) - 1);
                uint idx = off + uint(q.y) * dim.x + uint(q.x);
                float4 cVal = gCausticCoarseIrrad[idx - gFrame.pyrOffsets0.y];
                if (cVal.w > 0.f && giPointMatchesCell(gFrame, relT, geoNorm, tapTol * 1.6f, uint2(q), gPyrMeta[idx], l))
                {
                    float w = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
                    lvSum += w * cVal.rgb;
                    lvW += w;
                }
            }
            if (lvW > 1e-5f) causticIrrad += lvSum / lvW;
        }
    }

    // Sum Indirect GI coarse levels L2..L7 + SH1 directional moments
    if (gFrame.enableGlobalGI != 0u)
    {
        [unroll] for (uint l = 2u; l < kGiPyramidLevels; ++l)
        {
            uint2 dim = giPyrDim(gFrame, l);
            uint metaOff = giPyrOffset(gFrame, l);
            uint giOff   = giCompactOffset(gFrame, l);
            float2 g = filmPos / float(1u << l) - 0.5f;
            int2 base = int2(floor(g));
            float2 f = g - float2(base);
            float3 lvIrr = 0.f;
            float3 lvWi  = 0.f;
            float  lvW   = 0.f;

            [unroll] for (uint k = 0u; k < 4u; ++k)
            {
                int2 q = clamp(base + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(dim) - 1);
                uint qLocal = uint(q.y) * dim.x + uint(q.x);
                float4 gVal = gGiCoarseIrrad[giOff + qLocal];
                if (gVal.w > 0.f && giPointMatchesCell(gFrame, relT, geoNorm, tapTol * 1.8f, uint2(q), gPyrMeta[metaOff + qLocal], l))
                {
                    float w = max(0.02f, ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y)));
                    lvIrr += w * gVal.rgb;
                    lvWi  += w * gGiCoarseSH1[giOff + qLocal].xyz * luminance(gVal.rgb);
                    lvW   += w;
                }
            }
            // Crease/silhouette fallback on primary hits so corners never drop to 0!
            if (lvW <= 1e-5f && isPrimaryHit)
            {
                [unroll] for (int dy = -1; dy <= 1; ++dy)
                {
                    [unroll] for (int dx = -1; dx <= 1; ++dx)
                    {
                        int2 q = clamp(int2(filmPos / float(1u << l)) + int2(dx, dy), int2(0), int2(dim) - 1);
                        uint qLocal = uint(q.y) * dim.x + uint(q.x);
                        float4 gVal = gGiCoarseIrrad[giOff + qLocal];
                        if (gVal.w > 0.f && giPointMatchesCell(gFrame, relT, geoNorm, tapTol * 3.2f, uint2(q), gPyrMeta[metaOff + qLocal], l))
                        {
                            lvIrr += gVal.rgb;
                            lvWi  += gGiCoarseSH1[giOff + qLocal].xyz * luminance(gVal.rgb);
                            lvW   += 1.f;
                        }
                    }
                }
            }
            if (lvW > 1e-5f)
            {
                giIrrad += lvIrr / lvW;
                giWeightedWi += lvWi / lvW;
            }
        }
    }
}

[numthreads(8, 8, 1)]
void csResolveScreenLighting(uint3 dtid : SV_DispatchThreadID)
{
    uint2 px = dtid.xy;
    if (any(px >= gFrame.screenDim)) return;

    bool hasAnyCaustics = (gFrame.enableCaustics != 0u) && (gCausticArgs.Load(0u) > 0u);

    float4 tPos = gTermPosW[px];
    float3 indDiffIrrad = 0.f;
    float3 indSpecRad   = 0.f;
    float3 causticIrrad = 0.f;

    if (tPos.w > 0.5f)
    {
        bool isPrimary = (tPos.w < 1.5f);
        float4 normRough = gTermNormRough[px];
        float3 shadingN  = normalize(normRough.xyz);
        float  roughness = normRough.w;
        float4 geoArea   = gTermGeoNormArea[px];
        float3 geoN      = normalize(geoArea.xyz);
        float  fpW       = geoArea.w;
        float3 V         = normalize(gTermViewDir[px].xyz);
        float  gtao      = gDirectOut[px].a;

        float trust = 1.f;
        float3 primGi = 0.f, primWi = 0.f, primCaus = 0.f;
        samplePrimaryScreenPyramid(isPrimary, px, hasAnyCaustics, tPos.xyz, geoN, trust, primGi, primWi, primCaus);

        float3 finalGi = primGi;
        float3 finalCaus = primCaus;
        if (trust < 0.999f)
        {
            float3 disGi   = (gFrame.enableGlobalGI != 0u) ? sampleDisoccIrradiance(tPos.xyz, geoN, fpW, false) : 0.f;
            float3 disCaus = (gFrame.enableCaustics != 0u) ? sampleDisoccIrradiance(tPos.xyz, geoN, fpW, true)  : 0.f;
            finalGi   = lerp(disGi, primGi, trust);
            finalCaus = lerp(disCaus, primCaus, trust);
        }

        // SH1 Directional Normal-Map Diffuse Transfer + Rough GGX Indirect Specular
        float lumGi = luminance(finalGi);
        float3 meanWi = (lumGi > 1e-5f) ? (primWi / lumGi) : 0.f;
        float kappa = clamp(length(meanWi), 0.f, 0.95f) * trust;
        float3 unitWi = (kappa > 1e-3f) ? normalize(meanWi) : shadingN;

        // Normal-map relief modulation relative to geometric receiver plane
        float cosS = max(0.18f, dot(shadingN, unitWi));
        float cosG = max(0.18f, dot(geoN, unitWi));
        float nmFactor = lerp(1.f, clamp(cosS / cosG, 0.45f, 1.85f), kappa);

        indDiffIrrad = finalGi * nmFactor * gtao;
        causticIrrad = finalCaus;

        // Rough GGX Glossy / Metallic Indirect Lobe
        float4 specInfo = gTermSpecAlbedo[px];
        if (specInfo.a > 0.005f && roughness >= 0.05f)
        {
            float NdotV = saturate(dot(shadingN, V));
            float alpha = roughness * roughness;
            float3 preintSpec = approxSpecularIntegralGGX(specInfo.rgb, alpha, NdotV);
            float3 reflDir = reflect(-V, shadingN);
            float dirAlign = lerp(1.f, clamp(0.35f + 1.25f * saturate(dot(reflDir, unitWi)), 0.25f, 1.6f), kappa * (1.f - roughness * 0.6f));
            // Irradiance E -> hemisphere radiance E / pi -> preintegrated GGX integral
            indSpecRad = (finalGi * kGiInvPi) * preintSpec * dirAlign * lerp(1.f, gtao, roughness);
        }
    }

    gIndirectDiffOut[px] = float4(all(isfinite(indDiffIrrad)) ? max(0.f, indDiffIrrad) : 0.f, 1.f);
    gIndirectSpecOut[px] = float4(all(isfinite(indSpecRad))   ? max(0.f, indSpecRad)   : 0.f, 1.f);
    gCausticIrradOut[px] = float4(all(isfinite(causticIrrad)) ? max(0.f, causticIrrad) : 0.f, 1.f);

    // Secondary Fresnel reflection branch resolve
    float3 reflIrrad = 0.f;
    float4 rPos = gReflPosW[px];
    if (rPos.w > 0.5f)
    {
        float3 rGeoN = normalize(gReflGeoNorm[px].xyz);
        float  rFp   = gReflViewDir[px].w;
        float rTrust = 0.f;
        float3 rGi = 0.f, rWi = 0.f, rCaus = 0.f;
        samplePrimaryScreenPyramid(false, px, hasAnyCaustics, rPos.xyz, rGeoN, rTrust, rGi, rWi, rCaus);
        if (rTrust < 0.999f)
        {
            float3 dGi   = (gFrame.enableGlobalGI != 0u) ? sampleDisoccIrradiance(rPos.xyz, rGeoN, rFp, false) : 0.f;
            float3 dCaus = hasAnyCaustics ? sampleDisoccIrradiance(rPos.xyz, rGeoN, rFp, true) : 0.f;
            rGi   = lerp(dGi, rGi, rTrust);
            rCaus = lerp(dCaus, rCaus, rTrust);
        }
        reflIrrad = rGi + rCaus;
    }
    gReflIndirectCausticOut[px] = float4(all(isfinite(reflIrrad)) ? max(0.f, reflIrrad) : 0.f, 1.f);
}
