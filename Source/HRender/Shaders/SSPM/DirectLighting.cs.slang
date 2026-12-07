// Unified Zero-NRD Direct Illumination + Short-Range Contact & Glossy Specular Bounce:
// - Anisotropic Ray-Cone Texture & Normal-Map Mip Filtering (ExplicitGradientTextureSampler).
// - 32-byte DiReservoir carrying exact sourcePhat for Pairwise Balance-Heuristic Jacobian Regularization
//   (eliminates 10^12 cross-roughness / grazing-triangle fireflies on glossy plates and bevels).
// - Zero-extra-ray Rao-Blackwellized multi-candidate shading across all visibility-verified spatial & borrowed reservoirs.
// - Foliage canopy cluster spatiotemporal reuse + 28 cm short-range contact occlusion + 1-ray GGX directional specular bounce.

#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

#ifndef HRENDER_FRESNEL_REFLECTION
#define HRENDER_FRESNEL_REFLECTION 0
#endif
#ifndef HRENDER_USE_ENVMAP_SAMPLER
#define HRENDER_USE_ENVMAP_SAMPLER 0
#endif
#ifndef HRENDER_USE_EMISSIVE_SAMPLER
#define HRENDER_USE_EMISSIVE_SAMPLER 0
#endif

import Scene.RaytracingInline;
import Scene.Material.MaterialFactory;
import Rendering.Materials.TexLODHelpers;
import Rendering.Lights.LightHelpers;
#if HRENDER_USE_ENVMAP_SAMPLER
import Rendering.Lights.EnvMapSampler;
#endif
#if HRENDER_USE_EMISSIVE_SAMPLER
import Rendering.Lights.EmissiveLightSamplerInterface;
import Rendering.Lights.LightBVHSampler;
#endif
import Utils.Sampling.UniformSampleGenerator;
import Utils.Geometry.GeometryHelpers;
import Utils.Color.ColorHelpers;
import Utils.Math.MathHelpers;

static const uint  kDiKindEmpty    = 0u;
static const uint  kDiKindEnv      = 1u;
static const uint  kDiKindAreaPt   = 2u;
static const uint  kDiKindAnalytic = 3u;
static const uint  kDiPrimaryBit   = 0x80000000u;
static const float kDiMinCosY      = 0.025f;
static const float kDiMinDist2     = 2.5e-3f;
static const float kDiMaxRadiance  = 180.0f;

// 32-byte cache-aligned reservoir:
// kindAndId bits: [0..1] kind, [2..17] analyticIdx, [18..30] M_q6 (0..127 in 1/64ths), [31] isPrimary
struct DiReservoir
{
    float3 posOrDir;
    uint   kindAndId;
    uint   packedLe;
    uint   packedNorm;
    float  W;
    float  sourcePhat;
};

cbuffer DirectLightingCB
{
    uint2    gScreenDim;
    uint     gFrameSeed;
    uint     gRisCandidates;
    uint     gEnableDirect;
    uint     gDeterministicAnalyticOnly;
    uint     gAnalyticCount;
    float    gEmissiveScale;
    uint     gTemporalValid;
    uint     gCameraMoved;
    uint     gSceneDynamic;
    float    gPixelWorldScale;
    uint     gHasIndirectGi;
    float4x4 gViewProj;
#if HRENDER_USE_ENVMAP_SAMPLER
    EnvMapSampler gEnvMapSampler;
#endif
#if HRENDER_USE_EMISSIVE_SAMPLER
    LightBVHSampler gEmissiveSampler;
#endif
};

Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4>        gPosW;
Texture2D<float4>        gViewWorld;
Texture2D<float4>        gTerminalNorm;
Texture2D<uint2>         gTerminalSurf;
Texture2D<float4>        gCameraPath;
Texture2D<float2>        gMVec;
Texture2D<float4>        gPrevPosW;
Texture2D<float4>        gPrevNormInst;
Texture2D<float4>        gDiffuseAlbedoTex;
Texture2D<float4>        gScreenGiIrrad;
RWTexture2D<float4>      gPureIndirectIo;

StructuredBuffer<DiReservoir>   gPrevReservoirs;
StructuredBuffer<DiReservoir>   gMidReservoirsIn;
RWStructuredBuffer<DiReservoir> gMidReservoirsOut;
RWStructuredBuffer<DiReservoir> gCurrReservoirsOut;
RWTexture2D<float4>             gDirectOut;

#if HRENDER_FRESNEL_REFLECTION
Texture2D<float4>   gReflPosW;
Texture2D<float4>   gReflNormal;
RWTexture2D<float4> gReflDirectOut;
#endif

float getResM(const DiReservoir r)
{
    return float((r.kindAndId >> 18u) & 0x1FFFu) * (1.f / 64.f);
}

uint2 makeWorldCoherentSeed(float3 posW, float footprint)
{
    int expCell = clamp(int(round(log2(max(footprint, 8e-4f)))), -11, -2);
    float invCell = exp2(-float(expCell));
    int3 q = int3(floor(posW * invCell));
    uint hx = (uint(q.x) * 73856093u) ^ (uint(q.y) * 19349663u) ^ (uint(expCell + 16) * 2654435761u);
    uint hy = (uint(q.z) * 83492791u) ^ (uint(q.x + q.y) * 2246822519u);
    hx ^= hx >> 15u; hx *= 0x85ebca6bu; hx ^= hx >> 13u;
    hy ^= hy >> 15u; hy *= 0xc2b2ae35u; hy ^= hy >> 13u;
    return uint2(hx, hy);
}

void setResM(inout DiReservoir r, float m)
{
    uint q = min(uint(round(clamp(m, 0.f, 127.f) * 64.f)), 0x1FFFu);
    r.kindAndId = (r.kindAndId & 0x8003FFFFu) | (q << 18u);
}

DiReservoir makeEmptyReservoir()
{
    DiReservoir r = {};
    r.posOrDir = 0.f;
    r.kindAndId = 0u;
    r.packedLe = 0u;
    r.packedNorm = 0xFFFFFFFFu;
    r.W = 0.f;
    r.sourcePhat = 0.f;
    return r;
}

float2 evalSplitSumEnvBrdfDi(float roughness, float NoV)
{
    const float4 c0 = float4(-1.0f, -0.0275f, -0.572f, 0.022f);
    const float4 c1 = float4(1.0f, 0.0425f, 1.04f, -0.04f);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28f * NoV)) * r.x + r.y;
    return clamp(float2(-1.04f, 1.04f) * a004 + r.zw, 0.0f, 1.0f);
}

uint packHdrRgbE8(float3 c)
{
    c = max(c, 0.f);
    float m = max(c.r, max(c.g, c.b));
    if (!(m > 1e-30f) || !isfinite(m)) return 0u;
    int e = clamp(int(floor(log2(m))) + 1 + 127, 1, 254);
    float scale = exp2(float(127 - e)) * 255.f;
    uint3 q = min(uint3(round(c * scale)), uint3(255u));
    return q.r | (q.g << 8u) | (q.b << 16u) | (uint(e) << 24u);
}

float3 unpackHdrRgbE8(uint p)
{
    uint e = p >> 24u;
    if (e == 0u) return 0.f;
    float scale = exp2(float(int(e) - 127)) * (1.f / 255.f);
    return float3(p & 0xffu, (p >> 8u) & 0xffu, (p >> 16u) & 0xffu) * scale;
}

uint packOctNorm(float3 n)
{
    n /= max(1e-6f, abs(n.x) + abs(n.y) + abs(n.z));
    float2 oct = n.z >= 0.f ? n.xy : (1.f - abs(n.yx)) * select(n.xy >= 0.f, float2(1.f), float2(-1.f));
    int2 q = clamp(int2(round(oct * 32767.f)), int2(-32767), int2(32767));
    return (uint(q.x) & 0xFFFFu) | ((uint(q.y) & 0xFFFFu) << 16u);
}

float3 unpackOctNorm(uint p)
{
    int qx = int(p << 16u) >> 16;
    int qy = int(p) >> 16;
    float2 f = clamp(float2(qx, qy) * (1.f / 32767.f), -1.f, 1.f);
    float3 n = float3(f.x, f.y, 1.f - abs(f.x) - abs(f.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.f, float2(-t), float2(t));
    return normalize(n);
}

bool projectWorldToUv(float3 posW, out float2 uv)
{
    uv = 0.f;
    float4 clip = mul(gViewProj, float4(posW, 1.f));
    if (!all(isfinite(clip)) || clip.w <= 1e-5f) return false;
    uv = (clip.xy / clip.w) * float2(0.5f, -0.5f) + 0.5f;
    return all(isfinite(uv));
}

bool traceBounce0Shadow(float3 rayOrigin, float3 dir, float tMax)
{
    if (!(tMax > 1e-4f) || !all(isfinite(rayOrigin)) || !all(isfinite(dir)))
        return false;
    SceneRayQuery<1> rq;
    return rq.traceVisibilityRay(Ray(rayOrigin, dir, 1e-4f, tMax));
}

bool evalReservoirLightAtPoint(float3 shadingPos, const DiReservoir r, out float3 dir, out float tMax, out float3 Li)
{
    dir = float3(0.f, 1.f, 0.f);
    tMax = 0.f;
    Li = 0.f;
    uint kind = r.kindAndId & 3u;
    if (kind == kDiKindEnv)
    {
        dir = r.posOrDir;
        tMax = kMaxLightDistance;
        Li = unpackHdrRgbE8(r.packedLe);
        return any(Li > 0.f) && all(isfinite(Li));
    }
    else if (kind == kDiKindAreaPt)
    {
        float3 toLight = r.posOrDir - shadingPos;
        float dist2 = dot(toLight, toLight);
        if (!(dist2 > 1e-7f) || !isfinite(dist2)) return false;
        float dist = sqrt(dist2);
        dir = toLight / dist;
        if (r.packedNorm != 0xFFFFFFFFu)
        {
            float rawCosY = dot(unpackOctNorm(r.packedNorm), -dir);
            if (rawCosY <= 1e-4f) return false;
            float effCosY = max(rawCosY, kDiMinCosY);
            Li = unpackHdrRgbE8(r.packedLe) * (effCosY / max(dist2, kDiMinDist2));
        }
        else
        {
            Li = unpackHdrRgbE8(r.packedLe) / max(dist2, kDiMinDist2);
        }
        tMax = max(0.f, dist - 2e-3f);
        return any(Li > 0.f) && all(isfinite(Li));
    }
    else if (kind == kDiKindAnalytic)
    {
        uint lightIdx = (r.kindAndId >> 2u) & 0xFFFFu;
        if (lightIdx >= gAnalyticCount) return false;
        AnalyticLightSample ls;
        if (!evalLightApproximate(shadingPos, gScene.getLight(lightIdx), ls)) return false;
        dir = ls.dir;
        tMax = ls.distance >= kMaxLightDistance * 0.5f ? kMaxLightDistance : max(0.f, ls.distance - 1e-3f);
        Li = ls.Li;
        return any(Li > 0.f) && all(isfinite(Li));
    }
    return false;
}

float evalReservoirTargetSurface(
    const ShadingData sd, const IMaterialInstance material, float3 geoN,
    const DiReservoir r, inout UniformSampleGenerator sg, out float3 fullContrib, out float3 dir, out float tMax)
{
    fullContrib = 0.f;
    float3 Li = 0.f;
    if (!evalReservoirLightAtPoint(sd.posW, r, dir, tMax, Li)) return 0.f;
    if (dot(dir, geoN) <= 0.f) return 0.f;
    float3 fCos = material.eval(sd, dir, sg);
    fullContrib = fCos * Li;
    if (!all(isfinite(fullContrib)) || all(fullContrib <= 0.f))
    {
        fullContrib = 0.f;
        return 0.f;
    }
    return max(0.f, luminance(fullContrib));
}

// Pairwise target-PDF Jacobian regularization prevents cross-roughness / grazing-light 10^12 spikes
float computeEffectiveNeighborM(float mq, float sourcePhat, float targetPhat)
{
    if (!(targetPhat > 1e-20f)) return 0.f;
    if (!(sourcePhat > 1e-20f)) return mq * 0.25f;
    return mq * min(1.f, (3.5f * sourcePhat) / targetPhat);
}

float3 clampHdrFirefly(float3 c, float maxLum)
{
    if (!all(isfinite(c))) return 0.f;
    c = max(0.f, c);
    float l = luminance(c);
    return (l > maxLum && l > 1e-6f) ? (c * (maxLum / l)) : c;
}

float3 evalDeterministicDirectional(const ShadingData sd, const IMaterialInstance material, float3 geoN, inout UniformSampleGenerator sg)
{
    float3 sum = 0.f;
    [loop] for (uint i = 0u; i < gAnalyticCount; ++i)
    {
        LightData light = gScene.getLight(i);
        if (LightType(light.type) != LightType::Directional) continue;
        AnalyticLightSample ls;
        if (sampleDirectionalLight(sd.posW, light, ls) && dot(ls.dir, geoN) > 0.f && any(ls.Li > 0.f))
        {
            float3 contrib = material.eval(sd, ls.dir, sg) * ls.Li;
            if (any(contrib > 0.f) && all(isfinite(contrib)))
            {
                float3 rayOrigin = sd.computeRayOrigin(true);
                if (traceBounce0Shadow(rayOrigin, ls.dir, kMaxLightDistance))
                    sum += contrib;
            }
        }
    }
    return sum;
}

float3 evalDeterministicAnalyticAll(const ShadingData sd, const IMaterialInstance material, float3 geoN, inout UniformSampleGenerator sg)
{
    float3 totalDirect = 0.f;
    [loop] for (uint i = 0u; i < gAnalyticCount; ++i)
    {
        LightData light = gScene.getLight(i);
        AnalyticLightSample ls;
        if (!evalLightApproximate(sd.posW, light, ls)) continue;
        if (dot(ls.dir, geoN) <= 0.f || all(ls.Li <= 0.f)) continue;
        float3 contrib = material.eval(sd, ls.dir, sg) * ls.Li;
        if (all(contrib <= 0.f) || !all(isfinite(contrib))) continue;
        float3 rayOrigin = sd.computeRayOrigin(true);
        float tMax = ls.distance >= kMaxLightDistance * 0.5f ? kMaxLightDistance : max(0.f, ls.distance - 1e-3f);
        if (traceBounce0Shadow(rayOrigin, ls.dir, tMax))
            totalDirect += contrib;
    }
    return max(0.f, totalDirect);
}

#if HRENDER_FRESNEL_REFLECTION
float3 evalDeterministicReflAll(float3 rPos, float3 rGeoN)
{
    float3 totalIrrad = 0.f;
    [loop] for (uint i = 0u; i < gAnalyticCount; ++i)
    {
        LightData light = gScene.getLight(i);
        AnalyticLightSample ls;
        if (!evalLightApproximate(rPos, light, ls)) continue;
        float cosTh = dot(ls.dir, rGeoN);
        if (cosTh <= 0.f || all(ls.Li <= 0.f)) continue;
        float3 rayOrigin = computeRayOrigin(rPos, rGeoN);
        float tMax = ls.distance >= kMaxLightDistance * 0.5f ? kMaxLightDistance : max(0.f, ls.distance - 1e-3f);
        if (traceBounce0Shadow(rayOrigin, ls.dir, tMax))
            totalIrrad += ls.Li * cosTh;
    }
    return max(0.f, totalIrrad);
}

float3 evalStochasticReflIrrad(uint2 pixel, float3 rPos, float3 rGeoN, inout UniformSampleGenerator sg)
{
    float3 totalIrrad = 0.f;
    uint nonDirCount = 0u;
    [loop] for (uint i = 0u; i < gAnalyticCount; ++i)
    {
        LightData light = gScene.getLight(i);
        if (LightType(light.type) == LightType::Directional)
        {
            AnalyticLightSample ls;
            float cosTh = 0.f;
            if (sampleDirectionalLight(rPos, light, ls) && (cosTh = dot(ls.dir, rGeoN)) > 0.f && any(ls.Li > 0.f))
            {
                if (traceBounce0Shadow(computeRayOrigin(rPos, rGeoN), ls.dir, kMaxLightDistance))
                    totalIrrad += ls.Li * cosTh;
            }
        }
        else ++nonDirCount;
    }

    DiReservoir chosen = makeEmptyReservoir();
    float wSum = 0.f;
    float chosenPhat = 0.f;
    float3 chosenIrrad = 0.f;

    if (nonDirCount > 0u)
    {
        uint mAna = min(nonDirCount, 4u);
        [loop] for (uint a = 0u; a < mAna; ++a)
        {
            uint targetOrd = (nonDirCount <= 4u) ? a : min(uint(sampleNext1D(sg) * float(nonDirCount)), nonDirCount - 1u);
            uint seen = 0u, pickedIdx = 0u;
            [loop] for (uint k = 0u; k < gAnalyticCount; ++k)
            {
                if (LightType(gScene.getLight(k).type) == LightType::Directional) continue;
                if (seen == targetOrd) { pickedIdx = k; break; }
                ++seen;
            }
            LightData light = gScene.getLight(pickedIdx);
            AnalyticLightSample ls;
            float cosTh = 0.f;
            if (sampleLight(rPos, light, sg, ls) && (cosTh = dot(ls.dir, rGeoN)) > 0.f && any(ls.Li > 0.f))
            {
                float invPick = (nonDirCount <= 4u) ? 1.f : (float(nonDirCount) / float(mAna));
                DiReservoir cand = makeEmptyReservoir();
                if (ls.pdf > 0.f)
                {
                    float dist2 = max(kDiMinDist2, ls.distance * ls.distance);
                    cand.kindAndId = kDiKindAreaPt;
                    cand.posOrDir = rPos + ls.dir * max(1e-3f, ls.distance);
                    cand.packedLe = packHdrRgbE8(ls.Li * dist2);
                    cand.packedNorm = 0xFFFFFFFFu;
                }
                else
                {
                    cand.kindAndId = kDiKindAnalytic | ((pickedIdx & 0xFFFFu) << 2u);
                    cand.posOrDir = light.posW;
                }
                float3 dirC, liC; float tMaxC;
                if (evalReservoirLightAtPoint(rPos, cand, dirC, tMaxC, liC))
                {
                    float3 irrad = max(0.f, dot(dirC, rGeoN)) * liC;
                    float pHat = luminance(irrad);
                    float wi = pHat * invPick;
                    if (wi > 0.f && isfinite(wi))
                    {
                        wSum += wi;
                        if (sampleNext1D(sg) * wSum < wi) { chosen = cand; chosenPhat = pHat; chosenIrrad = irrad; }
                    }
                }
            }
        }
    }

#if HRENDER_USE_ENVMAP_SAMPLER
    {
        const uint mEnv = 2u;
        [unroll] for (uint me = 0u; me < mEnv; ++me)
        {
            EnvMapSample els;
            float cosTh = 0.f;
            if (gEnvMapSampler.sample(sampleNext2D(sg), els) && els.pdf > 1e-7f && (cosTh = dot(els.dir, rGeoN)) > 0.f)
            {
                float3 irrad = els.Le * cosTh;
                float pHat = luminance(irrad);
                float wi = pHat / (float(mEnv) * els.pdf);
                if (wi > 0.f && isfinite(wi))
                {
                    wSum += wi;
                    if (sampleNext1D(sg) * wSum < wi)
                    {
                        chosen = makeEmptyReservoir();
                        chosen.kindAndId = kDiKindEnv;
                        chosen.posOrDir = els.dir;
                        chosen.packedLe = packHdrRgbE8(els.Le);
                        chosenPhat = pHat;
                        chosenIrrad = irrad;
                    }
                }
            }
        }
    }
#endif

#if HRENDER_USE_EMISSIVE_SAMPLER
    if (!gScene.lightCollection.isEmpty())
    {
        const uint mEmi = 8u;
        [loop] for (uint mi = 0u; mi < mEmi; ++mi)
        {
            TriangleLightSample tls;
            float cosTh = 0.f;
            if (gEmissiveSampler.sampleLight(rPos, rGeoN, true, sg, tls) && tls.pdf > 1e-7f && (cosTh = dot(tls.dir, rGeoN)) > 0.f)
            {
                float rawCosY = dot(tls.normalW, -tls.dir);
                if (rawCosY > 1e-4f)
                {
                    float effCosY = max(rawCosY, kDiMinCosY);
                    float effDist2 = max(tls.distance * tls.distance, kDiMinDist2);
                    float3 Le = tls.Le * gEmissiveScale;
                    float3 irradA = Le * (cosTh * effCosY / effDist2);
                    float pHatA = luminance(irradA);
                    float wi = luminance(Le * cosTh) / (float(mEmi) * tls.pdf);
                    if (wi > 0.f && pHatA > 1e-20f && isfinite(wi))
                    {
                        wSum += wi;
                        if (sampleNext1D(sg) * wSum < wi)
                        {
                            chosen = makeEmptyReservoir();
                            chosen.kindAndId = kDiKindAreaPt;
                            chosen.posOrDir = tls.posW;
                            chosen.packedLe = packHdrRgbE8(Le);
                            chosen.packedNorm = packOctNorm(tls.normalW);
                            chosenPhat = pHatA;
                            chosenIrrad = irradA;
                        }
                    }
                }
            }
        }
    }
#endif

    setResM(chosen, 1.f);
    chosen.W = (chosenPhat > 1e-20f && wSum > 0.f) ? (wSum / chosenPhat) : 0.f;
    chosen.sourcePhat = chosenPhat;
    if (chosen.W > 0.f)
    {
        float3 dir0, li0; float tMax0;
        if (!evalReservoirLightAtPoint(rPos, chosen, dir0, tMax0, li0) ||
            !traceBounce0Shadow(computeRayOrigin(rPos, rGeoN), dir0, tMax0))
        {
            chosen.W = 0.f;
        }
    }

    float rMergeM = 1.f;
    float3 rbIrradSum = (chosen.W > 0.f) ? (chosen.W * chosenIrrad) : 0.f;
#if HRENDER_USE_EMISSIVE_SAMPLER
    if (!gScene.lightCollection.isEmpty())
    {
        [unroll] for (uint sub = 0u; sub < 3u; ++sub)
        {
            DiReservoir subRes = makeEmptyReservoir();
            float subWsum = 0.f;
            float subPhat = 0.f;
            float3 subIrrad = 0.f;
            const uint kReflSubCands = 5u;
            [loop] for (uint mi = 0u; mi < kReflSubCands; ++mi)
            {
                TriangleLightSample tls;
                float cosTh = 0.f;
                if (gEmissiveSampler.sampleLight(rPos, rGeoN, true, sg, tls) && tls.pdf > 1e-7f && (cosTh = dot(tls.dir, rGeoN)) > 0.f)
                {
                    float rawCosY = dot(tls.normalW, -tls.dir);
                    if (rawCosY > 1e-4f)
                    {
                        float effCosY = max(rawCosY, kDiMinCosY);
                        float effDist2 = max(tls.distance * tls.distance, kDiMinDist2);
                        float3 Le = tls.Le * gEmissiveScale;
                        float3 irradA = Le * (cosTh * effCosY / effDist2);
                        float pHatA = luminance(irradA);
                        float wi = luminance(Le * cosTh) / (float(kReflSubCands) * tls.pdf);
                        if (wi > 0.f && pHatA > 1e-20f && isfinite(wi))
                        {
                            subWsum += wi;
                            if (sampleNext1D(sg) * subWsum < wi)
                            {
                                subRes.kindAndId = kDiKindAreaPt;
                                subRes.posOrDir = tls.posW;
                                subRes.packedLe = packHdrRgbE8(Le);
                                subRes.packedNorm = packOctNorm(tls.normalW);
                                subPhat = pHatA;
                                subIrrad = irradA;
                            }
                        }
                    }
                }
            }
            rMergeM += 1.f;
            float subW = (subPhat > 1e-20f && subWsum > 0.f) ? (subWsum / subPhat) : 0.f;
            if (subW > 0.f)
            {
                float3 dS, lS; float tS;
                if (evalReservoirLightAtPoint(rPos, subRes, dS, tS, lS) &&
                    traceBounce0Shadow(computeRayOrigin(rPos, rGeoN), dS, tS))
                {
                    rbIrradSum += subW * subIrrad;
                }
            }
        }
    }
#endif

    // Rao-Blackwellized multi-candidate sum over local + normal-compatible borrowed room reservoirs
    float mSum = rMergeM;
    float2 rPinUv;
    bool hasRPin = projectWorldToUv(rPos, rPinUv) && all(rPinUv >= 0.f) && all(rPinUv < 1.f);
    int2 pinPx = hasRPin ? clamp(int2(rPinUv * float2(gScreenDim)), int2(0), int2(gScreenDim) - 1) : int2(pixel);
    float baseAng = sampleNext1D(sg) * M_2PI;
    static const float kRadii[8] = { 0.f, 24.f, 56.f, 96.f, 144.f, 200.f, 260.f, 320.f };
    [unroll] for (uint k = 0u; k < 10u; ++k)
    {
        int2 q;
        if (k < 2u)
        {
            float ang = baseAng + float(k) * M_PI;
            q = int2(pixel) + int2(round(float2(cos(ang), sin(ang)) * (3.f + 9.f * sampleNext1D(sg))));
        }
        else
        {
            uint rk = k - 2u;
            float ang = baseAng + float(k) * 2.399963f;
            q = (rk == 0u) ? pinPx : (pinPx + int2(round(float2(cos(ang), sin(ang)) * kRadii[rk])));
        }
        if (any(q < 0) || any(q >= int2(gScreenDim))) continue;
        float4 posQ = gPosW[q];
        float4 normQ = gTerminalNorm[q];
        if (posQ.w <= 0.5f || normQ.w <= 0.f || distance(posQ.xyz, rPos) > 6.0f) continue;
        if (dot(normalize(normQ.xyz), rGeoN) < 0.35f) continue;

        DiReservoir rq = gMidReservoirsIn[uint(q.y) * gScreenDim.x + uint(q.x)];
        float rqM = getResM(rq);
        if (rqM <= 0.f) continue;
        float mq = min(rqM, 2.5f);
        mSum += mq;
        if (rq.W <= 0.f) continue;

        float3 dirQ, liQ; float tMaxQ;
        if (!evalReservoirLightAtPoint(rPos, rq, dirQ, tMaxQ, liQ)) continue;
        float cosQ = dot(dirQ, rGeoN);
        if (cosQ <= 0.f) continue;
        float3 irradQ = liQ * cosQ;
        float pHatQ = luminance(irradQ);
        if (pHatQ <= 1e-20f || !isfinite(pHatQ)) continue;
        if (!traceBounce0Shadow(computeRayOrigin(rPos, rGeoN), dirQ, tMaxQ)) continue;

        float mqEff = computeEffectiveNeighborM(mq, rq.sourcePhat, pHatQ);
        rbIrradSum += (mqEff * rq.W) * irradQ;
    }

    if (mSum > 0.f)
        totalIrrad += rbIrradSum / mSum;
    float maxRefl = (gCameraMoved != 0u) ? 10.0f : kDiMaxRadiance;
    return clampHdrFirefly(totalIrrad, maxRefl);
}
#endif

bool prepareSurfaceShading(
    uint2 pixel, out ShadingData sd, out float3 geoN, out ExplicitGradientTextureSampler lodOut)
{
    sd = {};
    geoN = float3(0.f, 1.f, 0.f);
    lodOut = ExplicitGradientTextureSampler(0.f, 0.f);
    if (gPosW[pixel].w <= 0.5f) return false;
    HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (!hit.isValid() || hit.getType() != HitType::Triangle) return false;
    TriangleHit triHit = hit.getTriangleHit();
    VertexData v = gScene.getVertexData(triHit);
    float3 viewW = gViewWorld[pixel].xyz;
    float viewLen = length(viewW);
    viewW = viewLen > 1e-6f ? (viewW / viewLen) : normalize(gScene.camera.data.posW - v.posW);
    uint materialID = gScene.getMaterialID(triHit.instanceID);
    sd = gScene.materials.prepareShadingData(v, materialID, viewW);
    geoN = sd.getOrientedFaceNormal();

    // Exact anisotropic ray-cone texture & normal-map mip gradients (keep AlphaMode::Mask aligned with Mip-0 alphaTest)
    if (gScene.materials.getMaterialHeader(materialID).getAlphaMode() != AlphaMode::Mask)
    {
        float pathDist = max(gCameraPath[pixel].y, distance(gScene.camera.data.posW, v.posW));
        float coneWidth = max(1e-5f, pathDist * max(gPixelWorldScale, 5e-4f));
        float3 positions[3];
        float2 texCoords[3];
        gScene.getVertexPositionsW(triHit.instanceID, triHit.primitiveIndex, positions);
        gScene.getVertexTexCoords(triHit.instanceID, triHit.primitiveIndex, texCoords);
        float2 ddx = 0.f, ddy = 0.f;
        computeAnisotropicEllipseAxes(v.posW, v.faceNormalW, -viewW, coneWidth, positions, texCoords, v.texC, ddx, ddy);
        if (all(isfinite(ddx)) && all(isfinite(ddy)))
        {
            ddx = clamp(ddx * 0.78f, -0.02f, 0.02f);
            ddy = clamp(ddy * 0.78f, -0.02f, 0.02f);
            lodOut = ExplicitGradientTextureSampler(ddx, ddy);
        }
    }

    return all(isfinite(sd.posW)) && all(isfinite(geoN));
}

// Pass 1: Initial Canonical MIS Candidate Generation + Visibility Check + Primary Temporal Reservoir Merge
[numthreads(8, 8, 1)]
void csInitialAndTemporalDI(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gScreenDim)) return;
    uint linearIdx = id.y * gScreenDim.x + id.x;

    if (gEnableDirect == 0u)
    {
        gDirectOut[id.xy] = 0.f;
        if (gDeterministicAnalyticOnly == 0u) gMidReservoirsOut[linearIdx] = makeEmptyReservoir();
#if HRENDER_FRESNEL_REFLECTION
        gReflDirectOut[id.xy] = 0.f;
#endif
        return;
    }

    UniformSampleGenerator sg = UniformSampleGenerator(id.xy, gFrameSeed);
    uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;

    if (gDeterministicAnalyticOnly != 0u)
    {
        ShadingData sd; float3 geoN; ExplicitGradientTextureSampler texLod;
        if (prepareSurfaceShading(id.xy, sd, geoN, texLod))
        {
            let material = gScene.materials.getMaterialInstance(sd, texLod, hints);
            gDirectOut[id.xy] = float4(evalDeterministicAnalyticAll(sd, material, geoN, sg), 1.f);
        }
        else gDirectOut[id.xy] = 0.f;

#if HRENDER_FRESNEL_REFLECTION
        float4 rPos = gReflPosW[id.xy];
        float4 rNorm = gReflNormal[id.xy];
        if (rPos.w > 0.5f && rNorm.w > 0.f && all(isfinite(rPos.xyz)) && all(isfinite(rNorm.xyz)))
            gReflDirectOut[id.xy] = float4(evalDeterministicReflAll(rPos.xyz, normalize(rNorm.xyz)), 1.f);
        else gReflDirectOut[id.xy] = 0.f;
#endif
        return;
    }

    ShadingData sd; float3 geoN; ExplicitGradientTextureSampler texLod;
    if (!prepareSurfaceShading(id.xy, sd, geoN, texLod))
    {
        gMidReservoirsOut[linearIdx] = makeEmptyReservoir();
        return;
    }

    let material = gScene.materials.getMaterialInstance(sd, texLod, hints);
    bool isPrimary = gCameraPath[id.xy].x < 1.5f;
    uint2 surf2 = gTerminalSurf[id.xy];
    bool isFoliage = (surf2.y & 0x80000000u) != 0u;
    if (!isPrimary && gCameraMoved != 0u && gSceneDynamic == 0u)
    {
        float footW = max(1e-3f, gTerminalNorm[id.xy].w);
        sg = UniformSampleGenerator(makeWorldCoherentSeed(sd.posW, footW), 0x9e3779b9u);
    }

    uint nonDirCount = 0u;
    [loop] for (uint i = 0u; i < gAnalyticCount; ++i)
        if (LightType(gScene.getLight(i).type) != LightType::Directional) ++nonDirCount;

    bool hasEnv = false;
#if HRENDER_USE_ENVMAP_SAMPLER
    hasEnv = true;
#endif
    bool hasEmissive = false;
#if HRENDER_USE_EMISSIVE_SAMPLER
    hasEmissive = !gScene.lightCollection.isEmpty();
#endif

    const uint M_env = hasEnv ? 4u : 0u;
    const uint M_emi = hasEmissive ? (isPrimary ? max(4u, min(gRisCandidates, 8u)) : 16u) : 0u;

    DiReservoir chosen = makeEmptyReservoir();
    float wSum = 0.f;
    float chosenPhat = 0.f;
    bool chosenVisible = false;

    // 1A. Non-directional Analytic Proposals
    if (nonDirCount > 0u)
    {
        bool enumAll = nonDirCount <= 16u;
        uint mAna = enumAll ? nonDirCount : 4u;
        [loop] for (uint a = 0u; a < mAna; ++a)
        {
            uint targetOrd = enumAll ? a : min(uint(sampleNext1D(sg) * float(nonDirCount)), nonDirCount - 1u);
            uint seen = 0u, pickedIdx = 0u;
            [loop] for (uint k = 0u; k < gAnalyticCount; ++k)
            {
                if (LightType(gScene.getLight(k).type) == LightType::Directional) continue;
                if (seen == targetOrd) { pickedIdx = k; break; }
                ++seen;
            }
            LightData light = gScene.getLight(pickedIdx);
            AnalyticLightSample ls;
            if (sampleLight(sd.posW, light, sg, ls) && dot(ls.dir, geoN) > 0.f && any(ls.Li > 0.f))
            {
                float invPick = enumAll ? 1.f : (float(nonDirCount) / float(mAna));
                DiReservoir cand = makeEmptyReservoir();
                if (ls.pdf > 0.f)
                {
                    float dist2 = max(kDiMinDist2, ls.distance * ls.distance);
                    cand.kindAndId = kDiKindAreaPt;
                    cand.posOrDir = sd.posW + ls.dir * max(1e-3f, ls.distance);
                    cand.packedLe = packHdrRgbE8(ls.Li * dist2);
                    cand.packedNorm = 0xFFFFFFFFu;
                }
                else
                {
                    cand.kindAndId = kDiKindAnalytic | ((pickedIdx & 0xFFFFu) << 2u);
                    cand.posOrDir = light.posW;
                }
                float3 dummyC, dummyDir; float dummyT;
                float pHat = evalReservoirTargetSurface(sd, material, geoN, cand, sg, dummyC, dummyDir, dummyT);
                float wi = pHat * invPick;
                if (wi > 1e-20f && isfinite(wi))
                {
                    wSum += wi;
                    if (sampleNext1D(sg) * wSum < wi)
                    {
                        chosen = cand;
                        chosenPhat = pHat;
                        chosenVisible = false;
                    }
                }
            }
        }
    }

    // 1B. Sky EnvMap Proposals
#if HRENDER_USE_ENVMAP_SAMPLER
    [unroll] for (uint me = 0u; me < M_env; ++me)
    {
        EnvMapSample els;
        if (gEnvMapSampler.sample(sampleNext2D(sg), els) && els.pdf > 1e-7f && dot(els.dir, geoN) > 0.f)
        {
            float3 fCos = material.eval(sd, els.dir, sg);
            float3 contrib = fCos * els.Le;
            float pHat = luminance(contrib);
            if (pHat > 1e-20f && all(isfinite(contrib)))
            {
                float bsdfPdf = material.evalPdf(sd, els.dir);
                float denom = float(M_env) * els.pdf + bsdfPdf;
                float wi = denom > 1e-12f ? (pHat / denom) : 0.f;
                if (wi > 0.f && isfinite(wi))
                {
                    wSum += wi;
                    if (sampleNext1D(sg) * wSum < wi)
                    {
                        chosen = makeEmptyReservoir();
                        chosen.kindAndId = kDiKindEnv;
                        chosen.posOrDir = els.dir;
                        chosen.packedLe = packHdrRgbE8(els.Le);
                        chosenPhat = pHat;
                        chosenVisible = false;
                    }
                }
            }
        }
    }
#endif

    // 1C. Hierarchical LightBVHSampler Emissive Proposals
#if HRENDER_USE_EMISSIVE_SAMPLER
    if (hasEmissive)
    {
        [loop] for (uint mi = 0u; mi < M_emi; ++mi)
        {
            TriangleLightSample tls;
            if (gEmissiveSampler.sampleLight(sd.posW, geoN, true, sg, tls) && tls.pdf > 1e-7f && dot(tls.dir, geoN) > 0.f)
            {
                float rawCosY = dot(tls.normalW, -tls.dir);
                if (rawCosY > 1e-4f)
                {
                    float effCosY = max(rawCosY, kDiMinCosY);
                    float effDist2 = max(tls.distance * tls.distance, kDiMinDist2);
                    float3 Le = tls.Le * gEmissiveScale;
                    float3 fCos = material.eval(sd, tls.dir, sg);
                    float pHatOmega = luminance(fCos * Le);
                    float pHatA = pHatOmega * (effCosY / effDist2);
                    if (pHatOmega > 1e-20f && pHatA > 1e-20f && isfinite(pHatA))
                    {
                        float bsdfPdf = material.evalPdf(sd, tls.dir);
                        float denom = float(M_emi) * tls.pdf + bsdfPdf;
                        float wi = denom > 1e-12f ? (pHatOmega / denom) : 0.f;
                        if (wi > 0.f && isfinite(wi))
                        {
                            wSum += wi;
                            if (sampleNext1D(sg) * wSum < wi)
                            {
                                chosen = makeEmptyReservoir();
                                chosen.kindAndId = kDiKindAreaPt;
                                chosen.posOrDir = tls.posW;
                                chosen.packedLe = packHdrRgbE8(Le);
                                chosen.packedNorm = packOctNorm(tls.normalW);
                                chosenPhat = pHatA;
                                chosenVisible = false;
                            }
                        }
                    }
                }
            }
        }
    }
#endif

    // 1D. All-Roughness BSDF / Cosine-Hemisphere Proposal
#if HRENDER_USE_ENVMAP_SAMPLER || HRENDER_USE_EMISSIVE_SAMPLER
    if (hasEnv || hasEmissive)
    {
        BSDFSample bs = {};
        if (material.sample(sd, sg, bs, true) && bs.pdf > 1e-6f && !bs.isLobe(LobeType::Delta) &&
            !bs.isLobe(LobeType::Transmission) && dot(bs.wo, geoN) > 0.f)
        {
            Ray bRay = Ray(sd.computeRayOrigin(true), bs.wo, 1e-4f, kMaxLightDistance);
            SceneRayQuery<1> rq;
            float bHitT = 0.f;
            HitInfo bHit = rq.traceRay(bRay, bHitT, RAY_FLAG_NONE, 0xffu);
            if (!bHit.isValid())
            {
#if HRENDER_USE_ENVMAP_SAMPLER
                if (hasEnv)
                {
                    float3 Le = gScene.envMap.eval(bs.wo);
                    float3 fCos = material.eval(sd, bs.wo, sg);
                    float pHat = luminance(fCos * Le);
                    if (pHat > 1e-20f && isfinite(pHat))
                    {
                        float envPdf = gEnvMapSampler.evalPdf(bs.wo);
                        float denom = float(M_env) * envPdf + bs.pdf;
                        float wi = denom > 1e-12f ? (pHat / denom) : 0.f;
                        if (wi > 0.f && isfinite(wi))
                        {
                            wSum += wi;
                            if (sampleNext1D(sg) * wSum < wi)
                            {
                                chosen = makeEmptyReservoir();
                                chosen.kindAndId = kDiKindEnv;
                                chosen.posOrDir = bs.wo;
                                chosen.packedLe = packHdrRgbE8(Le);
                                chosenPhat = pHat;
                                chosenVisible = true;
                            }
                        }
                    }
                }
#endif
            }
            else if (bHit.getType() == HitType::Triangle)
            {
#if HRENDER_USE_EMISSIVE_SAMPLER
                if (hasEmissive)
                {
                    TriangleHit bTri = bHit.getTriangleHit();
                    uint triIdx = gScene.lightCollection.getTriangleIndex(bTri.instanceID, bTri.primitiveIndex);
                    if (triIdx != LightCollection::kInvalidIndex)
                    {
                        VertexData bv = gScene.getVertexData(bTri);
                        uint bMat = gScene.getMaterialID(bTri.instanceID);
                        float3 Le = gScene.materials.evalEmissive(bMat, bv.texC) * gEmissiveScale;
                        float rawCosY = dot(bv.faceNormalW, -bs.wo);
                        if (any(Le > 1e-6f) && rawCosY > 1e-4f)
                        {
                            float effCosY = max(rawCosY, kDiMinCosY);
                            float effDist2 = max(bHitT * bHitT, kDiMinDist2);
                            float3 fCos = material.eval(sd, bs.wo, sg);
                            float pHatOmega = luminance(fCos * Le);
                            float pHatA = pHatOmega * (effCosY / effDist2);
                            if (pHatOmega > 1e-20f && pHatA > 1e-20f && isfinite(pHatA))
                            {
                                TriangleLightHit tlh;
                                tlh.triangleIndex = triIdx;
                                tlh.posW = bv.posW;
                                tlh.normalW = bv.faceNormalW;
                                float bvhPdf = gEmissiveSampler.evalPdf(sd.posW, geoN, true, tlh);
                                float denom = float(M_emi) * bvhPdf + bs.pdf;
                                float wi = denom > 1e-12f ? (pHatOmega / denom) : 0.f;
                                if (wi > 0.f && isfinite(wi))
                                {
                                    wSum += wi;
                                    if (sampleNext1D(sg) * wSum < wi)
                                    {
                                        chosen = makeEmptyReservoir();
                                        chosen.kindAndId = kDiKindAreaPt;
                                        chosen.posOrDir = bv.posW;
                                        chosen.packedLe = packHdrRgbE8(Le);
                                        chosen.packedNorm = packOctNorm(bv.faceNormalW);
                                        chosenPhat = pHatA;
                                        chosenVisible = true;
                                    }
                                }
                            }
                        }
                    }
                }
#endif
            }
        }
    }
#endif

    // 1E. Initial Visibility Check (+ 2 extra independent visibility-checked sub-reservoirs on !isPrimary in many-light scenes)
    setResM(chosen, 1.f);
    chosen.W = (chosenPhat > 1e-20f && wSum > 0.f) ? (wSum / chosenPhat) : 0.f;
    chosen.sourcePhat = chosenPhat;
    if (chosen.W > 0.f && !chosenVisible)
    {
        float3 dir0, li0; float tMax0;
        if (!evalReservoirLightAtPoint(sd.posW, chosen, dir0, tMax0, li0) ||
            !traceBounce0Shadow(sd.computeRayOrigin(true), dir0, tMax0))
        {
            chosen.W = 0.f;
        }
    }

#if HRENDER_USE_EMISSIVE_SAMPLER
    if (!isPrimary && hasEmissive)
    {
        // Refracted glass pixels have no temporal reservoir history; merge 4 additional visibility-tested sub-reservoirs
        // so cluttered 400-light indoor bars rarely enter spatial reuse with an empty occluded reservoir.
        float mergeW = chosenPhat * chosen.W;
        float mergeM = 1.f;
        [unroll] for (uint sub = 0u; sub < 4u; ++sub)
        {
            DiReservoir subRes = makeEmptyReservoir();
            float subWsum = 0.f;
            float subPhat = 0.f;
            const uint kSubCands = 6u;
            [loop] for (uint mi = 0u; mi < kSubCands; ++mi)
            {
                TriangleLightSample tls;
                if (gEmissiveSampler.sampleLight(sd.posW, geoN, true, sg, tls) && tls.pdf > 1e-7f && dot(tls.dir, geoN) > 0.f)
                {
                    float rawCosY = dot(tls.normalW, -tls.dir);
                    if (rawCosY > 1e-4f)
                    {
                        float effCosY = max(rawCosY, kDiMinCosY);
                        float effDist2 = max(tls.distance * tls.distance, kDiMinDist2);
                        float3 Le = tls.Le * gEmissiveScale;
                        float3 fCos = material.eval(sd, tls.dir, sg);
                        float pHatOmega = luminance(fCos * Le);
                        float pHatA = pHatOmega * (effCosY / effDist2);
                        float wi = (pHatOmega > 1e-20f) ? (pHatOmega / (float(kSubCands) * tls.pdf)) : 0.f;
                        if (wi > 0.f && pHatA > 1e-20f && isfinite(wi) && isfinite(pHatA))
                        {
                            subWsum += wi;
                            if (sampleNext1D(sg) * subWsum < wi)
                            {
                                subRes.kindAndId = kDiKindAreaPt;
                                subRes.posOrDir = tls.posW;
                                subRes.packedLe = packHdrRgbE8(Le);
                                subRes.packedNorm = packOctNorm(tls.normalW);
                                subPhat = pHatA;
                            }
                        }
                    }
                }
            }
            float subW = (subPhat > 1e-20f && subWsum > 0.f) ? (subWsum / subPhat) : 0.f;
            mergeM += 1.f;
            if (subW > 0.f)
            {
                float3 dS, lS; float tS;
                if (evalReservoirLightAtPoint(sd.posW, subRes, dS, tS, lS) &&
                    traceBounce0Shadow(sd.computeRayOrigin(true), dS, tS))
                {
                    float wCand = subPhat * subW;
                    mergeW += wCand;
                    if (sampleNext1D(sg) * mergeW < wCand)
                    {
                        chosen = subRes;
                        chosenPhat = subPhat;
                    }
                }
            }
        }
        setResM(chosen, mergeM);
        chosen.W = (chosenPhat > 1e-20f && mergeW > 0.f) ? (mergeW / (mergeM * chosenPhat)) : 0.f;
        chosen.sourcePhat = chosenPhat;
    }
#endif

    // 2. Temporal Reservoir Reuse on Primary Surfaces (with foliage canopy cluster support & Pairwise MIS)
    if (isPrimary && gTemporalValid != 0u)
    {
        float2 mvec = gMVec[id.xy];
        if (!all(isfinite(mvec))) mvec = 0.f;
        float2 prevUv = (float2(id.xy) + 0.5f) / float2(gScreenDim) + mvec;
        if (all(prevUv >= 0.f) && all(prevUv < 1.f))
        {
            float4 norm4 = gTerminalNorm[id.xy];
            float3 currN = norm4.w > 0.f ? normalize(norm4.xyz) : geoN;
            float footprint = max(1e-4f, norm4.w);
            uint currInst = surf2.x + 1u;
            float planeLimit = max(2.5f * footprint, 0.02f);
            float worldLimit = isFoliage ? max(5.0f * footprint, 0.12f) : max(4.0f * footprint, 0.05f);

            int2 basePx = int2(floor(prevUv * float2(gScreenDim) - 0.5f));
            int2 bestQ = int2(-1, -1);
            float bestDist2 = 1e30f;
            [unroll] for (uint k = 0u; k < 4u; ++k)
            {
                int2 q = clamp(basePx + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gScreenDim) - 1);
                float4 pPos = gPrevPosW[q];
                float4 pNI  = gPrevNormInst[q];
                uint pInst = pNI.w > 0.5f ? uint(pNI.w + 0.5f) : 0u;
                if (pPos.w <= 0.5f || pInst != currInst) continue;
                if (!isFoliage)
                {
                    if (dot(pNI.xyz, currN) < 0.85f) continue;
                    if (abs(dot(sd.posW - pPos.xyz, currN)) > planeLimit) continue;
                }
                else if (dot(pNI.xyz, currN) < 0.35f) continue;

                float d2 = dot(sd.posW - pPos.xyz, sd.posW - pPos.xyz);
                if ((gSceneDynamic != 0u || d2 <= worldLimit * worldLimit) && d2 < bestDist2)
                {
                    bestDist2 = d2;
                    bestQ = q;
                }
            }

            if (bestQ.x >= 0)
            {
                DiReservoir rPrev = gPrevReservoirs[uint(bestQ.y) * gScreenDim.x + uint(bestQ.x)];
                float prevM = getResM(rPrev);
                if ((rPrev.kindAndId & kDiPrimaryBit) != 0u && prevM > 0.f)
                {
                    float mPrev = min(prevM, gSceneDynamic != 0u ? 3.f : 14.f);
                    float wMerge = 1.f * chosenPhat * chosen.W;
                    float mSum = 1.f + mPrev;

                    if (rPrev.W > 0.f)
                    {
                        float3 dummyC, dirP; float tMaxP;
                        float pHatP = evalReservoirTargetSurface(sd, material, geoN, rPrev, sg, dummyC, dirP, tMaxP);
                        bool visOk = pHatP > 1e-20f;
                        if (visOk && (gSceneDynamic != 0u || isFoliage))
                            visOk = traceBounce0Shadow(sd.computeRayOrigin(true), dirP, tMaxP);
                        if (visOk)
                        {
                            float mPrevEff = computeEffectiveNeighborM(mPrev, rPrev.sourcePhat, pHatP);
                            float wp = mPrevEff * pHatP * rPrev.W;
                            wMerge += wp;
                            if (sampleNext1D(sg) * wMerge < wp)
                            {
                                chosen = rPrev;
                                chosenPhat = pHatP;
                            }
                        }
                    }
                    setResM(chosen, mSum);
                    chosen.W = (chosenPhat > 1e-20f && wMerge > 0.f) ? (wMerge / (mSum * chosenPhat)) : 0.f;
                    chosen.sourcePhat = chosenPhat;
                }
            }
        }
    }

    if (isPrimary) chosen.kindAndId |= kDiPrimaryBit;
    else chosen.kindAndId &= ~kDiPrimaryBit;
    gMidReservoirsOut[linearIdx] = chosen;
}

float3 evalGlossyAndContactIndirect(
    uint2 pixel, const ShadingData sd, const BSDFProperties props, float3 geoN,
    bool isPrimary, bool isFoliage, inout UniformSampleGenerator sg)
{
    if (gHasIndirectGi == 0u || !isPrimary) return 0.f;

    // 1. Short-range 28 cm ray-traced contact & foliage canopy self-occlusion removes wide A-Trous light bleed under plates, coasters & inside tree crevices
    float3 baseInd = max(0.f, gPureIndirectIo[pixel].rgb);
    if (any(baseInd > 1e-5f))
    {
        float2 uAo = sampleNext2D(sg);
        float aoPdf = 0.f;
        float3 localAo = sample_cosine_hemisphere_concentric(uAo, aoPdf);
        float3 worldAo = sd.frame.fromLocal(localAo);
        if (dot(worldAo, geoN) > 1e-3f)
        {
            SceneRayQuery<1> rqAo;
            float aoHitT = 0.28f;
            HitInfo aoHit = rqAo.traceRay(Ray(sd.computeRayOrigin(true), worldAo, 1e-4f, 0.28f), aoHitT, RAY_FLAG_NONE, 0xffu);
            if (aoHit.isValid())
            {
                float aoFloor = isFoliage ? 0.22f : 0.16f;
                float aoVis = lerp(aoFloor, 1.0f, saturate(aoHitT / 0.28f));
                baseInd *= aoVis;
                gPureIndirectIo[pixel] = float4(baseInd, 1.f);
            }
        }
    }

    // 2. Directional GGX specular indirect bounce for metals, silverware, brass taps, ceramic plates & polished wood
    if (isFoliage || props.roughness > 0.55f || all(props.specularReflectionAlbedo <= 0.012f))
        return 0.f;

    float NoV = saturate(dot(props.guideNormal, sd.V));
    float2 ab = evalSplitSumEnvBrdfDi(props.roughness, NoV);
    float f90 = saturate(50.0f * max(props.specularReflectionAlbedo.r,
                         max(props.specularReflectionAlbedo.g, props.specularReflectionAlbedo.b)));
    float3 rSpec = saturate(props.specularReflectionAlbedo * ab.x + f90 * ab.y);
    float specShare = 1.f - smoothstep(0.38f, 0.55f, props.roughness);
    rSpec *= specShare;
    if (all(rSpec <= 1e-4f)) return 0.f;

    // Sample isotropic GGX microfacet normal around shading normal
    float2 xi = sampleNext2D(sg);
    float alpha = max(0.002f, props.roughness * props.roughness);
    float a2 = alpha * alpha;
    float phi = M_2PI * xi.x;
    float cosThetaH = sqrt(max(0.f, (1.f - xi.y) / max(1e-6f, 1.f + (a2 - 1.f) * xi.y)));
    float sinThetaH = sqrt(max(0.f, 1.f - cosThetaH * cosThetaH));
    float3 hLocal = float3(sinThetaH * cos(phi), sinThetaH * sin(phi), cosThetaH);

    float3 N = props.guideNormal;
    if (dot(N, sd.V) < 0.f) N = -N;
    float3 up = abs(N.y) < 0.9f ? float3(0.f, 1.f, 0.f) : float3(1.f, 0.f, 0.f);
    float3 T = normalize(cross(up, N));
    float3 B = cross(N, T);
    float3 H = normalize(T * hLocal.x + B * hLocal.y + N * hLocal.z);
    float3 wSpec = reflect(-sd.V, H);
    if (dot(wSpec, geoN) <= 1e-3f) return 0.f;

    SceneRayQuery<1> rqSpec;
    float specHitT = 0.f;
    HitInfo specHit = rqSpec.traceRay(Ray(sd.computeRayOrigin(true), wSpec, 1e-4f, 12.0f), specHitT, RAY_FLAG_NONE, 0xffu);
    float3 liSpec = 0.f;
    if (!specHit.isValid())
    {
#if HRENDER_USE_ENVMAP_SAMPLER
        liSpec = gScene.envMap.eval(wSpec);
#else
        liSpec = baseInd * (1.f / M_PI);
#endif
    }
    else if (specHit.getType() == HitType::Triangle)
    {
        TriangleHit shTri = specHit.getTriangleHit();
        VertexData sv = gScene.getVertexData(shTri);
        uint sMat = gScene.getMaterialID(shTri.instanceID);
        float3 hitEmissive = clampHdrFirefly(gScene.materials.evalEmissive(sMat, sv.texC) * gEmissiveScale, 24.0f);
        float3 hitReflected = 0.f;
        float2 hitUv;
        if (projectWorldToUv(sv.posW, hitUv) && all(hitUv >= 0.f) && all(hitUv < 1.f))
        {
            int2 hitPx = clamp(int2(hitUv * float2(gScreenDim)), int2(0), int2(gScreenDim) - 1);
            float4 scrPos = gPosW[hitPx];
            if (scrPos.w > 0.5f && distance(scrPos.xyz, sv.posW) <= max(0.35f, 0.18f * specHitT))
            {
                uint2 giDim = (gScreenDim + 1u) / 2u;
                int2 giPx = clamp(int2(hitUv * float2(giDim)), int2(0), int2(giDim) - 1);
                float3 hitAlbedo = max(0.f, gDiffuseAlbedoTex[hitPx].rgb);
                float3 hitIndIrrad = max(0.f, gScreenGiIrrad[giPx].rgb);
                DiReservoir hr = gMidReservoirsIn[uint(hitPx.y) * gScreenDim.x + uint(hitPx.x)];
                float3 dirH, liH; float tMaxH;
                float3 hitDirRad = 0.f;
                if (hr.W > 0.f && evalReservoirLightAtPoint(sv.posW, hr, dirH, tMaxH, liH))
                {
                    float cosH = saturate(dot(sv.faceNormalW, dirH));
                    hitDirRad = clampHdrFirefly(hitAlbedo * (1.f / M_PI) * cosH * liH * hr.W, 16.0f);
                }
                hitReflected = hitAlbedo * (1.f / M_PI) * hitIndIrrad + hitDirRad;
            }
            else
            {
                hitReflected = baseInd * (0.32f / M_PI) * saturate(specHitT / 0.25f);
            }
        }
        else
        {
            hitReflected = baseInd * (0.32f / M_PI) * saturate(specHitT / 0.25f);
        }
        liSpec = hitEmissive + hitReflected;
    }

    return clampHdrFirefly(rSpec * liSpec, 32.0f);
}

// Pass 2: Spatial Reservoir Reuse + Rao-Blackwellized Multi-Candidate Shading + Glossy/Contact Indirect
[numthreads(8, 8, 1)]
void csSpatialReuseAndShadeDI(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gScreenDim)) return;
    uint linearIdx = id.y * gScreenDim.x + id.x;

    if (gEnableDirect == 0u)
    {
        gDirectOut[id.xy] = 0.f;
        gCurrReservoirsOut[linearIdx] = makeEmptyReservoir();
#if HRENDER_FRESNEL_REFLECTION
        gReflDirectOut[id.xy] = 0.f;
#endif
        return;
    }

    UniformSampleGenerator sg = UniformSampleGenerator(id.xy, gFrameSeed ^ 0x85ebca6bu);
    uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;

    ShadingData sd; float3 geoN; ExplicitGradientTextureSampler texLod;
    if (prepareSurfaceShading(id.xy, sd, geoN, texLod))
    {
        let material = gScene.materials.getMaterialInstance(sd, texLod, hints);
        let props = material.getProperties(sd);
        float3 sunDirect = evalDeterministicDirectional(sd, material, geoN, sg);

        DiReservoir r = gMidReservoirsIn[linearIdx];
        float rM = max(1.f, getResM(r));
        bool isPrimary = gCameraPath[id.xy].x < 1.5f;
        uint2 surf2 = gTerminalSurf[id.xy];
        bool isFoliage = (surf2.y & 0x80000000u) != 0u;
        float4 norm4 = gTerminalNorm[id.xy];
        float3 currN = norm4.w > 0.f ? normalize(norm4.xyz) : geoN;
        float footprint = max(1e-4f, norm4.w);
        if (!isPrimary && gCameraMoved != 0u && gSceneDynamic == 0u)
            sg = UniformSampleGenerator(makeWorldCoherentSeed(sd.posW, max(1e-3f, footprint)), 0x85ebca6bu);

        float3 bestContrib = 0.f, dummyDir = 0.f; float dummyT = 0.f;
        float bestPhat = (r.W > 0.f) ? evalReservoirTargetSurface(sd, material, geoN, r, sg, bestContrib, dummyDir, dummyT) : 0.f;
        DiReservoir bestRes = r;
        float wMerge = rM * bestPhat * r.W;
        float mSum = rM;
        float3 rbDirectSum = (r.W > 0.f && bestPhat > 1e-20f) ? ((rM * r.W) * bestContrib) : 0.f;

        if (isPrimary)
        {
            float planeTol = max(3.5f * footprint, 0.03f);
            float baseAngle = sampleNext1D(sg) * M_2PI;
            [unroll] for (uint s = 0u; s < 3u; ++s)
            {
                float ang = baseAngle + float(s) * (M_2PI / 3.f);
                float rad = 4.f + 16.f * sampleNext1D(sg);
                int2 q = int2(id.xy) + int2(round(float2(cos(ang), sin(ang)) * rad));
                if (any(q < 0) || any(q >= int2(gScreenDim)) || all(q == int2(id.xy))) continue;

                float4 posQ = gPosW[q];
                float4 normQ = gTerminalNorm[q];
                if (posQ.w <= 0.5f || normQ.w <= 0.f) continue;
                float3 nQ = normalize(normQ.xyz);
                if (isFoliage)
                {
                    uint2 qSurf = gTerminalSurf[q];
                    if (qSurf.x != surf2.x || dot(nQ, currN) < 0.35f || distance(posQ.xyz, sd.posW) > 0.15f) continue;
                }
                else
                {
                    if (dot(nQ, currN) < 0.80f || abs(dot(posQ.xyz - sd.posW, currN)) > planeTol) continue;
                }

                DiReservoir rq = gMidReservoirsIn[uint(q.y) * gScreenDim.x + uint(q.x)];
                float rqM = getResM(rq);
                if ((rq.kindAndId & kDiPrimaryBit) == 0u || rqM <= 0.f) continue;
                float mq = min(rqM, 8.f);
                mSum += mq;
                if (rq.W <= 0.f) continue;

                float3 contribQ, dirQ; float tMaxQ;
                float pHatQ = evalReservoirTargetSurface(sd, material, geoN, rq, sg, contribQ, dirQ, tMaxQ);
                if (pHatQ <= 1e-20f) continue;
                if (!traceBounce0Shadow(sd.computeRayOrigin(true), dirQ, tMaxQ)) continue;

                float mqEff = computeEffectiveNeighborM(mq, rq.sourcePhat, pHatQ);
                float wq = mqEff * pHatQ * rq.W;
                wMerge += wq;
                rbDirectSum += (mqEff * rq.W) * contribQ;
                if (sampleNext1D(sg) * wMerge < wq)
                {
                    bestRes = rq;
                    bestPhat = pHatQ;
                    bestContrib = contribQ;
                }
            }
        }
        else
        {
            float baseAngle = sampleNext1D(sg) * M_2PI;
            int2 pinPx = int2(id.xy);
            float2 pinUv;
            if (projectWorldToUv(sd.posW, pinUv))
                pinPx = clamp(int2(clamp(pinUv, 0.01f, 0.99f) * float2(gScreenDim)), int2(0), int2(gScreenDim) - 1);

            static const float kPinRadii[8] = { 0.f, 24.f, 56.f, 96.f, 144.f, 200.f, 260.f, 320.f };
            [unroll] for (uint s = 0u; s < 12u; ++s)
            {
                int2 q;
                if (s < 4u)
                {
                    float ang = baseAngle + float(s) * (M_2PI * 0.25f);
                    float rad = 2.f + 12.f * sampleNext1D(sg);
                    q = int2(id.xy) + int2(round(float2(cos(ang), sin(ang)) * rad));
                }
                else
                {
                    uint rk = s - 4u;
                    float ang = baseAngle + float(s) * 2.399963f;
                    q = (rk == 0u) ? pinPx : (pinPx + int2(round(float2(cos(ang), sin(ang)) * kPinRadii[rk])));
                }
                if (any(q < 0) || any(q >= int2(gScreenDim)) || all(q == int2(id.xy))) continue;

                float4 posQ = gPosW[q];
                float4 normQ = gTerminalNorm[q];
                if (posQ.w <= 0.5f || normQ.w <= 0.f || distance(posQ.xyz, sd.posW) > 6.0f) continue;
                if (dot(normalize(normQ.xyz), currN) < 0.35f) continue;

                DiReservoir rq = gMidReservoirsIn[uint(q.y) * gScreenDim.x + uint(q.x)];
                float rqM = getResM(rq);
                if (rqM <= 0.f) continue;
                float mq = min(rqM, 2.5f);
                mSum += mq;
                if (rq.W <= 0.f) continue;

                float3 contribQ, dirQ; float tMaxQ;
                float pHatQ = evalReservoirTargetSurface(sd, material, geoN, rq, sg, contribQ, dirQ, tMaxQ);
                if (pHatQ <= 1e-20f) continue;
                if (!traceBounce0Shadow(sd.computeRayOrigin(true), dirQ, tMaxQ)) continue;

                float mqEff = computeEffectiveNeighborM(mq, rq.sourcePhat, pHatQ);
                float wq = mqEff * pHatQ * rq.W;
                wMerge += wq;
                rbDirectSum += (mqEff * rq.W) * contribQ;
                if (sampleNext1D(sg) * wMerge < wq)
                {
                    bestRes = rq;
                    bestPhat = pHatQ;
                    bestContrib = contribQ;
                }
            }
        }

        float finalW = (bestPhat > 1e-20f && mSum > 0.f && wMerge > 0.f) ? (wMerge / (mSum * bestPhat)) : 0.f;
        bestRes.W = finalW;
        bestRes.sourcePhat = bestPhat;
        setResM(bestRes, min(mSum, 24.f));
        if (isPrimary) bestRes.kindAndId |= kDiPrimaryBit;
        else bestRes.kindAndId &= ~kDiPrimaryBit;
        gCurrReservoirsOut[linearIdx] = bestRes;

        float3 stochDirect = (mSum > 0.f) ? (rbDirectSum / mSum) : 0.f;
        float3 specBounce = evalGlossyAndContactIndirect(id.xy, sd, props, geoN, isPrimary, isFoliage, sg);
        float maxRad = (!isPrimary && gCameraMoved != 0u) ? 8.0f : kDiMaxRadiance;
        float3 outRad = clampHdrFirefly(sunDirect + stochDirect + specBounce, maxRad);
        gDirectOut[id.xy] = float4(outRad, 1.f);
    }
    else
    {
        gCurrReservoirsOut[linearIdx] = makeEmptyReservoir();
        gDirectOut[id.xy] = 0.f;
    }

#if HRENDER_FRESNEL_REFLECTION
    float4 rPos = gReflPosW[id.xy];
    float4 rNorm = gReflNormal[id.xy];
    if (rPos.w > 0.5f && rNorm.w > 0.f && all(isfinite(rPos.xyz)) && all(isfinite(rNorm.xyz)))
    {
        UniformSampleGenerator rSg = sg;
        if (gCameraMoved != 0u && gSceneDynamic == 0u)
        {
            float rDist = length(rPos.xyz - gScene.camera.data.posW);
            rSg = UniformSampleGenerator(makeWorldCoherentSeed(rPos.xyz, max(1e-3f, rDist * gPixelWorldScale * 1.5f)), 0x517cc1b7u);
        }
        gReflDirectOut[id.xy] = float4(evalStochasticReflIrrad(id.xy, rPos.xyz, normalize(rNorm.xyz), rSg), 1.f);
    }
    else
        gReflDirectOut[id.xy] = 0.f;
#endif
}
