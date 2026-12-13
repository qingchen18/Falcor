// Pure Bounce-0 Decoupled Direct Illumination (Zero Hybrid Indirect / AO Rays, Zero NRD):
// - Compact register-resident Frostbite-Diffuse + Height-Correlated Smith-GGX BSDF evaluation from pre-filtered VBufferPM outputs.
// - 32-byte DiReservoir carrying sourcePhat for Pairwise Balance-Heuristic Jacobian Regularization.
// - Unbiased Balance-Heuristic MIS across LightBVH, EnvMap, Analytic emitters, and sharp GGX specular BSDF lobes.
// - Per-surface motion stationarity (world-coherent dielectric sampling & full temporal M on static geometry).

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
#ifndef HRENDER_DI_FILTER_ONLY
#define HRENDER_DI_FILTER_ONLY 0
#endif
#ifndef HRENDER_DETERMINISTIC_ANALYTIC_ONLY
#define HRENDER_DETERMINISTIC_ANALYTIC_ONLY 0
#endif

#if !HRENDER_DI_FILTER_ONLY
import Scene.RaytracingInline;
#if HRENDER_DETERMINISTIC_ANALYTIC_ONLY
import Scene.Material.MaterialFactory;
import Rendering.Materials.TexLODHelpers;
#endif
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
#endif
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
static const float kDiMinGgxAlpha  = 0.0064f;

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

struct FastPbrSurface
{
    float3 posW;
    float3 V;
    float3 N;
    float3 geoN;
    float3 diffAlbedo;
    float3 specF0;
    float  roughness;
    float  footprint;
    uint   instanceID;
    bool   isFoliage;
    bool   isDynamicGeom;
};

cbuffer DirectLightingCB
{
    uint2    gScreenDim;
    uint2    gDiDim;
    uint     gFrameSeed;
    uint     gRisCandidates;
    uint     gEnableDirect;
    uint     gDeterministicAnalyticOnly;
    uint     gAnalyticCount;
    float    gEmissiveScale;
    uint     gTemporalValid;
    uint     gCameraMoved;
    uint     gSceneDynamic;
    uint     gStaticHold;
    float    gPixelWorldScale;
    float4x4 gViewProj;
    float3   gCameraPos;
    uint     gDiFilterStep;
    uint     gDiFilterFinal;
#if !HRENDER_DI_FILTER_ONLY && HRENDER_USE_ENVMAP_SAMPLER
    EnvMapSampler gEnvMapSampler;
#endif
#if !HRENDER_DI_FILTER_ONLY && HRENDER_USE_EMISSIVE_SAMPLER
    LightBVHSampler gEmissiveSampler;
#endif
};

#if !HRENDER_DI_FILTER_ONLY && HRENDER_DETERMINISTIC_ANALYTIC_ONLY
Texture2D<PackedHitInfo> gVBuffer;
#endif
Texture2D<float4>        gPosW;
Texture2D<float4>        gViewWorld;
Texture2D<float4>        gShadingNormRough;
Texture2D<float4>        gCompactMat;
Texture2D<float4>        gTerminalNorm;
Texture2D<uint2>         gTerminalSurf;
Texture2D<float4>        gCameraPath;
Texture2D<float2>        gMVec;
Texture2D<float4>        gPrevPosW;
Texture2D<float4>        gPrevNormInst;

StructuredBuffer<DiReservoir>   gPrevReservoirs;
StructuredBuffer<DiReservoir>   gMidReservoirsIn;
RWStructuredBuffer<DiReservoir> gMidReservoirsOut;
RWStructuredBuffer<DiReservoir> gCurrReservoirsOut;
RWTexture2D<float4>             gCurrPosOut;
RWTexture2D<float4>             gCurrNormInstOut;
Texture2D<float4>               gStochDiIn;
RWTexture2D<float4>             gStochDiOut;
RWTexture2D<float4>             gDirectOut;

#if HRENDER_FRESNEL_REFLECTION
Texture2D<float4>   gReflPosW;
Texture2D<float4>   gReflNormal;
RWTexture2D<float4> gReflDirectOut;
#endif

float3 clampHdrFirefly(float3 c, float maxLum)
{
    if (!all(isfinite(c))) return 0.f;
    c = max(0.f, c);
    float l = luminance(c);
    return (l > maxLum && l > 1e-6f) ? (c * (maxLum / l)) : c;
}

#if !HRENDER_DI_FILTER_ONLY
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

int2 reflectScreenPixel(int2 q, uint2 dim)
{
    int2 maxP = int2(dim) - 1;
    if (q.x < 0) q.x = -q.x;
    else if (q.x > maxP.x) q.x = 2 * maxP.x - q.x;
    if (q.y < 0) q.y = -q.y;
    else if (q.y > maxP.y) q.y = 2 * maxP.y - q.y;
    return clamp(q, int2(0), maxP);
}

float interleavedGradientNoise(uint2 px, uint frameSalt)
{
    float2 p = float2(px) + 5.588238f * float(frameSalt & 63u);
    return frac(52.9829189f * frac(0.06711056f * p.x + 0.00583715f * p.y));
}

bool traceBounce0Shadow(float3 rayOrigin, float3 dir, float tMax)
{
    if (!(tMax > 1e-4f) || !all(isfinite(rayOrigin)) || !all(isfinite(dir)))
        return false;
    SceneRayQuery<1> rq;
    return rq.traceVisibilityRay(Ray(rayOrigin, dir, 1e-4f, tMax));
}

bool loadFastPbrSurface(uint2 pixel, out FastPbrSurface s)
{
    s = {};
    float4 pos4 = gPosW[pixel];
    if (pos4.w <= 0.5f || !all(isfinite(pos4.xyz))) return false;
    float4 tn4 = gTerminalNorm[pixel];
    if (tn4.w <= 0.f || !all(isfinite(tn4.xyz))) return false;

    s.posW = pos4.xyz;
    s.geoN = normalize(tn4.xyz);
    s.footprint = max(1e-4f, tn4.w);

    float3 viewW = gViewWorld[pixel].xyz;
    float vLen = length(viewW);
    s.V = vLen > 1e-6f ? (viewW / vLen) : normalize(gScene.camera.data.posW - s.posW);

    float4 sn4 = gShadingNormRough[pixel];
    s.N = (dot(sn4.xyz, sn4.xyz) > 1e-8f && all(isfinite(sn4.xyz))) ? normalize(sn4.xyz) : s.geoN;
    s.roughness = saturate(isfinite(sn4.w) ? sn4.w : 0.5f);

    float4 mat4 = gCompactMat[pixel];
    s.diffAlbedo = all(isfinite(mat4.xyz)) ? max(0.f, mat4.xyz) : 0.f;
    uint packedF0 = asuint(mat4.w);
    s.specF0 = float3(packedF0 & 0xFFu, (packedF0 >> 8u) & 0xFFu, (packedF0 >> 16u) & 0xFFu) * (1.f / 255.f);

    uint2 surf2 = gTerminalSurf[pixel];
    s.instanceID = surf2.x;
    s.isFoliage = (surf2.y & 0x80000000u) != 0u;
    s.isDynamicGeom = (surf2.y & 0x40000000u) != 0u;
    return true;
}

// Exact match to Falcor StandardBSDF (FrostbiteDiffuseBRDF + Correlated Smith-GGX SpecularMicrofacetBRDF)
float3 evalFastPbrBrdfCos(const FastPbrSurface s, float3 L)
{
    if (dot(L, s.geoN) <= 0.f) return 0.f;
    float NoL = dot(s.N, L);
    float NoV = dot(s.N, s.V);
    if (NoL <= 1e-5f || NoV <= 1e-5f) return 0.f;

    float3 H = normalize(s.V + L);
    float NoH = saturate(dot(s.N, H));
    float LoH = saturate(dot(L, H));

    // 1. Frostbite energy-conserving diffuse BRDF * NoL
    float3 fDiffCos = 0.f;
    if (any(s.diffAlbedo > 1e-6f))
    {
        float energyBias = lerp(0.f, 0.5f, s.roughness);
        float energyFactor = lerp(1.f, 1.f / 1.51f, s.roughness);
        float fd90 = energyBias + 2.f * LoH * LoH * s.roughness;
        float pV = 1.f - NoV;
        float pL = 1.f - NoL;
        float pV5 = (pV * pV) * (pV * pV) * pV;
        float pL5 = (pL * pL) * (pL * pL) * pL;
        float wiScatter = 1.f + (fd90 - 1.f) * pV5;
        float woScatter = 1.f + (fd90 - 1.f) * pL5;
        fDiffCos = s.diffAlbedo * (wiScatter * woScatter * energyFactor * M_1_PI * NoL);
    }

    // 2. Isotropic GGX + Height-Correlated Smith masking-shadowing + Schlick Fresnel * NoL
    float3 fSpecCos = 0.f;
    float alpha = s.roughness * s.roughness;
    if (alpha >= kDiMinGgxAlpha && any(s.specF0 > 1e-5f))
    {
        float a2 = alpha * alpha;
        float d = (NoH * a2 - NoH) * NoH + 1.f;
        float D = a2 / max(1e-7f, M_PI * d * d);

        float lambdaV = NoL * sqrt(max(1e-7f, NoV * (NoV - NoV * a2) + a2));
        float lambdaL = NoV * sqrt(max(1e-7f, NoL * (NoL - NoL * a2) + a2));
        float Vis = 0.5f / max(1e-5f, lambdaV + lambdaL);

        float pH = 1.f - LoH;
        float pH5 = (pH * pH) * (pH * pH) * pH;
        float3 F = s.specF0 + (1.f - s.specF0) * pH5;
        fSpecCos = (D * Vis * NoL) * F;
    }

    return fDiffCos + fSpecCos;
}

float evalFastGgxPdf(const FastPbrSurface s, float3 L)
{
    if (dot(L, s.geoN) <= 0.f || dot(s.N, L) <= 1e-5f || dot(s.N, s.V) <= 1e-5f) return 0.f;
    float alpha = max(kDiMinGgxAlpha, s.roughness * s.roughness);
    float a2 = alpha * alpha;
    float3 H = normalize(s.V + L);
    float NoH = saturate(dot(s.N, H));
    float VoH = max(1e-5f, saturate(dot(s.V, H)));
    float d = (NoH * a2 - NoH) * NoH + 1.f;
    float D = a2 / max(1e-7f, M_PI * d * d);
    return (D * NoH) / (4.f * VoH);
}

bool sampleFastGgxLobe(const FastPbrSurface s, float2 xi, out float3 wo, out float pdf)
{
    wo = 0.f;
    pdf = 0.f;
    if (dot(s.N, s.V) <= 1e-5f) return false;
    float alpha = max(kDiMinGgxAlpha, s.roughness * s.roughness);
    float a2 = alpha * alpha;
    float phi = M_2PI * xi.x;
    float cosThetaH = sqrt(max(0.f, (1.f - xi.y) / max(1e-6f, 1.f + (a2 - 1.f) * xi.y)));
    float sinThetaH = sqrt(max(0.f, 1.f - cosThetaH * cosThetaH));

    float3 up = abs(s.N.y) < 0.9f ? float3(0.f, 1.f, 0.f) : float3(1.f, 0.f, 0.f);
    float3 T = normalize(cross(up, s.N));
    float3 B = cross(s.N, T);
    float3 H = normalize(T * (sinThetaH * cos(phi)) + B * (sinThetaH * sin(phi)) + s.N * cosThetaH);
    wo = reflect(-s.V, H);
    if (dot(wo, s.geoN) <= 1e-4f || dot(wo, s.N) <= 1e-5f) return false;

    float NoH = saturate(dot(s.N, H));
    float VoH = max(1e-5f, saturate(dot(s.V, H)));
    float d = (NoH * a2 - NoH) * NoH + 1.f;
    float D = a2 / max(1e-7f, M_PI * d * d);
    pdf = (D * NoH) / (4.f * VoH);
    return pdf > 1e-6f && isfinite(pdf);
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

float evalReservoirTargetFast(
    const FastPbrSurface s, const DiReservoir r, out float3 fullContrib, out float3 dir, out float tMax)
{
    fullContrib = 0.f;
    float3 Li = 0.f;
    if (!evalReservoirLightAtPoint(s.posW, r, dir, tMax, Li)) return 0.f;
    if (dot(dir, s.geoN) <= 0.f) return 0.f;
    float3 fCos = evalFastPbrBrdfCos(s, dir);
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

float3 evalDeterministicDirectionalFast(const FastPbrSurface s)
{
    float3 sum = 0.f;
    float3 rayOrigin = computeRayOrigin(s.posW, s.geoN);
    [loop] for (uint i = 0u; i < gAnalyticCount; ++i)
    {
        LightData light = gScene.getLight(i);
        if (LightType(light.type) != LightType::Directional) continue;
        AnalyticLightSample ls;
        if (sampleDirectionalLight(s.posW, light, ls) && dot(ls.dir, s.geoN) > 0.f && any(ls.Li > 0.f))
        {
            float3 contrib = evalFastPbrBrdfCos(s, ls.dir) * ls.Li;
            if (any(contrib > 0.f) && all(isfinite(contrib)))
            {
                if (traceBounce0Shadow(rayOrigin, ls.dir, kMaxLightDistance))
                    sum += contrib;
            }
        }
    }
    return sum;
}

#if HRENDER_DETERMINISTIC_ANALYTIC_ONLY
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
#endif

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
    float3 rayOrigin = computeRayOrigin(rPos, rGeoN);
    [loop] for (uint i = 0u; i < gAnalyticCount; ++i)
    {
        LightData light = gScene.getLight(i);
        if (LightType(light.type) == LightType::Directional)
        {
            AnalyticLightSample ls;
            float cosTh = 0.f;
            if (sampleDirectionalLight(rPos, light, ls) && (cosTh = dot(ls.dir, rGeoN)) > 0.f && any(ls.Li > 0.f))
            {
                if (traceBounce0Shadow(rayOrigin, ls.dir, kMaxLightDistance))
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
        uint mAna = min(nonDirCount, 3u);
        [loop] for (uint a = 0u; a < mAna; ++a)
        {
            uint targetOrd = (nonDirCount <= 3u) ? a : min(uint(sampleNext1D(sg) * float(nonDirCount)), nonDirCount - 1u);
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
                float invPick = (nonDirCount <= 3u) ? 1.f : (float(nonDirCount) / float(mAna));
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
        const uint mEmi = 4u;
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
            !traceBounce0Shadow(rayOrigin, dir0, tMax0))
        {
            chosen.W = 0.f;
        }
    }

    float mSelf = 1.f;
    float3 selfIrrad = (chosen.W > 0.f) ? (chosen.W * chosenIrrad) : 0.f;

    float mSpat = 0.f;
    float wSpatSum = 0.f;
    float bestSpatPhat = 0.f;
    float3 bestSpatIrrad = 0.f, bestSpatDir = 0.f;
    float bestSpatT = 0.f;

    float2 rPinUv;
    bool hasRPin = projectWorldToUv(rPos, rPinUv);
    float baseAngR = interleavedGradientNoise(pixel, gFrameSeed) * M_2PI;
    [unroll] for (uint tap = 0u; tap < 3u; ++tap)
    {
        int2 q;
        if (tap == 0u && hasRPin)
        {
            q = reflectScreenPixel(int2(rPinUv * float2(gScreenDim)), gScreenDim);
        }
        else
        {
            float ang = baseAngR + float(tap) * (M_2PI / 3.f);
            int2 off = int2(round(float2(cos(ang), sin(ang)) * (3.f + 9.f * sampleNext1D(sg))));
            q = reflectScreenPixel(int2(pixel) + off, gScreenDim);
        }
        uint2 qHalf = min(uint2(q) >> 1u, gDiDim - 1u);
        uint2 qFull = min(qHalf * 2u, gScreenDim - 1u);
        float4 posQ = gPosW[qFull];
        float4 normQ = gTerminalNorm[qFull];
        if (posQ.w > 0.5f && normQ.w > 0.f && distance(posQ.xyz, rPos) <= 4.0f && dot(normalize(normQ.xyz), rGeoN) >= 0.35f)
        {
            DiReservoir rq = gMidReservoirsIn[qHalf.y * gDiDim.x + qHalf.x];
            float rqM = getResM(rq);
            if (rqM > 0.f)
            {
                float mq = min(rqM, 3.0f);
                mSpat += mq;
                float3 dirQ, liQ; float tMaxQ;
                if (rq.W > 0.f && evalReservoirLightAtPoint(rPos, rq, dirQ, tMaxQ, liQ))
                {
                    float cosQ = dot(dirQ, rGeoN);
                    float3 irradQ = liQ * max(0.f, cosQ);
                    float pHatQ = luminance(irradQ);
                    if (cosQ > 0.f && pHatQ > 1e-20f && isfinite(pHatQ))
                    {
                        float mqEff = computeEffectiveNeighborM(mq, rq.sourcePhat, pHatQ);
                        float wq = mqEff * pHatQ * rq.W;
                        wSpatSum += wq;
                        if (sampleNext1D(sg) * wSpatSum < wq)
                        {
                            bestSpatPhat = pHatQ;
                            bestSpatIrrad = irradQ;
                            bestSpatDir = dirQ;
                            bestSpatT = tMaxQ;
                        }
                    }
                }
            }
        }
    }

    float3 spatIrrad = 0.f;
    if (wSpatSum > 0.f && bestSpatPhat > 1e-20f && traceBounce0Shadow(rayOrigin, bestSpatDir, bestSpatT))
        spatIrrad = (wSpatSum / bestSpatPhat) * bestSpatIrrad;

    float mTot = mSelf + mSpat;
    if (mTot > 0.f)
        totalIrrad += (selfIrrad + spatIrrad) / mTot;
    return clampHdrFirefly(totalIrrad, 16.0f);
}
#endif

#if HRENDER_DETERMINISTIC_ANALYTIC_ONLY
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
#endif

// Pass 1 (1/2-res 960x540 in Stochastic GI mode; Full-res in Deterministic Analytic mode):
// Initial Canonical MIS Candidate Generation + Visibility Check + Primary Temporal Reservoir Merge
[numthreads(8, 8, 1)]
void csInitialAndTemporalDI(uint3 id : SV_DispatchThreadID)
{
#if HRENDER_DETERMINISTIC_ANALYTIC_ONLY
    if (any(id.xy >= gScreenDim)) return;
    if (gEnableDirect == 0u)
    {
        gDirectOut[id.xy] = 0.f;
#if HRENDER_FRESNEL_REFLECTION
        gReflDirectOut[id.xy] = 0.f;
#endif
        return;
    }
    UniformSampleGenerator sg = UniformSampleGenerator(id.xy, gFrameSeed);
    uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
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
#else
    if (any(id.xy >= gDiDim)) return;
    uint linearIdx = id.y * gDiDim.x + id.x;

    if (gEnableDirect == 0u)
    {
        gMidReservoirsOut[linearIdx] = makeEmptyReservoir();
        return;
    }

    uint2 srcPx = min(id.xy * 2u, gScreenDim - 1u);
    UniformSampleGenerator sg = UniformSampleGenerator(id.xy, gFrameSeed);

    FastPbrSurface s;
    if (!loadFastPbrSurface(srcPx, s))
    {
        gMidReservoirsOut[linearIdx] = makeEmptyReservoir();
        return;
    }

    bool isPrimary = gCameraPath[srcPx].x < 1.5f;
    bool isDynSurf = (gSceneDynamic != 0u) || s.isDynamicGeom;

    // Static pose & static surface hold (active only once reservoirs warmed to M_max):
    // maintains exact dynamic/static estimator equivalence (zero 1/N drift, zero idle boiling)
    if (gStaticHold != 0u && !isDynSurf)
    {
        DiReservoir rHold = gPrevReservoirs[linearIdx];
        if (getResM(rHold) > 0.f && (((rHold.kindAndId & kDiPrimaryBit) != 0u) == isPrimary))
        {
            gMidReservoirsOut[linearIdx] = rHold;
            return;
        }
    }

    // Probe temporal reservoir availability first; detect spatially coherent frustum-entry border tiles (prevUv out of [0,1))
    bool hasTemporalMatch = false;
    bool offscreenEntry = (gTemporalValid == 0u);
    DiReservoir rPrevMatched = makeEmptyReservoir();
    float mPrevMatched = 0.f;
    if (gTemporalValid != 0u)
    {
        float2 mvec = gMVec[srcPx];
        if (!all(isfinite(mvec))) mvec = 0.f;
        float2 prevUv = (float2(srcPx) + 0.5f) / float2(gScreenDim) + mvec;
        offscreenEntry = any(prevUv < 0.f) || any(prevUv >= 1.f);
        if (!offscreenEntry)
        {
            int2 basePx = int2(floor((prevUv * float2(gScreenDim) - 0.5f) * 0.5f));
            float halfFoot = s.footprint * 2.0f;
            if (isPrimary)
            {
                uint currInst = s.instanceID + 1u;
                float grazingScale = rcp(max(abs(dot(s.geoN, s.V)), 0.12f));
                float planeLimit = max(2.5f * halfFoot, 0.025f);
                float worldLimit = s.isFoliage
                    ? max(14.0f * halfFoot * min(grazingScale, 3.f), 0.22f)
                    : max(3.5f * halfFoot * grazingScale, 0.08f);
                int2 bestQ = int2(-1, -1);
                float bestDist2 = 1e30f;
                [unroll] for (uint k = 0u; k < 4u; ++k)
                {
                    int2 q = clamp(basePx + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gDiDim) - 1);
                    float4 pPos = gPrevPosW[q];
                    float4 pNI  = gPrevNormInst[q];
                    uint pInst = pNI.w > 0.5f ? uint(pNI.w + 0.5f) : 0u;
                    if (pPos.w <= 0.5f || pInst != currInst) continue;
                    if (!s.isFoliage)
                    {
                        if (dot(pNI.xyz, s.geoN) < 0.85f) continue;
                        if (abs(dot(s.posW - pPos.xyz, s.geoN)) > planeLimit) continue;
                    }
                    else if (dot(pNI.xyz, s.geoN) < -0.15f) continue;

                    float d2 = dot(s.posW - pPos.xyz, s.posW - pPos.xyz);
                    if ((isDynSurf || d2 <= worldLimit * worldLimit) && d2 < bestDist2)
                    {
                        bestDist2 = d2;
                        bestQ = q;
                    }
                }
                if (bestQ.x >= 0)
                {
                    DiReservoir rPrev = gPrevReservoirs[uint(bestQ.y) * gDiDim.x + uint(bestQ.x)];
                    float prevM = getResM(rPrev);
                    if ((rPrev.kindAndId & kDiPrimaryBit) != 0u && prevM > 0.f)
                    {
                        hasTemporalMatch = true;
                        rPrevMatched = rPrev;
                        mPrevMatched = min(prevM, isDynSurf ? 3.f : 17.f);
                    }
                }
            }
            else if (!isDynSurf)
            {
                // Parallax-tolerant 3x3 3D coplanar search for refracted (!isPrimary) surfaces behind glass panes
                int2 bestQG = int2(-1, -1);
                float bestDist2G = 1e30f;
                float bestMG = 0.f;
                [unroll] for (int dy = -1; dy <= 1; ++dy)
                {
                    [unroll] for (int dx = -1; dx <= 1; ++dx)
                    {
                        int2 q = clamp(basePx + int2(dx, dy), int2(0), int2(gDiDim) - 1);
                        float4 pPos = gPrevPosW[q];
                        float4 pNI  = gPrevNormInst[q];
                        if (pPos.w <= 0.5f || pNI.w > -0.5f) continue;
                        float3 diffG = pPos.xyz - s.posW;
                        float d2G = dot(diffG, diffG);
                        if (d2G > 0.04f || dot(pNI.xyz, s.geoN) < 0.85f || abs(dot(diffG, s.geoN)) > 0.03f) continue;
                        DiReservoir rCand = gPrevReservoirs[uint(q.y) * gDiDim.x + uint(q.x)];
                        float cM = getResM(rCand);
                        if ((rCand.kindAndId & kDiPrimaryBit) == 0u && cM > 0.f && d2G < bestDist2G)
                        {
                            bestDist2G = d2G;
                            bestMG = cM;
                            bestQG = q;
                        }
                    }
                }
                if (bestQG.x >= 0)
                {
                    hasTemporalMatch = true;
                    rPrevMatched = gPrevReservoirs[uint(bestQG.y) * gDiDim.x + uint(bestQG.x)];
                    mPrevMatched = min(bestMG, 13.f);
                }
            }
        }
    }

    // Stabilize low-temporal-history glossy cylinders (lampposts) and cutout foliage during camera motion via 3D world-cell seed lock
    if (gCameraMoved != 0u && !isDynSurf && (s.isFoliage || s.roughness < 0.28f) && (!hasTemporalMatch || mPrevMatched < 4.0f))
    {
        float lockFoot = s.isFoliage ? max(s.footprint * 18.0f, 0.08f) : max(s.footprint * 2.5f, 0.02f);
        sg = UniformSampleGenerator(makeWorldCoherentSeed(s.posW, lockFoot), 0x9e3779b9u);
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

    const bool hasWarmTemporal = hasTemporalMatch && (mPrevMatched >= 4.0f) && !offscreenEntry;
    const uint M_env = hasEnv ? (offscreenEntry ? 2u : 1u) : 0u;
    const uint M_emi = hasEmissive ? (offscreenEntry ? max(gRisCandidates, 6u) : (hasWarmTemporal ? 1u : min(gRisCandidates, 2u))) : 0u;
    const bool useBsdfMis = (hasEnv || hasEmissive) && isPrimary && !s.isFoliage && s.roughness < 0.12f && any(s.specF0 > 0.015f);

    float3 rayOrigin = computeRayOrigin(s.posW, s.geoN);
    DiReservoir chosen = makeEmptyReservoir();
    float wSum = 0.f;
    float chosenPhat = 0.f;
    bool chosenVisible = false;

    // 1A. Non-directional Analytic Proposals
    if (nonDirCount > 0u)
    {
        bool enumAll = nonDirCount <= 12u;
        uint mAna = enumAll ? nonDirCount : 3u;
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
            if (sampleLight(s.posW, light, sg, ls) && dot(ls.dir, s.geoN) > 0.f && any(ls.Li > 0.f))
            {
                float invPick = enumAll ? 1.f : (float(nonDirCount) / float(mAna));
                DiReservoir cand = makeEmptyReservoir();
                if (ls.pdf > 0.f)
                {
                    float dist2 = max(kDiMinDist2, ls.distance * ls.distance);
                    cand.kindAndId = kDiKindAreaPt;
                    cand.posOrDir = s.posW + ls.dir * max(1e-3f, ls.distance);
                    cand.packedLe = packHdrRgbE8(ls.Li * dist2);
                    cand.packedNorm = 0xFFFFFFFFu;
                }
                else
                {
                    cand.kindAndId = kDiKindAnalytic | ((pickedIdx & 0xFFFFu) << 2u);
                    cand.posOrDir = light.posW;
                }
                float3 dummyC, dummyDir; float dummyT;
                float pHat = evalReservoirTargetFast(s, cand, dummyC, dummyDir, dummyT);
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

    // 1B. Sky EnvMap Proposals (1 importance proposal + 1 upward-tilted 4x4 stratified canyon-zenith proposal)
#if HRENDER_USE_ENVMAP_SAMPLER
    const uint numCosine = (isPrimary && !s.isFoliage && !useBsdfMis) ? 1u : 0u;
    const float3 nUp = normalize(s.geoN + float3(0.f, 0.85f, 0.f));
    [loop] for (uint me = 0u; me < M_env + numCosine; ++me)
    {
        EnvMapSample els;
        bool valid;
        if (me < M_env)
        {
            valid = gEnvMapSampler.sample(sampleNext2D(sg), els) && els.pdf > 1e-7f;
        }
        else
        {
            UniformSampleGenerator rotation = UniformSampleGenerator(id.xy >> 2u, gFrameSeed ^ 0x1bc776f5u);
            float2 strataOff = float2(id.x & 3u, id.y & 3u) * 0.25f;
            float2 xi = frac(strataOff + sampleNext2D(rotation) * 0.25f);
            float3 t = normalize(cross(abs(nUp.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0), nUp));
            float angle = M_2PI * xi.x;
            els.dir = sqrt(1.f - xi.y) * nUp + sqrt(xi.y) * (cos(angle) * t + sin(angle) * cross(nUp, t));
            els.pdf = gEnvMapSampler.evalPdf(els.dir);
            els.Le  = gScene.envMap.eval(els.dir);
            valid   = true;
        }
        if (valid && dot(els.dir, s.geoN) > 0.f)
        {
            float3 fCos = evalFastPbrBrdfCos(s, els.dir);
            float3 contrib = fCos * els.Le;
            float pHat = luminance(contrib);
            if (pHat > 1e-20f && all(isfinite(contrib)))
            {
                float bsdfPdf = useBsdfMis ? evalFastGgxPdf(s, els.dir) : 0.f;
                float upCosPdf = (numCosine > 0u) ? (max(0.f, dot(nUp, els.dir)) * M_1_PI) : 0.f;
                float denom = float(M_env) * els.pdf + bsdfPdf + float(numCosine) * upCosPdf;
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
            if (gEmissiveSampler.sampleLight(s.posW, s.geoN, true, sg, tls) && tls.pdf > 1e-7f && dot(tls.dir, s.geoN) > 0.f)
            {
                float rawCosY = dot(tls.normalW, -tls.dir);
                if (rawCosY > 1e-4f)
                {
                    float effCosY = max(rawCosY, kDiMinCosY);
                    float effDist2 = max(tls.distance * tls.distance, kDiMinDist2);
                    float3 Le = tls.Le * gEmissiveScale;
                    float3 fCos = evalFastPbrBrdfCos(s, tls.dir);
                    float pHatOmega = luminance(fCos * Le);
                    float pHatA = pHatOmega * (effCosY / effDist2);
                    if (pHatOmega > 1e-20f && pHatA > 1e-20f && isfinite(pHatA))
                    {
                        float bsdfPdf = useBsdfMis ? evalFastGgxPdf(s, tls.dir) : 0.f;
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

    // 1D. Sharp GGX Specular BSDF Proposal
#if HRENDER_USE_ENVMAP_SAMPLER || HRENDER_USE_EMISSIVE_SAMPLER
    if (useBsdfMis)
    {
        float3 bsWo;
        float bsPdf;
        if (sampleFastGgxLobe(s, sampleNext2D(sg), bsWo, bsPdf))
        {
            float maxRayDist = hasEnv ? kMaxLightDistance : 28.0f;
            Ray bRay = Ray(rayOrigin, bsWo, 1e-4f, maxRayDist);
            SceneRayQuery<1> rq;
            float bHitT = 0.f;
            HitInfo bHit = rq.traceRay(bRay, bHitT, RAY_FLAG_NONE, 0xffu);
            if (!bHit.isValid())
            {
#if HRENDER_USE_ENVMAP_SAMPLER
                if (hasEnv)
                {
                    float3 Le = gScene.envMap.eval(bsWo);
                    float3 fCos = evalFastPbrBrdfCos(s, bsWo);
                    float pHat = luminance(fCos * Le);
                    if (pHat > 1e-20f && isfinite(pHat))
                    {
                        float envPdf = gEnvMapSampler.evalPdf(bsWo);
                        float denom = float(M_env) * envPdf + bsPdf;
                        float wi = denom > 1e-12f ? (pHat / denom) : 0.f;
                        if (wi > 0.f && isfinite(wi))
                        {
                            wSum += wi;
                            if (sampleNext1D(sg) * wSum < wi)
                            {
                                chosen = makeEmptyReservoir();
                                chosen.kindAndId = kDiKindEnv;
                                chosen.posOrDir = bsWo;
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
                        float rawCosY = dot(bv.faceNormalW, -bsWo);
                        if (any(Le > 1e-6f) && rawCosY > 1e-4f)
                        {
                            float effCosY = max(rawCosY, kDiMinCosY);
                            float effDist2 = max(bHitT * bHitT, kDiMinDist2);
                            float3 fCos = evalFastPbrBrdfCos(s, bsWo);
                            float pHatOmega = luminance(fCos * Le);
                            float pHatA = pHatOmega * (effCosY / effDist2);
                            if (pHatOmega > 1e-20f && pHatA > 1e-20f && isfinite(pHatA))
                            {
                                TriangleLightHit tlh;
                                tlh.triangleIndex = triIdx;
                                tlh.posW = bv.posW;
                                tlh.normalW = bv.faceNormalW;
                                float bvhPdf = gEmissiveSampler.evalPdf(s.posW, s.geoN, true, tlh);
                                float denom = float(M_emi) * bvhPdf + bsPdf;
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

    setResM(chosen, 1.f);
    chosen.W = (chosenPhat > 1e-20f && wSum > 0.f) ? (wSum / chosenPhat) : 0.f;
    chosen.sourcePhat = chosenPhat;
    if (chosen.W > 0.f && !chosenVisible)
    {
        float3 dir0, li0; float tMax0;
        if (!evalReservoirLightAtPoint(s.posW, chosen, dir0, tMax0, li0) ||
            !traceBounce0Shadow(rayOrigin, dir0, tMax0))
        {
            chosen.W = 0.f;
        }
    }

    // 2. Merge Validated Temporal Reservoir
    if (hasTemporalMatch && mPrevMatched > 0.f)
    {
        float wMerge = 1.f * chosenPhat * chosen.W;
        float mSum = 1.f + mPrevMatched;
        if (rPrevMatched.W > 0.f)
        {
            float3 dummyC, dirP; float tMaxP;
            float pHatP = evalReservoirTargetFast(s, rPrevMatched, dummyC, dirP, tMaxP);
            bool visOk = pHatP > 1e-20f;
            bool needVisCheck = !isPrimary || isDynSurf || s.isFoliage || ((rPrevMatched.kindAndId & 3u) == kDiKindAreaPt);
            if (visOk && needVisCheck)
                visOk = traceBounce0Shadow(rayOrigin, dirP, tMaxP);
            if (visOk)
            {
                float mPrevEff = computeEffectiveNeighborM(mPrevMatched, rPrevMatched.sourcePhat, pHatP);
                float wp = mPrevEff * pHatP * rPrevMatched.W;
                wMerge += wp;
                if (sampleNext1D(sg) * wMerge < wp)
                {
                    chosen = rPrevMatched;
                    chosenPhat = pHatP;
                }
            }
        }
        setResM(chosen, mSum);
        chosen.W = (chosenPhat > 1e-20f && wMerge > 0.f) ? (wMerge / (mSum * chosenPhat)) : 0.f;
        chosen.sourcePhat = chosenPhat;
    }

    if (isPrimary) chosen.kindAndId |= kDiPrimaryBit;
    else chosen.kindAndId &= ~kDiPrimaryBit;
    gMidReservoirsOut[linearIdx] = chosen;
#endif
}

// Pass 2 (1/2-res 960x540): Inward-Reflected Spatial Reservoir Reuse + Exact Rao-Blackwellized Demodulated Stochastic DI Shading
[numthreads(8, 8, 1)]
void csSpatialReuseAndShadeDI(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDiDim)) return;
    uint linearIdx = id.y * gDiDim.x + id.x;

    if (gEnableDirect == 0u)
    {
        gStochDiOut[id.xy] = 0.f;
        gCurrPosOut[id.xy] = 0.f;
        gCurrNormInstOut[id.xy] = 0.f;
        gCurrReservoirsOut[linearIdx] = makeEmptyReservoir();
        return;
    }

    uint2 srcPx = min(id.xy * 2u, gScreenDim - 1u);
    UniformSampleGenerator sg = UniformSampleGenerator(id.xy, gFrameSeed ^ 0x85ebca6bu);

    FastPbrSurface s;
    if (loadFastPbrSurface(srcPx, s))
    {
        bool isPrimary = gCameraPath[srcPx].x < 1.5f;
        float encodedInst = float(s.instanceID + 1u) * (isPrimary ? 1.f : -1.f);
        gCurrPosOut[id.xy] = float4(s.posW, 1.f);
        gCurrNormInstOut[id.xy] = float4(s.geoN, encodedInst);

        DiReservoir r = gMidReservoirsIn[linearIdx];
        float rM = max(1.f, getResM(r));
        float3 rayOrigin = computeRayOrigin(s.posW, s.geoN);

        float3 bestContrib = 0.f, bestDir = 0.f; float bestT = 0.f;
        float bestPhat = (r.W > 0.f) ? evalReservoirTargetFast(s, r, bestContrib, bestDir, bestT) : 0.f;
        float centerW = (bestPhat > 1e-20f && r.W > 0.f) ? r.W : 0.f;
        if (centerW > 0.f && gStaticHold != 0u)
        {
            if (!traceBounce0Shadow(rayOrigin, bestDir, bestT))
                centerW = 0.f;
        }

        float mSpat        = 0.f;
        float wSpatSum     = 0.f;
        float sBestPhat    = 0.f;
        float3 sBestContrib= 0.f;
        float3 sBestDir    = 0.f;
        float sBestT       = 0.f;
        bool  sBestNeedVis = true;

        float2 mvec = gMVec[srcPx];
        if (!all(isfinite(mvec))) mvec = 0.f;
        float2 prevPx = ((float2(srcPx) + 0.5f) + mvec * float2(gScreenDim)) * 0.5f;
        float2 inwardShiftPx = 0.f;
        if (prevPx.x < 0.f) inwardShiftPx.x = min(-prevPx.x + 2.f, 18.f);
        else if (prevPx.x >= float(gDiDim.x)) inwardShiftPx.x = -min(prevPx.x - float(gDiDim.x) + 3.f, 18.f);
        if (prevPx.y < 0.f) inwardShiftPx.y = min(-prevPx.y + 2.f, 18.f);
        else if (prevPx.y >= float(gDiDim.y)) inwardShiftPx.y = -min(prevPx.y - float(gDiDim.y) + 3.f, 18.f);

        float baseAngle = interleavedGradientNoise(id.xy, gFrameSeed) * M_2PI;

        if (isPrimary)
        {
            bool lowHistoryEdge = (rM < 2.5f) || (centerW <= 0.f) || any(abs(inwardShiftPx) > 0.5f);
            uint numTaps = lowHistoryEdge ? 4u : 2u;
            float maxRadPx = lowHistoryEdge ? 4.5f : 2.8f;
            float planeTol = max(3.5f * s.footprint, 0.025f);

            [loop] for (uint tap = 0u; tap < numTaps; ++tap)
            {
                float ang = baseAngle + float(tap) * (M_2PI / float(max(1u, numTaps)));
                float xiR = interleavedGradientNoise(id.xy + uint2(tap * 17u, tap * 31u), gFrameSeed);
                bool fineLocalTap = (tap < 1u) && all(abs(inwardShiftPx) < 0.5f);
                float rad = fineLocalTap ? (1.0f + 1.0f * xiR) : (1.5f + (maxRadPx - 1.5f) * xiR);
                float2 rawQ = float2(id.xy) + (fineLocalTap ? 0.f : inwardShiftPx) + float2(cos(ang), sin(ang)) * rad;
                int2 q = reflectScreenPixel(int2(round(rawQ)), gDiDim);
                if (all(q == int2(id.xy))) continue;

                uint2 qFull = min(uint2(q) * 2u, gScreenDim - 1u);
                float4 posQ = gPosW[qFull];
                float4 normQ = gTerminalNorm[qFull];
                if (posQ.w <= 0.5f || normQ.w <= 0.f) continue;
                float3 nQ = normalize(normQ.xyz);
                if (s.isFoliage)
                {
                    uint2 qSurf = gTerminalSurf[qFull];
                    if (qSurf.x != s.instanceID || dot(nQ, s.geoN) < -0.15f || distance(posQ.xyz, s.posW) > max(16.0f * s.footprint, 0.25f)) continue;
                }
                else
                {
                    if (dot(nQ, s.geoN) < 0.88f || abs(dot(posQ.xyz - s.posW, s.geoN)) > planeTol) continue;
                }

                DiReservoir rq = gMidReservoirsIn[uint(q.y) * gDiDim.x + uint(q.x)];
                float rqM = getResM(rq);
                if ((rq.kindAndId & kDiPrimaryBit) == 0u || rqM <= 0.f) continue;
                float mq = min(rqM, 6.f);
                mSpat += mq;
                if (rq.W <= 0.f) continue;

                float3 contribQ, dirQ; float tMaxQ;
                float pHatQ = evalReservoirTargetFast(s, rq, contribQ, dirQ, tMaxQ);
                if (pHatQ <= 1e-20f) continue;

                float mqEff = computeEffectiveNeighborM(mq, rq.sourcePhat, pHatQ);
                float wq = mqEff * pHatQ * rq.W;
                wSpatSum += wq;
                if (sampleNext1D(sg) * wSpatSum < wq)
                {
                    sBestPhat    = pHatQ;
                    sBestContrib = contribQ;
                    sBestDir     = dirQ;
                    sBestT       = tMaxQ;
                    bool sameFlatEnv = !lowHistoryEdge && !s.isFoliage && ((rq.kindAndId & 3u) == kDiKindEnv) &&
                                       (dot(nQ, s.geoN) >= 0.96f) && (distance(posQ.xyz, s.posW) <= max(6.0f * s.footprint, 0.03f));
                    sBestNeedVis = !sameFlatEnv;
                }
            }
        }
        else
        {
            int2 pinPx = int2(id.xy);
            float2 pinUv;
            if (projectWorldToUv(s.posW, pinUv))
                pinPx = reflectScreenPixel(int2(pinUv * float2(gDiDim)), gDiDim);

            [unroll] for (uint tap = 0u; tap < 3u; ++tap)
            {
                int2 q;
                if (tap == 0u)
                    q = pinPx;
                else
                {
                    float ang = baseAngle + float(tap - 1u) * M_PI;
                    float rad = 1.5f + 4.0f * interleavedGradientNoise(id.xy + uint2(tap * 13u, tap * 29u), gFrameSeed);
                    float2 rawQ = float2(id.xy) + inwardShiftPx * 0.5f + float2(cos(ang), sin(ang)) * rad;
                    q = reflectScreenPixel(int2(round(rawQ)), gDiDim);
                }
                if (all(q == int2(id.xy))) continue;

                uint2 qFull = min(uint2(q) * 2u, gScreenDim - 1u);
                float4 posQ = gPosW[qFull];
                float4 normQ = gTerminalNorm[qFull];
                if (posQ.w <= 0.5f || normQ.w <= 0.f || distance(posQ.xyz, s.posW) > 0.85f) continue;
                if (dot(normalize(normQ.xyz), s.geoN) < 0.85f || abs(dot(posQ.xyz - s.posW, s.geoN)) > 0.05f) continue;

                DiReservoir rq = gMidReservoirsIn[uint(q.y) * gDiDim.x + uint(q.x)];
                float rqM = getResM(rq);
                if (rqM <= 0.f) continue;
                float mq = min(rqM, 4.0f);
                mSpat += mq;
                if (rq.W <= 0.f) continue;

                float3 contribQ, dirQ; float tMaxQ;
                float pHatQ = evalReservoirTargetFast(s, rq, contribQ, dirQ, tMaxQ);
                if (pHatQ <= 1e-20f) continue;

                float mqEff = computeEffectiveNeighborM(mq, rq.sourcePhat, pHatQ);
                float wq = mqEff * pHatQ * rq.W;
                wSpatSum += wq;
                if (sampleNext1D(sg) * wSpatSum < wq)
                {
                    sBestPhat    = pHatQ;
                    sBestContrib = contribQ;
                    sBestDir     = dirQ;
                    sBestT       = tMaxQ;
                    sBestNeedVis = true;
                }
            }
        }

        float mSum = rM + mSpat;
        float3 rbWeightedContrib = 0.f;
        if (centerW > 0.f)
            rbWeightedContrib += (rM * centerW) * bestContrib;
        if (wSpatSum > 0.f && sBestPhat > 1e-20f && (!sBestNeedVis || traceBounce0Shadow(rayOrigin, sBestDir, sBestT)))
            rbWeightedContrib += (wSpatSum / sBestPhat) * sBestContrib;

        DiReservoir rOut = r;
        rOut.W = centerW;
        rOut.sourcePhat = bestPhat;
        setResM(rOut, min(rM, isPrimary ? 18.f : 14.f));
        if (isPrimary) rOut.kindAndId |= kDiPrimaryBit;
        else rOut.kindAndId &= ~kDiPrimaryBit;
        gCurrReservoirsOut[linearIdx] = rOut;

        float3 stochDirect = (mSum > 0.f) ? (rbWeightedContrib / mSum) : 0.f;
        float stochCap = isPrimary ? lerp(6.0f, 36.0f, saturate((mSum - 1.f) * 0.2f)) : lerp(4.0f, 12.0f, saturate((mSum - 1.f) * 0.25f));
        stochDirect = clampHdrFirefly(stochDirect, stochCap);

        float3 demodAlb = max(s.diffAlbedo + s.specF0, float3(0.035f));
        float filtBlend = s.isFoliage ? 0.42f : saturate((s.roughness - 0.09f) * 5.0f);
        float normRelief = (!s.isFoliage && filtBlend > 0.20f) ? clamp(0.5f + 0.5f * dot(s.N, s.geoN), 0.45f, 1.0f) : 1.0f;
        float signedBlend = isPrimary ? (filtBlend + 1e-4f) : -(filtBlend + 1e-4f);
        gStochDiOut[id.xy] = float4(stochDirect / (demodAlb * normRelief), signedBlend);
    }
    else
    {
        gCurrPosOut[id.xy] = 0.f;
        gCurrNormInstOut[id.xy] = 0.f;
        gCurrReservoirsOut[linearIdx] = makeEmptyReservoir();
        gStochDiOut[id.xy] = 0.f;
    }
}
#endif // !HRENDER_DI_FILTER_ONLY

// Pass 3 (1/2-res 960x540): 3-Pass Demodulated Coplanar Manifold Filter (steps = 1 -> 3 -> 8 half-res = 49x49 full-res reach)
void evalStochDiNeighborTap(
    int2 q, float wSpatial, bool isPriP, bool isFolP, uint instP,
    float3 posP, float3 geoNP, float pxPitchP, float3 viewDirP, float cosViewP, uint stepScale,
    inout float3 sumRgb, inout float wSum)
{
    if (any(q < 0) || any(q >= int2(gDiDim)))
        return;

    float4 qVal = gStochDiIn[q];
    if (!all(isfinite(qVal)))
        return;
    bool isPriQ = (qVal.a >= 0.f);
    if (isPriP != isPriQ)
        return;

    uint2 qFull = min(uint2(q) * 2u, gScreenDim - 1u);
    float4 tnQ4 = gTerminalNorm[qFull];
    if (tnQ4.w <= 0.f || !all(isfinite(tnQ4.xyz)))
        return;

    float3 geoNQ = normalize(tnQ4.xyz);
    float nd = dot(geoNP, geoNQ);
    if (nd <= (isFolP ? -0.15f : 0.89f))
        return;

    float4 posQ4 = gPosW[qFull];
    if (posQ4.w <= 0.5f || !all(isfinite(posQ4.xyz)))
        return;

    uint2 surfQ = gTerminalSurf[qFull];
    bool isFolQ = (surfQ.y & 0x80000000u) != 0u;
    if (isFolP != isFolQ)
        return;

    float3 d = posQ4.xyz - posP;
    float d2 = dot(d, d);
    float wGeom = 0.f;

    if (isFolP)
    {
        if (surfQ.x != instP) return;
        float dViewF = dot(d, viewDirP);
        float dEff2F = max(0.f, d2 - 0.85f * dViewF * dViewF);
        float sigF = clamp(2.4f * pxPitchP * float(stepScale), 0.015f, max(0.065f, 12.0f * pxPitchP));
        if (dEff2F > 9.f * sigF * sigF) return;
        float uNF = 0.35f + 0.65f * saturate(0.5f + 0.5f * nd);
        wGeom = exp(-dEff2F / (2.f * sigF * sigF)) * uNF;
    }
    else
    {
        float uN = saturate((nd - 0.89f) / 0.11f);
        float sigW = max(2.8f * pxPitchP * float(stepScale), 0.008f);
        float dView = dot(d, viewDirP);
        float dEff2 = max(0.f, d2 - (1.f - cosViewP * cosViewP) * dView * dView);
        if (dEff2 > 10.f * sigW * sigW || d2 > max(32.f * sigW * sigW, 0.22f))
            return;

        float dLen = sqrt(d2);
        float sinHalf = sqrt(max(0.f, 0.5f * (1.f - min(1.f, nd))));
        float planeErr = max(0.f, max(abs(dot(d, geoNP)), abs(dot(d, geoNQ))) - 1.05f * dLen * sinHalf);
        float sigP = clamp(1.25f * pxPitchP * sqrt(float(stepScale)), 0.0025f, 0.014f);
        if (planeErr > 3.0f * sigP) return;

        float wInst = (surfQ.x == instP || stepScale <= 3u) ? 1.f : 0.30f;

        wGeom = (uN * uN) * exp(-dEff2 / (2.f * sigW * sigW)) * exp(-(planeErr * planeErr) / (2.f * sigP * sigP)) * wInst;
    }

    float w = wSpatial * wGeom;
    sumRgb += w * max(0.f, qVal.rgb);
    wSum   += w;
}

[numthreads(8, 8, 1)]
void csFilterStochasticDI(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDiDim)) return;
    uint2 srcPx = min(id.xy * 2u, gScreenDim - 1u);

    float4 pos4 = gPosW[srcPx];
    float4 tn4  = gTerminalNorm[srcPx];
    if (gEnableDirect == 0u || pos4.w <= 0.5f || tn4.w <= 0.f || !all(isfinite(pos4.xyz)) || !all(isfinite(tn4.xyz)))
    {
        gStochDiOut[id.xy] = 0.f;
        return;
    }

    float4 center4 = gStochDiIn[id.xy];
    bool isPrimary = (center4.a >= 0.f);
    float3 centerDemod = all(isfinite(center4.rgb)) ? max(0.f, center4.rgb) : 0.f;
    float filtBlend = saturate(abs(center4.a) - 1e-4f);
    float signedBlend = isPrimary ? (filtBlend + 1e-4f) : -(filtBlend + 1e-4f);

    if (filtBlend <= 1e-3f)
    {
        gStochDiOut[id.xy] = float4(centerDemod, isPrimary ? 5e-5f : -5e-5f);
        return;
    }

    float3 posP = pos4.xyz;
    float3 geoNP = normalize(tn4.xyz);
    uint2 surf2 = gTerminalSurf[srcPx];
    bool isFolP = (surf2.y & 0x80000000u) != 0u;
    uint instP = surf2.x;

    float3 toCam = gCameraPos - posP;
    float camDist = max(0.12f, length(toCam));
    float3 viewDirP = toCam / camDist;
    float pxPitch = 2.0f * max(camDist * max(gPixelWorldScale, 5e-4f), 0.0015f);
    float cosView = max(0.22f, abs(dot(geoNP, viewDirP)));

    uint effStep = (gDiFilterStep == 1u) ? 1u : ((gDiFilterStep == 2u) ? 2u : 6u);
    static const float kw[3] = { 0.25f, 0.5f, 0.25f };
    float3 neighRgb = 0.f;
    float neighW = 0.f;

    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            if (dx == 0 && dy == 0) continue;
            int2 q = int2(id.xy) + int2(dx, dy) * int(effStep);
            evalStochDiNeighborTap(
                q, kw[dx + 1] * kw[dy + 1], isPrimary, isFolP, instP,
                posP, geoNP, pxPitch, viewDirP, cosView, effStep, neighRgb, neighW);
        }
    }

    if (effStep >= 3u && neighW < 0.22f)
    {
        int hs = max(1, int(effStep) / 2);
        static const int2 kExtra[4] = { int2(2, 1), int2(-2, -1), int2(1, 2), int2(-1, -2) };
        [unroll] for (uint e = 0u; e < 4u; ++e)
        {
            evalStochDiNeighborTap(
                int2(id.xy) + kExtra[e] * hs, 0.10f, isPrimary, isFolP, instP,
                posP, geoNP, pxPitch, viewDirP, cosView, effStep, neighRgb, neighW);
        }
    }

    if (neighW >= 0.12f)
    {
        float neighLum = luminance(neighRgb / neighW);
        float cLum = luminance(centerDemod);
        float maxLum = neighLum * 2.2f + 0.25f;
        if (cLum > maxLum && cLum > 1e-6f)
            centerDemod *= (maxLum / cLum);
    }

    float3 filtered = (0.25f * centerDemod + neighRgb) / (0.25f + neighW);
    float3 outDemod = lerp(centerDemod, filtered, filtBlend);
    gStochDiOut[id.xy] = float4(outDemod, signedBlend);
}

#if !HRENDER_DI_FILTER_ONLY
// Pass 4 (Full-res 1920x1080): Exact Per-Pixel Directional Sun Shadow + Normal-Mapped PBR + Coplanar Bilateral Stochastic DI Upsample
[numthreads(8, 8, 1)]
void csCompositeFullResDI(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gScreenDim)) return;

#if HRENDER_FRESNEL_REFLECTION
    if (gEnableDirect != 0u)
    {
        float4 rPos = gReflPosW[id.xy];
        if (rPos.w > 0.5f && all(isfinite(rPos.xyz)))
        {
            float4 rNorm = gReflNormal[id.xy];
            if (rNorm.w > 0.f && all(isfinite(rNorm.xyz)))
            {
                UniformSampleGenerator sgRefl = UniformSampleGenerator(id.xy, gFrameSeed ^ 0x85ebca6bu);
                gReflDirectOut[id.xy] = float4(evalStochasticReflIrrad(id.xy, rPos.xyz, normalize(rNorm.xyz), sgRefl), 1.f);
            }
            else gReflDirectOut[id.xy] = 0.f;
        }
        else gReflDirectOut[id.xy] = 0.f;
    }
    else
    {
        gReflDirectOut[id.xy] = 0.f;
    }
#endif

    FastPbrSurface s;
    if (gEnableDirect == 0u || !loadFastPbrSurface(id.xy, s))
    {
        gDirectOut[id.xy] = 0.f;
        return;
    }

    bool isPrimary = gCameraPath[id.xy].x < 1.5f;
    float3 sunDirect = evalDeterministicDirectionalFast(s);

    float3 toCam = gCameraPos - s.posW;
    float camDist = max(0.12f, length(toCam));
    float3 viewDir = toCam / camDist;
    float halfPitch = 2.0f * max(camDist * max(gPixelWorldScale, 5e-4f), 0.0015f);
    float cosView = max(0.22f, abs(dot(s.geoN, viewDir)));

    // Half-res texel q sits at full-res pixel 2*q:
    // - (even, even) pixels coincide identically with q = id.xy >> 1 (1 texture fetch, 0 geometry tests!)
    // - (odd, even) / (even, odd) pixels only evaluate 2 non-zero bilinear taps instead of 4!
    uint2 parity = id.xy & 1u;
    int2 b = int2(id.xy >> 1u);
    float3 sumDemod = 0.f;
    float wSum = 0.f;

    if (parity.x == 0u && parity.y == 0u)
    {
        float4 qVal = gStochDiIn[clamp(b, int2(0), int2(gDiDim) - 1)];
        if (all(isfinite(qVal)) && ((qVal.a >= 0.f) == isPrimary))
        {
            sumDemod = max(0.f, qVal.rgb);
            wSum = 1.f;
        }
    }
    else
    {
        float2 f = float2(parity) * 0.5f;
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            float wBilin = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
            if (wBilin > 1e-4f)
            {
                int2 q = clamp(b + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gDiDim) - 1);
                evalStochDiNeighborTap(q, wBilin, isPrimary, s.isFoliage, s.instanceID, s.posW, s.geoN, halfPitch, viewDir, cosView, 1u, sumDemod, wSum);
            }
        }
    }

    if (wSum <= 1e-5f)
    {
        int2 c = clamp(int2((id.xy + 1u) >> 1u), int2(0), int2(gDiDim) - 1);
        [unroll] for (int dy = -1; dy <= 1; ++dy)
        {
            [unroll] for (int dx = -1; dx <= 1; ++dx)
            {
                int2 q = clamp(c + int2(dx, dy), int2(0), int2(gDiDim) - 1);
                evalStochDiNeighborTap(q, 1.f, isPrimary, s.isFoliage, s.instanceID, s.posW, s.geoN, halfPitch * 1.4f, viewDir, cosView, 2u, sumDemod, wSum);
            }
        }
        if (wSum <= 1e-5f)
        {
            // Sub-pixel 1px bevel/wire hemisphere fallback so thin features never drop sky illumination
            [unroll] for (int dy = -1; dy <= 1; ++dy)
            {
                [unroll] for (int dx = -1; dx <= 1; ++dx)
                {
                    int2 q = clamp(c + int2(dx, dy), int2(0), int2(gDiDim) - 1);
                    float4 qVal = gStochDiIn[q];
                    uint2 qFull = min(uint2(q) * 2u, gScreenDim - 1u);
                    float4 tnQ4 = gTerminalNorm[qFull];
                    float4 posQ4 = gPosW[qFull];
                    if (all(isfinite(qVal)) && ((qVal.a >= 0.f) == isPrimary) && posQ4.w > 0.5f && tnQ4.w > 0.f)
                    {
                        float nd = dot(s.geoN, normalize(tnQ4.xyz));
                        if (nd > 0.20f && distance(posQ4.xyz, s.posW) <= max(6.0f * halfPitch, 0.35f))
                        {
                            float w = nd * nd;
                            sumDemod += w * max(0.f, qVal.rgb);
                            wSum += w;
                        }
                    }
                }
            }
        }
    }

    float3 outDemod = (wSum > 1e-6f) ? (sumDemod / wSum) : 0.f;
    float3 demodAlb = max(s.diffAlbedo + s.specF0, float3(0.035f));
    float filtBlendFull = s.isFoliage ? 0.42f : saturate((s.roughness - 0.09f) * 5.0f);
    float normReliefFull = (!s.isFoliage && filtBlendFull > 0.20f) ? clamp(0.5f + 0.5f * dot(s.N, s.geoN), 0.45f, 1.0f) : 1.0f;
    float maxRad = isPrimary ? 64.f : 12.f;
    gDirectOut[id.xy] = float4(clampHdrFirefly(sunDirect + outDemod * (demodAlb * normReliefFull), maxRad), 1.f);
}
#endif
