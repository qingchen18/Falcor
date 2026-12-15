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
    bool   isPrimary;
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
    float4x4 gPrevViewProj;
    float3   gCameraPos;
    uint     gDiFilterStep;
    uint     gDiFilterFinal;
    uint     gNonDirAnalyticCount;
    uint     gHasSingleDirSun;
    float3   gSingleSunDir;
    float3   gSingleSunLi;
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
Texture2D<float4>               gCurrPosIn;
Texture2D<float4>               gCurrNormInstIn;
Texture2D<float4>               gDiStochHistIn;
RWTexture2D<float4>             gStochDiOut;
RWTexture2D<float4>             gDiStochHistOut;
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

uint2 makeWorldCoherentSeed(float3 posW, float radialScale)
{
    int expCell = clamp(int(floor(log2(max(radialScale, 8e-4f)))), -10, -1);
    float invCell = exp2(-float(expCell));
    int3 q = int3(floor(posW * invCell));
    uint hx = (uint(q.x) * 73856093u) ^ (uint(q.y) * 19349663u) ^ (uint(expCell + 16) * 2654435761u);
    uint hy = (uint(q.z) * 83492791u) ^ (uint(q.x + q.y) * 2246822519u);
    hx ^= hx >> 15u; hx *= 0x85ebca6bu; hx ^= hx >> 13u;
    hy ^= hy >> 15u; hy *= 0xc2b2ae35u; hy ^= hy >> 13u;
    return uint2(hx, hy);
}

float computeViewInvariantLockScale(float3 posW, bool isFol)
{
    float3 snappedCam = round(gCameraPos * 0.125f) * 8.f;
    float anchorDist = max(0.6f, length(posW - snappedCam));
    float baseCell = anchorDist * max(gPixelWorldScale, 5e-4f);
    return isFol ? max(baseCell * 20.0f, 0.10f) : max(baseCell * 5.0f, 0.022f);
}

float3 computeFastPbrDemodAlbedo(const FastPbrSurface s)
{
    if (s.isFoliage)
        return max(s.diffAlbedo + s.specF0, float3(0.035f));
    float NoV = saturate(dot(s.N, s.V));
    const float4 c0 = float4(-1.0f, -0.0275f, -0.572f, 0.022f);
    const float4 c1 = float4(1.0f, 0.0425f, 1.04f, -0.04f);
    float4 r = s.roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28f * NoV)) * r.x + r.y;
    float2 ab = clamp(float2(-1.04f, 1.04f) * a004 + r.zw, 0.0f, 1.0f);
    float f90 = saturate(50.0f * max(s.specF0.x, max(s.specF0.y, s.specF0.z)));
    float3 rSpec = saturate(s.specF0 * ab.x + f90 * ab.y);
    return max(s.diffAlbedo * (1.0f - rSpec) + rSpec, float3(0.035f));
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
    s.isPrimary = (gCameraPath[pixel].x < 1.5f);

    if (s.isPrimary)
    {
        float3 toCam = gCameraPos - s.posW;
        float d2 = dot(toCam, toCam);
        s.V = (d2 > 1e-12f) ? (toCam * rsqrt(d2)) : s.geoN;
    }
    else
    {
        float3 viewW = gViewWorld[pixel].xyz;
        float vLen = length(viewW);
        s.V = vLen > 1e-6f ? (viewW / vLen) : normalize(gCameraPos - s.posW);
    }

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
    if (gAnalyticCount == 0u)
        return 0.f;
    if (gHasSingleDirSun != 0u)
    {
        if (dot(gSingleSunDir, s.geoN) <= 0.f)
            return 0.f;
        float3 contrib = evalFastPbrBrdfCos(s, gSingleSunDir) * gSingleSunLi;
        if (!any(contrib > 0.f) || !all(isfinite(contrib)))
            return 0.f;
        return traceBounce0Shadow(computeRayOrigin(s.posW, s.geoN), gSingleSunDir, kMaxLightDistance) ? contrib : 0.f;
    }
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

    DiReservoir candAnaEnv = makeEmptyReservoir();
    float wSumAnaEnv = 0.f;
    float pHatAnaEnv = 0.f;
    float3 irradAnaEnv = 0.f;

    float2 rPinUv;
    bool hasRPin = projectWorldToUv(rPos, rPinUv);
    if (hasRPin)
    {
        float2 gHalf = rPinUv * float2(gDiDim) - 0.5f;
        int2 bHalf = int2(floor(gHalf));
        float2 fHalf = clamp(gHalf - float2(bHalf), 0.f, 1.f);
        float3 sumOnScreen = 0.f;
        float wOnScreen = 0.f;
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            int2 qH = clamp(bHalf + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gDiDim) - 1);
            float4 qVal = gStochDiIn[qH];
            if (!all(isfinite(qVal)) || qVal.a < 0.f) continue;
            uint2 qF = min(uint2(qH) * 2u, gScreenDim - 1u);
            float4 posQ = gPosW[qF];
            float4 normQ = gTerminalNorm[qF];
            if (posQ.w <= 0.5f || normQ.w <= 0.f) continue;
            uint pf0 = asuint(gCompactMat[qF].w);
            uint maxF0u = max(pf0 & 255u, max((pf0 >> 8u) & 255u, (pf0 >> 16u) & 255u));
            if (maxF0u > 64u) continue;
            float3 nQ = normalize(normQ.xyz);
            if (dot(nQ, rGeoN) < 0.84f) continue;
            float3 dQ = rPos - posQ.xyz;
            if (abs(dot(dQ, rGeoN)) > 0.08f || dot(dQ, dQ) > 0.36f) continue;
            float wB = ((k & 1u) ? fHalf.x : (1.f - fHalf.x)) * ((k & 2u) ? fHalf.y : (1.f - fHalf.y));
            float w = max(wB, 0.05f);
            sumOnScreen += w * max(0.f, qVal.rgb);
            wOnScreen += w;
        }
        if (wOnScreen >= 0.20f)
            return clampHdrFirefly(totalIrrad + (sumOnScreen / wOnScreen) * M_PI, 16.0f);
    }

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
                        wSumAnaEnv += wi;
                        if (sampleNext1D(sg) * wSumAnaEnv < wi)
                        {
                            candAnaEnv = cand;
                            pHatAnaEnv = pHat;
                            irradAnaEnv = irrad;
                        }
                    }
                }
            }
        }
    }

    DiReservoir candUpR = makeEmptyReservoir();
    float wSumUpR = 0.f, pHatUpR = 0.f;
    float3 irradUpR = 0.f;
#if HRENDER_USE_ENVMAP_SAMPLER
    {
        float upLiftR = 1.15f * smoothstep(-0.55f, 0.05f, rGeoN.y);
        const float3 nUpR = normalize(rGeoN + float3(0.f, upLiftR, 0.f));
        const uint mEnv = 3u;
        const uint mUpR = 3u;
        [unroll] for (uint me = 0u; me < mEnv; ++me)
        {
            EnvMapSample els;
            float cosTh = 0.f;
            if (gEnvMapSampler.sample(sampleNext2D(sg), els) && els.pdf > 1e-7f && (cosTh = dot(els.dir, rGeoN)) > 0.f)
            {
                float3 irrad = els.Le * cosTh;
                float pHat = luminance(irrad);
                float upPdf = max(0.f, dot(nUpR, els.dir)) * M_1_PI;
                float denom = float(mEnv) * els.pdf + float(mUpR) * upPdf;
                float wi = (denom > 1e-12f) ? (pHat / denom) : 0.f;
                if (wi > 0.f && isfinite(wi))
                {
                    wSumAnaEnv += wi;
                    if (sampleNext1D(sg) * wSumAnaEnv < wi)
                    {
                        candAnaEnv = makeEmptyReservoir();
                        candAnaEnv.kindAndId = kDiKindEnv;
                        candAnaEnv.posOrDir = els.dir;
                        candAnaEnv.packedLe = packHdrRgbE8(els.Le);
                        pHatAnaEnv = pHat;
                        irradAnaEnv = irrad;
                    }
                }
            }
        }

        float3 tUp = normalize(cross(abs(nUpR.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0), nUpR));
        float3 bUp = cross(nUpR, tUp);
        uint quadR = (pixel.x & 1u) | ((pixel.y & 1u) << 1u);
        [unroll] for (uint mu = 0u; mu < mUpR; ++mu)
        {
            float2 uR = sampleNext2D(sg);
            float2 xiUp = float2(
                frac((float(mu) + uR.x) / float(mUpR) + 0.25f * float(quadR)),
                clamp(frac(uR.y + 0.5f * float((quadR ^ mu) & 1u)), 1e-4f, 0.9999f));
            float angUp = M_2PI * xiUp.x;
            float3 dirUp = sqrt(1.f - xiUp.y) * nUpR + sqrt(xiUp.y) * (cos(angUp) * tUp + sin(angUp) * bUp);
            float cosUp = dot(dirUp, rGeoN);
            if (cosUp > 0.f)
            {
                float3 leUp = gScene.envMap.eval(dirUp);
                float3 irradU = leUp * cosUp;
                float pHatU = luminance(irradU);
                float envPdfU = gEnvMapSampler.evalPdf(dirUp);
                float upPdfU = max(0.f, dot(nUpR, dirUp)) * M_1_PI;
                float denomU = float(mEnv) * envPdfU + float(mUpR) * upPdfU;
                float wiU = (denomU > 1e-12f) ? (pHatU / denomU) : 0.f;
                if (wiU > 0.f && isfinite(wiU))
                {
                    wSumUpR += wiU;
                    if (sampleNext1D(sg) * wSumUpR < wiU)
                    {
                        candUpR.kindAndId = kDiKindEnv;
                        candUpR.posOrDir = dirUp;
                        candUpR.packedLe = packHdrRgbE8(leUp);
                        pHatUpR = pHatU;
                        irradUpR = irradU;
                    }
                }
            }
        }
    }
#endif

    float3 emiReflIrrad = 0.f;
#if HRENDER_USE_EMISSIVE_SAMPLER
    if (!gScene.lightCollection.isEmpty())
    {
        // Two independent stratified 4-candidate LightBVH groups with near-field distance regularization
        // and world-anchored seeding suppress [0 <-> 16] single-filament speckle lottery on curved glass jars.
        const uint kEmiGroups = 2u;
        const uint mEmiPerGrp = 4u;
        [unroll] for (uint g = 0u; g < kEmiGroups; ++g)
        {
            DiReservoir candEmiR = makeEmptyReservoir();
            float wSumEmiR = 0.f, pHatEmiR = 0.f;
            float3 irradEmiR = 0.f;
            [loop] for (uint mi = 0u; mi < mEmiPerGrp; ++mi)
            {
                TriangleLightSample tls;
                float cosTh = 0.f;
                if (gEmissiveSampler.sampleLight(rPos, rGeoN, true, sg, tls) && tls.pdf > 1e-7f && (cosTh = dot(tls.dir, rGeoN)) > 0.f)
                {
                    float rawCosY = dot(tls.normalW, -tls.dir);
                    if (rawCosY > 1e-4f)
                    {
                        float effCosY = max(rawCosY, kDiMinCosY);
                        float effDist2 = max(tls.distance * tls.distance, 0.08f);
                        float3 Le = tls.Le * gEmissiveScale;
                        float3 irradA = Le * (cosTh * effCosY / effDist2);
                        float pHatA = luminance(irradA);
                        float wi = min(luminance(Le * cosTh) / (float(mEmiPerGrp) * tls.pdf), 1.6f);
                        if (wi > 0.f && pHatA > 1e-20f && isfinite(wi))
                        {
                            wSumEmiR += wi;
                            if (sampleNext1D(sg) * wSumEmiR < wi)
                            {
                                candEmiR = makeEmptyReservoir();
                                candEmiR.kindAndId = kDiKindAreaPt;
                                candEmiR.posOrDir = tls.posW;
                                candEmiR.packedLe = packHdrRgbE8(Le);
                                candEmiR.packedNorm = packOctNorm(tls.normalW);
                                pHatEmiR = pHatA;
                                irradEmiR = irradA;
                            }
                        }
                    }
                }
            }
            if (wSumEmiR > 0.f && pHatEmiR > 1e-20f)
            {
                float3 dirE, liE; float tMaxE;
                if (evalReservoirLightAtPoint(rPos, candEmiR, dirE, tMaxE, liE) && traceBounce0Shadow(rayOrigin, dirE, tMaxE))
                    emiReflIrrad += ((wSumEmiR / pHatEmiR) * irradEmiR) * (1.f / float(kEmiGroups));
            }
        }
    }
#endif

    float3 selfIrrad = emiReflIrrad;
    if (wSumAnaEnv > 0.f && pHatAnaEnv > 1e-20f)
    {
        float3 dir0, li0; float tMax0;
        if (evalReservoirLightAtPoint(rPos, candAnaEnv, dir0, tMax0, li0) && traceBounce0Shadow(rayOrigin, dir0, tMax0))
            selfIrrad += (wSumAnaEnv / pHatAnaEnv) * irradAnaEnv;
    }
    if (wSumUpR > 0.f && pHatUpR > 1e-20f)
    {
        if (traceBounce0Shadow(rayOrigin, candUpR.posOrDir, kMaxLightDistance))
            selfIrrad += (wSumUpR / pHatUpR) * irradUpR;
    }

    totalIrrad += selfIrrad;
    return clampHdrFirefly(totalIrrad, 3.0f);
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
    float3 viewW;
    if (gCameraPath[pixel].x < 1.5f)
    {
        viewW = normalize(gCameraPos - v.posW);
    }
    else
    {
        float3 rawVw = gViewWorld[pixel].xyz;
        float viewLen = length(rawVw);
        viewW = viewLen > 1e-6f ? (rawVw / viewLen) : normalize(gCameraPos - v.posW);
    }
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

    bool isPrimary = s.isPrimary;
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
    float refrShiftG = 0.f;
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
                    ? max(24.0f * halfFoot * min(grazingScale, 3.f), 0.65f)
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
                if (bestQ.x < 0)
                {
                    int2 centerPx = int2(round((prevUv * float2(gScreenDim) - 0.5f) * 0.5f));
                    [unroll] for (int dy = -1; dy <= 1; ++dy)
                    {
                        [unroll] for (int dx = -1; dx <= 1; ++dx)
                        {
                            int2 q = clamp(centerPx + int2(dx, dy), int2(0), int2(gDiDim) - 1);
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
                        mPrevMatched = min(prevM, isDynSurf ? 3.f : 15.f);
                    }
                }
            }
            else if (!isDynSurf)
            {
                // Exact 3D prevViewProj reprojection for flat architectural shop glass (!isPrimary) first,
                // falling back to outer-surface mvec search for curved refractive water waves (WaterBox).
                float grazingScaleG = min(rcp(max(abs(dot(s.geoN, s.V)), 0.12f)), 5.f);
                float maxDistG = max(3.5f * halfFoot * grazingScaleG, 0.24f);
                float maxDist2G = maxDistG * maxDistG;
                float maxPlaneG = max(2.2f * halfFoot, 0.04f);

                int2 bestQG = int2(-1, -1);
                float bestDist2G = 1e30f;
                float bestMG = 0.f;

                float2 currUvG = (float2(srcPx) + 0.5f) / float2(gScreenDim);
                float4 prevHG = mul(gPrevViewProj, float4(s.posW, 1.f));
                float4 currHG = mul(gViewProj, float4(s.posW, 1.f));
                if (all(isfinite(prevHG)) && prevHG.w > 1e-5f)
                {
                    float3 prevNdcG = prevHG.xyz / prevHG.w;
                    float2 prevUvPin = prevNdcG.xy * float2(0.5f, -0.5f) + 0.5f;
                    if (all(isfinite(currHG)) && currHG.w > 1e-5f)
                    {
                        float2 currUvPin = (currHG.xy / currHG.w) * float2(0.5f, -0.5f) + 0.5f;
                        refrShiftG = length((currUvPin - currUvG) * float2(gScreenDim));
                        if (refrShiftG > 3.5f)
                            prevUvPin = (refrShiftG > 6.0f) ? prevUv : (prevUvPin + (currUvG - currUvPin));
                    }
                    if (prevNdcG.z >= 0.f && prevNdcG.z <= 1.f && all(prevUvPin >= 0.f) && all(prevUvPin < 1.f))
                    {
                        int2 pinPx = int2(round((prevUvPin * float2(gScreenDim) - 0.5f) * 0.5f));
                        [unroll] for (int dy = -1; dy <= 1; ++dy)
                        {
                            [unroll] for (int dx = -1; dx <= 1; ++dx)
                            {
                                int2 q = clamp(pinPx + int2(dx, dy), int2(0), int2(gDiDim) - 1);
                                float4 pPos = gPrevPosW[q];
                                float4 pNI  = gPrevNormInst[q];
                                if (pPos.w <= 0.5f || pNI.w > -0.5f) continue;
                                float3 diffG = pPos.xyz - s.posW;
                                float d2G = dot(diffG, diffG);
                                if (d2G > maxDist2G || dot(pNI.xyz, s.geoN) < 0.85f || abs(dot(diffG, s.geoN)) > maxPlaneG) continue;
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
                    }
                }

                [unroll] for (int ring = 1; ring <= 2; ++ring)
                {
                    if (bestQG.x >= 0) break;
                    [loop] for (int dy = -ring; dy <= ring; ++dy)
                    {
                        [loop] for (int dx = -ring; dx <= ring; ++dx)
                        {
                            if (ring == 2 && abs(dx) <= 1 && abs(dy) <= 1) continue;
                            int2 q = clamp(basePx + int2(dx, dy), int2(0), int2(gDiDim) - 1);
                            float4 pPos = gPrevPosW[q];
                            float4 pNI  = gPrevNormInst[q];
                            if (pPos.w <= 0.5f || pNI.w > -0.5f) continue;
                            float3 diffG = pPos.xyz - s.posW;
                            float d2G = dot(diffG, diffG);
                            if (d2G > maxDist2G || dot(pNI.xyz, s.geoN) < 0.85f || abs(dot(diffG, s.geoN)) > maxPlaneG) continue;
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

    if (!isPrimary && !isDynSurf && !hasTemporalMatch && gSceneDynamic == 0u && refrShiftG > 6.0f)
        sg = UniformSampleGenerator(id.xy & 3u, 0x9e3779b9u);

    uint nonDirCount = gNonDirAnalyticCount;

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
    const bool useBsdfMis = (hasEnv || hasEmissive) && isPrimary && !s.isFoliage && s.roughness < 0.12f && any(s.specF0 > 0.015f);
    const uint M_up = hasEnv ? (s.isFoliage ? 2u : ((isPrimary && !useBsdfMis && !(hasWarmTemporal && mPrevMatched >= 6.0f)) ? 2u : 1u)) : 0u;
    const uint K_emiGroups = hasEmissive ? (isPrimary ? 1u : 2u) : 0u;
    const uint M_emiGrp = hasEmissive
        ? ((isPrimary && hasWarmTemporal && mPrevMatched >= 8.0f) ? 1u : (hasWarmTemporal ? 2u : min(max(gRisCandidates >> 1u, 2u), 4u)))
        : 0u;

    float3 rayOrigin = computeRayOrigin(s.posW, s.geoN);

    // Pre-sample sharp GGX specular BSDF ray once so its hit feeds Stream 1A (Sky) or Stream 2 Group 0 (Emissive) cleanly.
    bool hasBsdfEnvCand = false, hasBsdfEmiCand = false;
    DiReservoir bsdfCand = makeEmptyReservoir();
    float bsdfPhat = 0.f, bsdfWi = 0.f;
#if HRENDER_USE_ENVMAP_SAMPLER || HRENDER_USE_EMISSIVE_SAMPLER
    float upLift = s.isFoliage ? 1.55f : (1.15f * smoothstep(-0.55f, 0.05f, s.geoN.y));
    const float3 nUp = normalize(s.geoN + float3(0.f, upLift, 0.f));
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
                        float upCosPdf = (M_up > 0u) ? (max(0.f, dot(nUp, bsWo)) * M_1_PI) : 0.f;
                        float denom = float(M_env) * envPdf + bsPdf + float(M_up) * upCosPdf;
                        float wi = denom > 1e-12f ? (pHat / denom) : 0.f;
                        if (wi > 0.f && isfinite(wi))
                        {
                            hasBsdfEnvCand = true;
                            bsdfCand.kindAndId = kDiKindEnv;
                            bsdfCand.posOrDir = bsWo;
                            bsdfCand.packedLe = packHdrRgbE8(Le);
                            bsdfPhat = pHat;
                            bsdfWi = wi;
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
                                float denom = float(M_emiGrp) * bvhPdf + bsPdf;
                                float wi = denom > 1e-12f ? min(pHatOmega / denom, 8.0f) : 0.f;
                                if (wi > 0.f && isfinite(wi))
                                {
                                    hasBsdfEmiCand = true;
                                    bsdfCand.kindAndId = kDiKindAreaPt;
                                    bsdfCand.posOrDir = bv.posW;
                                    bsdfCand.packedLe = packHdrRgbE8(Le);
                                    bsdfCand.packedNorm = packOctNorm(bv.faceNormalW);
                                    bsdfPhat = pHatA;
                                    bsdfWi = wi;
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

    // =========================================================================
    // Stream 1A: EnvMap + Non-Directional Analytic (visibility-verified independently
    // from Canyon-Zenith Sky via Balance-Heuristic MIS so occluded horizon EnvMap
    // rays never steal or zero out open zenith sky light in narrow street canyons!)
    // =========================================================================
    DiReservoir candEnv = makeEmptyReservoir();
    float wSumEnv = 0.f;
    float pHatEnv = 0.f;
    bool visEnv = false;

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
                    wSumEnv += wi;
                    if (sampleNext1D(sg) * wSumEnv < wi)
                    {
                        candEnv = cand;
                        pHatEnv = pHat;
                        visEnv = false;
                    }
                }
            }
        }
    }

#if HRENDER_USE_ENVMAP_SAMPLER
    [loop] for (uint me = 0u; me < M_env; ++me)
    {
        EnvMapSample els;
        if (gEnvMapSampler.sample(sampleNext2D(sg), els) && els.pdf > 1e-7f && dot(els.dir, s.geoN) > 0.f)
        {
            float3 fCos = evalFastPbrBrdfCos(s, els.dir);
            float3 contrib = fCos * els.Le;
            float pHat = luminance(contrib);
            if (pHat > 1e-20f && all(isfinite(contrib)))
            {
                float bsdfPdf = useBsdfMis ? evalFastGgxPdf(s, els.dir) : 0.f;
                float upCosPdf = (M_up > 0u) ? (max(0.f, dot(nUp, els.dir)) * M_1_PI) : 0.f;
                float denom = float(M_env) * els.pdf + bsdfPdf + float(M_up) * upCosPdf;
                float wi = denom > 1e-12f ? (pHat / denom) : 0.f;
                if (wi > 0.f && isfinite(wi))
                {
                    wSumEnv += wi;
                    if (sampleNext1D(sg) * wSumEnv < wi)
                    {
                        candEnv = makeEmptyReservoir();
                        candEnv.kindAndId = kDiKindEnv;
                        candEnv.posOrDir = els.dir;
                        candEnv.packedLe = packHdrRgbE8(els.Le);
                        pHatEnv = pHat;
                        visEnv = false;
                    }
                }
            }
        }
    }
    if (hasBsdfEnvCand)
    {
        wSumEnv += bsdfWi;
        if (sampleNext1D(sg) * wSumEnv < bsdfWi)
        {
            candEnv = bsdfCand;
            pHatEnv = bsdfPhat;
            visEnv = true;
        }
    }
#endif

    float wValidEnv = 0.f;
    if (wSumEnv > 0.f && pHatEnv > 1e-20f)
    {
        bool okEnv = visEnv;
        if (!okEnv)
        {
            float3 dirS, liS; float tMaxS;
            okEnv = evalReservoirLightAtPoint(s.posW, candEnv, dirS, tMaxS, liS) &&
                    traceBounce0Shadow(rayOrigin, dirS, tMaxS);
        }
        if (okEnv)
            wValidEnv = wSumEnv;
    }

    // =========================================================================
    // Stream 1B: Spatiotemporally Blue-Noise-Stratified Canyon-Zenith Sky
    // Neighboring 2x2 texels cover all 4 sky quadrants every frame with zero world-cube clumping!
    // =========================================================================
    DiReservoir candUp = makeEmptyReservoir();
    float wSumUp = 0.f;
    float pHatUp = 0.f;
    float wValidUp = 0.f;
#if HRENDER_USE_ENVMAP_SAMPLER
    if (M_up > 0u)
    {
        float3 tUp = normalize(cross(abs(nUp.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0), nUp));
        float3 bUp = cross(nUp, tUp);
        uint quad2x2 = (id.x & 1u) | ((id.y & 1u) << 1u);
        [loop] for (uint mu = 0u; mu < M_up; ++mu)
        {
            float2 uUp = sampleNext2D(sg);
            float xiX = frac((float(mu) + uUp.x) / float(M_up) + 0.25f * float(quad2x2));
            float xiY = clamp(frac(uUp.y + 0.5f * float((quad2x2 ^ mu) & 1u)), 1e-4f, 0.9999f);
            float2 xi = float2(xiX, xiY);
            float angle = M_2PI * xi.x;
            float3 dirU = sqrt(1.f - xi.y) * nUp + sqrt(xi.y) * (cos(angle) * tUp + sin(angle) * bUp);
            if (dot(dirU, s.geoN) > 0.f)
            {
                float3 leU = gScene.envMap.eval(dirU);
                float3 fCos = evalFastPbrBrdfCos(s, dirU);
                float3 contrib = fCos * leU;
                float pHat = luminance(contrib);
                if (pHat > 1e-20f && all(isfinite(contrib)))
                {
                    float envPdf = gEnvMapSampler.evalPdf(dirU);
                    float bsdfPdf = useBsdfMis ? evalFastGgxPdf(s, dirU) : 0.f;
                    float upCosPdf = max(0.f, dot(nUp, dirU)) * M_1_PI;
                    float denom = float(M_env) * envPdf + bsdfPdf + float(M_up) * upCosPdf;
                    float wi = denom > 1e-12f ? (pHat / denom) : 0.f;
                    if (wi > 0.f && isfinite(wi))
                    {
                        wSumUp += wi;
                        if (sampleNext1D(sg) * wSumUp < wi)
                        {
                            candUp = makeEmptyReservoir();
                            candUp.kindAndId = kDiKindEnv;
                            candUp.posOrDir = dirU;
                            candUp.packedLe = packHdrRgbE8(leU);
                            pHatUp = pHat;
                        }
                    }
                }
            }
        }
        if (wSumUp > 0.f && pHatUp > 1e-20f)
        {
            if (traceBounce0Shadow(rayOrigin, candUp.posOrDir, kMaxLightDistance))
                wValidUp = wSumUp;
        }
    }
#endif

    // =========================================================================
    // Stream 2: 2 Independent Pre-Visibility Emissive Mesh BVH Mini-Groups
    // =========================================================================
    DiReservoir candEmi = makeEmptyReservoir();
    float wValidEmi = 0.f;
    float pHatEmi = 0.f;
#if HRENDER_USE_EMISSIVE_SAMPLER
    if (hasEmissive)
    {
        float wiCap = isPrimary ? (s.isFoliage ? 5.0f : 8.0f) : 3.0f;
        [loop] for (uint grp = 0u; grp < K_emiGroups; ++grp)
        {
            DiReservoir candG = makeEmptyReservoir();
            float wSumG = 0.f;
            float pHatG = 0.f;
            bool visG = false;
            bool grpHasBsdf = (grp == 0u) && useBsdfMis;

            [loop] for (uint mi = 0u; mi < M_emiGrp; ++mi)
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
                            float bsdfPdf = grpHasBsdf ? evalFastGgxPdf(s, tls.dir) : 0.f;
                            float denom = float(M_emiGrp) * tls.pdf + bsdfPdf;
                            float wi = denom > 1e-12f ? min(pHatOmega / denom, wiCap) : 0.f;
                            if (wi > 0.f && isfinite(wi))
                            {
                                wSumG += wi;
                                if (sampleNext1D(sg) * wSumG < wi)
                                {
                                    candG = makeEmptyReservoir();
                                    candG.kindAndId = kDiKindAreaPt;
                                    candG.posOrDir = tls.posW;
                                    candG.packedLe = packHdrRgbE8(Le);
                                    candG.packedNorm = packOctNorm(tls.normalW);
                                    pHatG = pHatA;
                                    visG = false;
                                }
                            }
                        }
                    }
                }
            }
            if (grp == 0u && hasBsdfEmiCand)
            {
                wSumG += bsdfWi;
                if (sampleNext1D(sg) * wSumG < bsdfWi)
                {
                    candG = bsdfCand;
                    pHatG = bsdfPhat;
                    visG = true;
                }
            }

            if (wSumG > 0.f && pHatG > 1e-20f)
            {
                bool okG = visG;
                if (!okG)
                {
                    float3 dirG, liG; float tMaxG;
                    okG = evalReservoirLightAtPoint(s.posW, candG, dirG, tMaxG, liG) &&
                          traceBounce0Shadow(rayOrigin, dirG, tMaxG);
                }
                if (okG)
                {
                    float wg = wSumG / float(K_emiGroups);
                    wValidEmi += wg;
                    if (sampleNext1D(sg) * wValidEmi < wg)
                    {
                        candEmi = candG;
                        pHatEmi = pHatG;
                    }
                }
            }
        }
    }
#endif

    // Merge disjoint visibility-verified Stream 1A (Env+Analytic), Stream 1B (Zenith Sky), and Stream 2 (Emissive Mesh)
    DiReservoir chosen = makeEmptyReservoir();
    float chosenPhat = 0.f;
    float wSumValid = 0.f;
    if (wValidEnv > 0.f)
    {
        wSumValid = wValidEnv;
        chosen = candEnv;
        chosenPhat = pHatEnv;
    }
    if (wValidUp > 0.f)
    {
        wSumValid += wValidUp;
        if (sampleNext1D(sg) * wSumValid < wValidUp)
        {
            chosen = candUp;
            chosenPhat = pHatUp;
        }
    }
    if (wValidEmi > 0.f)
    {
        wSumValid += wValidEmi;
        if (sampleNext1D(sg) * wSumValid < wValidEmi)
        {
            chosen = candEmi;
            chosenPhat = pHatEmi;
        }
    }

    setResM(chosen, 1.f);
    chosen.W = (chosenPhat > 1e-20f && wSumValid > 0.f) ? (wSumValid / chosenPhat) : 0.f;
    chosen.sourcePhat = chosenPhat;

    // 2. Merge Visibility-Verified Temporal Reservoir (exact shadow check prevents stale unoccluded sky leaking under doorway lintels/cornices)
    if (hasTemporalMatch && mPrevMatched > 0.f)
    {
        float wMerge = 1.f * chosenPhat * chosen.W;
        float mSum = 1.f + mPrevMatched;
        if (rPrevMatched.W > 0.f)
        {
            float3 dummyC, dirP; float tMaxP;
            float pHatP = evalReservoirTargetFast(s, rPrevMatched, dummyC, dirP, tMaxP);
            bool visOk = (pHatP > 1e-20f) && traceBounce0Shadow(rayOrigin, dirP, tMaxP);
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
        bool isPrimary = s.isPrimary;
        float encodedInst = float(s.instanceID + 1u) * (isPrimary ? 1.f : -1.f);
        gCurrPosOut[id.xy] = float4(s.posW, s.isFoliage ? 2.f : 1.f);
        gCurrNormInstOut[id.xy] = float4(s.geoN, encodedInst);

        DiReservoir r = gMidReservoirsIn[linearIdx];
        float rM = max(1.f, getResM(r));
        float3 rayOrigin = computeRayOrigin(s.posW, s.geoN);
        uint spatSalt = gFrameSeed;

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

        float baseAngle = interleavedGradientNoise(id.xy, spatSalt) * M_2PI;

        if (isPrimary)
        {
            bool lowHistoryEdge = s.isFoliage || (rM < 2.5f) || (centerW <= 0.f) || any(abs(inwardShiftPx) > 0.5f);
            uint numTaps = (!lowHistoryEdge && rM >= 10.0f) ? 2u : 4u;
            float invNumTapsAngle = (numTaps == 2u) ? M_PI : (M_2PI * 0.25f);
            float maxRadPx = s.isFoliage ? 5.5f : (lowHistoryEdge ? 5.0f : 3.6f);
            float planeTol = max(3.5f * s.footprint, 0.025f);

            [loop] for (uint tap = 0u; tap < numTaps; ++tap)
            {
                float ang = baseAngle + float(tap) * invNumTapsAngle;
                float xiR = interleavedGradientNoise(id.xy + uint2(tap * 17u, tap * 31u), spatSalt);
                bool fineLocalTap = (tap < 2u) && all(abs(inwardShiftPx) < 0.5f);
                float rad = fineLocalTap ? (1.0f + 1.4f * xiR) : (1.8f + (maxRadPx - 1.8f) * xiR);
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
                    if (qSurf.x != s.instanceID || dot(nQ, s.geoN) < -0.15f || distance(posQ.xyz, s.posW) > max(24.0f * s.footprint, 0.45f)) continue;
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
                    sBestNeedVis = true;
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
                    float rad = 1.5f + 4.0f * interleavedGradientNoise(id.xy + uint2(tap * 13u, tap * 29u), spatSalt);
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
        setResM(rOut, min(rM, isPrimary ? 16.f : 14.f));
        if (isPrimary) rOut.kindAndId |= kDiPrimaryBit;
        else rOut.kindAndId &= ~kDiPrimaryBit;
        gCurrReservoirsOut[linearIdx] = rOut;

        float3 stochDirect = (mSum > 0.f) ? (rbWeightedContrib / mSum) : 0.f;
        float stochCap = s.isFoliage
            ? lerp(4.0f, 10.0f, saturate((mSum - 1.f) * 0.2f))
            : (isPrimary ? lerp(6.0f, 28.0f, saturate((mSum - 1.f) * 0.2f)) : lerp(2.5f, 6.5f, saturate((mSum - 1.f) * 0.25f)));
        stochDirect = clampHdrFirefly(stochDirect, stochCap);

        float3 demodAlb = computeFastPbrDemodAlbedo(s);
        float maxF0 = max(s.specF0.x, max(s.specF0.y, s.specF0.z));
        float metalMask = saturate((maxF0 - 0.08f) * 8.f);
        float roughBlend = lerp(0.38f, 0.94f, saturate((s.roughness - 0.14f) * 3.0f));
        float filtBlend = s.isFoliage ? 0.86f : lerp(roughBlend, roughBlend * 0.55f, metalMask);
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

    float4 niQ = gCurrNormInstIn[q];
    if (abs(niQ.w) < 0.5f)
        return;

    float3 geoNQ = niQ.xyz;
    float nd = dot(geoNP, geoNQ);
    if (nd <= (isFolP ? -0.15f : 0.89f))
        return;

    float4 posQ4 = gCurrPosIn[q];
    if (posQ4.w <= 0.5f)
        return;

    bool isFolQ = (posQ4.w > 1.5f);
    if (isFolP != isFolQ)
        return;
    uint instQ = uint(abs(niQ.w) + 0.5f) - 1u;

    float3 d = posQ4.xyz - posP;
    float d2 = dot(d, d);
    float wGeom = 0.f;

    if (isFolP)
    {
        bool sameFolInst = (instQ == instP);
        if (!sameFolInst && (nd < 0.80f || abs(dot(d, geoNP)) > max(1.5f * pxPitchP, 0.04f))) return;
        float dViewF = dot(d, viewDirP);
        float dEff2F = max(0.f, d2 - 0.85f * dViewF * dViewF);
        float sigF = clamp(2.4f * pxPitchP * float(stepScale), 0.015f, max(0.065f, 12.0f * pxPitchP));
        if (dEff2F > 9.f * sigF * sigF) return;
        float uNF = 0.35f + 0.65f * saturate(0.5f + 0.5f * nd);
        wGeom = exp(-dEff2F / (2.f * sigF * sigF)) * uNF * (sameFolInst ? 1.f : 0.45f);
    }
    else
    {
        float uN = saturate((nd - 0.89f) / 0.11f);
        float sigW = max(2.8f * pxPitchP * float(stepScale), 0.008f);
        float dView = dot(d, viewDirP);
        float dEff2 = max(0.f, d2 - (1.f - cosViewP * cosViewP) * dView * dView);
        float maxD2 = max(36.f * sigW * sigW / max(cosViewP * cosViewP, 0.03f), 0.45f);
        if (dEff2 > 10.f * sigW * sigW || d2 > maxD2)
            return;

        float dLen = sqrt(d2);
        float sinHalf = sqrt(max(0.f, 0.5f * (1.f - min(1.f, nd))));
        float planeErr = max(0.f, max(abs(dot(d, geoNP)), abs(dot(d, geoNQ))) - 1.05f * dLen * sinHalf);
        float sigP = clamp(1.25f * pxPitchP * sqrt(float(stepScale)), 0.0025f, 0.014f);
        if (planeErr > 3.0f * sigP) return;

        float wInst = (instQ == instP || stepScale <= 3u) ? 1.f : 0.30f;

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

    float4 pos4 = gCurrPosIn[id.xy];
    float4 ni4  = gCurrNormInstIn[id.xy];
    if (gEnableDirect == 0u || pos4.w <= 0.5f || abs(ni4.w) < 0.5f)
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
    float3 geoNP = ni4.xyz;
    bool isFolP = (pos4.w > 1.5f);
    uint instP = uint(abs(ni4.w) + 0.5f) - 1u;

    float3 toCam = gCameraPos - posP;
    float camDist = max(0.12f, length(toCam));
    float3 viewDirP = toCam / camDist;
    float pxPitch = 2.0f * max(camDist * max(gPixelWorldScale, 5e-4f), 0.0015f);
    float cosView = max(0.06f, abs(dot(geoNP, viewDirP)));

    uint effStep = max(1u, gDiFilterStep);
    static const float kw[3] = { 0.25f, 0.5f, 0.25f };
    float3 neighRgb = 0.f;
    float neighW = 0.f;
    float wHoriz = 0.f, wVert = 0.f;

    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            if (dx == 0 && dy == 0) continue;
            int2 q = int2(id.xy) + int2(dx, dy) * int(effStep);
            float prevW = neighW;
            evalStochDiNeighborTap(
                q, kw[dx + 1] * kw[dy + 1], isPrimary, isFolP, instP,
                posP, geoNP, pxPitch, viewDirP, cosView, effStep, neighRgb, neighW);
            float dw = neighW - prevW;
            if (dy == 0) wHoriz += dw;
            if (dx == 0) wVert  += dw;
        }
    }

    // Targeted 6-tap 1D tangent bridging ONLY at fine steps (effStep <= 3) on true narrow reveals/sills/scissor-gate gaps (neighW < 0.30):
    if (effStep <= 3u && neighW < 0.30f)
    {
        int hs = max(1, int(effStep) / 2);
        int sMul = (effStep == 1u) ? 1 : hs;
        if (wVert >= wHoriz)
        {
            static const int2 kVertTaps[6] = { int2(0, 2), int2(0, -2), int2(0, 3), int2(0, -3), int2(1, 2), int2(-1, -2) };
            [unroll] for (uint e = 0u; e < 6u; ++e)
                evalStochDiNeighborTap(
                    int2(id.xy) + kVertTaps[e] * sMul, 0.18f, isPrimary, isFolP, instP,
                    posP, geoNP, pxPitch, viewDirP, cosView, max(effStep, 2u), neighRgb, neighW);
        }
        else
        {
            static const int2 kHorizTaps[6] = { int2(2, 0), int2(-2, 0), int2(3, 0), int2(-3, 0), int2(2, 1), int2(-2, -1) };
            [unroll] for (uint e = 0u; e < 6u; ++e)
                evalStochDiNeighborTap(
                    int2(id.xy) + kHorizTaps[e] * sMul, 0.18f, isPrimary, isFolP, instP,
                    posP, geoNP, pxPitch, viewDirP, cosView, max(effStep, 2u), neighRgb, neighW);
        }
    }

    // Only clamp extreme singular point-emissive fireflies on Pass 0 (effStep == 1); passes 2, 4, 8 are 100% energy-conserving linear expectation filters!
    if (effStep == 1u && neighW >= 0.12f)
    {
        float neighLum = luminance(neighRgb / neighW);
        float cLum = luminance(centerDemod);
        float maxLum = neighLum * 8.0f + 2.5f;
        if (cLum > maxLum && cLum > 1e-6f)
            centerDemod *= (maxLum / cLum);
    }

    float3 filtered = (0.25f * centerDemod + neighRgb) / (0.25f + neighW);
    float3 outDemod = lerp(centerDemod, filtered, filtBlend);
    gStochDiOut[id.xy] = float4(outDemod, signedBlend);
}

void accumulatePrevStochDiTap(
    int2 q, float wSpatial,
    float3 currPos, float3 currN, float currEncInst, bool isFol,
    float planeTol, float worldTol,
    inout float3 sumDemod, inout float sumM, inout float wSum)
{
    if (any(q < 0) || any(q >= int2(gDiDim)))
        return;
    float4 pPos  = gPrevPosW[q];
    float4 pNI   = gPrevNormInst[q];
    float4 pHist = gDiStochHistIn[q];
    if (pPos.w <= 0.5f || pHist.a < 0.5f || !all(isfinite(pHist)) || abs(pNI.w - currEncInst) > 0.25f)
        return;

    float3 diff = currPos - pPos.xyz;
    float d2 = dot(diff, diff);
    if (d2 > worldTol * worldTol)
        return;

    float nd = dot(pNI.xyz, currN);
    if (isFol)
    {
        if (nd < -0.25f) return;
        float w = max(wSpatial, 1e-3f) * exp(-1.5f * d2 / max(worldTol * worldTol, 1e-5f));
        sumDemod += w * max(0.f, pHist.rgb);
        sumM     += w * clamp(pHist.a, 1.f, 6.5f);
        wSum     += w;
        return;
    }

    if (nd < 0.88f)
        return;
    float dLen = sqrt(d2);
    float sinHalf = sqrt(max(0.f, 0.5f * (1.f - min(1.f, nd))));
    float planeErr = max(0.f, max(abs(dot(diff, currN)), abs(dot(diff, pNI.xyz))) - 1.05f * dLen * sinHalf);
    if (planeErr > planeTol)
        return;

    float uN = saturate((nd - 0.88f) * (1.f / 0.12f));
    float w = max(wSpatial, 1e-3f) * (0.25f + 0.75f * uN * uN) * exp(-1.8f * d2 / max(worldTol * worldTol, 1e-5f));
    sumDemod += w * max(0.f, pHist.rgb);
    sumM     += w * clamp(pHist.a, 1.f, 6.5f);
    wSum     += w;
}

// Pass 3b (1/2-res 960x540): 3D Geometry-Validated Short-Window (M <= 6.5) Demodulated Sky/Emissive DI Stabilizer
// Smooths binary foliage needle occlusion & 1-texel narrow lintel-molding sky flicker without touching 1080p sun shadows or albedo.
[numthreads(8, 8, 1)]
void csTemporalStabilizeStochDI(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDiDim))
        return;

    float4 currVal = gStochDiIn[id.xy];
    float3 currDemod = all(isfinite(currVal.rgb)) ? max(0.f, currVal.rgb) : 0.f;
    float signedBlend = isfinite(currVal.a) ? currVal.a : 0.f;
    float4 currPos4 = gCurrPosIn[id.xy];
    if (gEnableDirect == 0u || currPos4.w <= 0.5f || abs(signedBlend) <= 1e-6f)
    {
        gStochDiOut[id.xy]     = currVal;
        gDiStochHistOut[id.xy] = 0.f;
        return;
    }

    uint2 srcPx = min(id.xy * 2u, gScreenDim - 1u);
    uint2 surf2 = gTerminalSurf[srcPx];
    bool isFol = (surf2.y & 0x80000000u) != 0u;
    bool isDyn = (gSceneDynamic != 0u) || ((surf2.y & 0x40000000u) != 0u);
    float filtBlend = saturate(abs(signedBlend) - 1e-4f);
    float maxM = lerp(1.5f, 6.5f, saturate((filtBlend - 0.25f) * 1.6f));

    if (gTemporalValid == 0u || isDyn || maxM <= 1.05f)
    {
        gStochDiOut[id.xy]     = float4(currDemod, signedBlend);
        gDiStochHistOut[id.xy] = float4(currDemod, 1.f);
        return;
    }

    float4 currNI = gCurrNormInstIn[id.xy];
    float3 currPos = currPos4.xyz;
    float3 currN = normalize(currNI.xyz);
    float currEncInst = currNI.w;

    float camDist = max(0.12f, length(gCameraPos - currPos));
    float3 viewDir = (gCameraPos - currPos) / camDist;
    float cosView = max(0.08f, abs(dot(currN, viewDir)));
    float halfPitch = 2.0f * max(camDist * max(gPixelWorldScale, 5e-4f), 0.0015f);
    float planeTol = max(1.85f * halfPitch, 0.026f);
    float worldTol = isFol ? max(10.0f * halfPitch, 0.50f) : max(3.6f * halfPitch / cosView, 0.085f);

    float3 sumDemod = 0.f;
    float  sumM = 0.f;
    float  wSum = 0.f;

    float2 currUvS = (float2(srcPx) + 0.5f) / float2(gScreenDim);
    float refrShiftStoch = 0.f;
    if (currEncInst < 0.f)
    {
        float4 currH0 = mul(gViewProj, float4(currPos, 1.f));
        if (all(isfinite(currH0)) && currH0.w > 1e-5f)
        {
            float2 currPin0 = (currH0.xy / currH0.w) * float2(0.5f, -0.5f) + 0.5f;
            refrShiftStoch = length((currPin0 - currUvS) * float2(gScreenDim));
        }
    }

    [unroll] for (uint mode = 0u; mode < 2u; ++mode)
    {
        if (mode == 1u && (wSum > 1e-5f || currEncInst > 0.f))
            break;

        float2 prevUv = float2(-1.f, -1.f);
        if (mode == 0u && !(currEncInst < 0.f && refrShiftStoch > 6.0f))
        {
            float4 prevH = mul(gPrevViewProj, float4(currPos, 1.f));
            if (all(isfinite(prevH)) && prevH.w > 1e-5f)
            {
                float3 prevNdc = prevH.xyz / prevH.w;
                if (prevNdc.z >= 0.f && prevNdc.z <= 1.f)
                {
                    float2 prevPinUv = prevNdc.xy * float2(0.5f, -0.5f) + 0.5f;
                    if (currEncInst < 0.f && refrShiftStoch > 3.5f)
                    {
                        float4 currH = mul(gViewProj, float4(currPos, 1.f));
                        if (all(isfinite(currH)) && currH.w > 1e-5f)
                        {
                            float2 currPinUv = (currH.xy / currH.w) * float2(0.5f, -0.5f) + 0.5f;
                            prevPinUv = prevPinUv + (currUvS - currPinUv);
                        }
                    }
                    prevUv = prevPinUv;
                }
            }
        }
        else
        {
            float2 mv = gMVec[srcPx];
            if (all(isfinite(mv)))
                prevUv = currUvS + mv;
        }

        if (any(prevUv < 0.f) || any(prevUv >= 1.f))
            continue;

        float2 g = prevUv * float2(gDiDim) - 0.5f;
        int2 b = int2(floor(g));
        float2 f = clamp(g - float2(b), 0.f, 1.f);
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            int2 q = b + int2(int(k & 1u), int(k >> 1u));
            float wB = ((k & 1u) ? f.x : (1.f - f.x)) * ((k & 2u) ? f.y : (1.f - f.y));
            accumulatePrevStochDiTap(q, wB, currPos, currN, currEncInst, isFol, planeTol, worldTol, sumDemod, sumM, wSum);
        }
        if (wSum <= 1e-5f)
        {
            int2 c = int2(round(g));
            static const int2 kCross4[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
            [unroll] for (uint d = 0u; d < 4u; ++d)
            {
                accumulatePrevStochDiTap(c + kCross4[d], 0.5f, currPos, currN, currEncInst, isFol, planeTol * 1.2f, worldTol * 1.35f, sumDemod, sumM, wSum);
            }
        }
    }

    // Strongly curved minifying glass shoulder (refrShiftStoch > 6 px): stabilize glass-pinned history within local 3x3 bounds
    // when half-res ray refraction jumps across distinct shelves/bottles behind the curved dielectric.
    if (wSum <= 1e-5f && currEncInst < 0.f && refrShiftStoch > 6.0f && !isDyn)
    {
        float2 mvL = gMVec[srcPx];
        if (!all(isfinite(mvL))) mvL = 0.f;
        float2 prevUvL = currUvS + mvL;
        if (all(prevUvL >= 0.f) && all(prevUvL < 1.f))
        {
            float2 gL = prevUvL * float2(gDiDim) - 0.5f;
            int2 bL = int2(floor(gL));
            float2 fL = clamp(gL - float2(bL), 0.f, 1.f);
            float3 hRgbL = 0.f; float hML = 0.f, hWL = 0.f;
            [unroll] for (uint kL = 0u; kL < 4u; ++kL)
            {
                int2 qL = clamp(bL + int2(int(kL & 1u), int(kL >> 1u)), int2(0), int2(gDiDim) - 1);
                float4 pHistL = gDiStochHistIn[qL];
                if (gPrevPosW[qL].w > 0.5f && gPrevNormInst[qL].w < -0.5f && pHistL.a >= 0.5f && all(isfinite(pHistL)))
                {
                    float wbL = max(((kL & 1u) ? fL.x : (1.f - fL.x)) * ((kL & 2u) ? fL.y : (1.f - fL.y)), 0.02f);
                    hRgbL += wbL * max(0.f, pHistL.rgb);
                    hML   += wbL * min(pHistL.a, 5.5f);
                    hWL   += wbL;
                }
            }
            if (hWL > 1e-4f)
            {
                float3 m1D = 0.f, m2D = 0.f; float nD = 0.f;
                [unroll] for (int dyD = -1; dyD <= 1; ++dyD)
                {
                    [unroll] for (int dxD = -1; dxD <= 1; ++dxD)
                    {
                        int2 qD = clamp(int2(id.xy) + int2(dxD, dyD), int2(0), int2(gDiDim) - 1);
                        float4 vD = gStochDiIn[qD];
                        if (all(isfinite(vD)) && vD.a < 0.f && gCurrPosIn[qD].w > 0.5f)
                        {
                            float3 cD = max(0.f, vD.rgb);
                            m1D += cD;
                            m2D += cD * cD;
                            nD  += 1.f;
                        }
                    }
                }
                float3 clampedD = hRgbL / hWL;
                if (nD >= 2.f)
                {
                    float3 muD = m1D / nD;
                    float3 sigD = sqrt(max(0.f, m2D / nD - muD * muD));
                    float3 padD = sigD * 1.45f + muD * 0.25f + 0.04f;
                    clampedD = clamp(clampedD, max(0.f, muD - padD), muD + padD);
                }
                sumDemod = clampedD;
                sumM = min(hML / hWL, 5.5f);
                wSum = 1.f;
                maxM = min(maxM, 5.5f);
            }
        }
    }

    if (wSum <= 1e-5f)
    {
        gStochDiOut[id.xy]     = float4(currDemod, signedBlend);
        gDiStochHistOut[id.xy] = float4(currDemod, 1.f);
        return;
    }

    float3 histDemod = max(0.f, sumDemod / wSum);
    float prevM = clamp(sumM / wSum, 1.f, maxM);
    float nextM = min(prevM + 1.f, maxM);
    float alpha = 1.f / nextM;
    float3 outDemod = lerp(histDemod, currDemod, alpha);

    gStochDiOut[id.xy]     = float4(outDemod, signedBlend);
    gDiStochHistOut[id.xy] = float4(outDemod, nextM);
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
                // Grid-free 2x2 spatially stratified QMC reflection seed: eliminates 1.56 cm world-cell hash jumping
                // across curved glass jars under camera rotation and completes >2 full spatial strata cycles inside every 3x3 filter.
                float3 rGeoN = normalize(rNorm.xyz);
                uint reflSeed = (gSceneDynamic != 0u) ? gFrameSeed : 0x85ebca6bu;
                UniformSampleGenerator sgRefl = UniformSampleGenerator(id.xy & 1u, reflSeed);
                gReflDirectOut[id.xy] = float4(evalStochasticReflIrrad(id.xy, rPos.xyz, rGeoN, sgRefl), 1.f);
            }
            else gReflDirectOut[id.xy] = 0.f;
        }
    }
#endif

    FastPbrSurface s;
    if (gEnableDirect == 0u || !loadFastPbrSurface(id.xy, s))
    {
        gDirectOut[id.xy] = 0.f;
        return;
    }

    bool isPrimary = s.isPrimary;
    float3 sunDirect = evalDeterministicDirectionalFast(s);

    float3 toCam = gCameraPos - s.posW;
    float camDist = max(0.12f, length(toCam));
    float3 viewDir = toCam / camDist;
    float halfPitch = 2.0f * max(camDist * max(gPixelWorldScale, 5e-4f), 0.0015f);
    float cosView = max(0.06f, abs(dot(s.geoN, viewDir)));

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
            [unroll] for (int dy2 = -1; dy2 <= 1; ++dy2)
            {
                [unroll] for (int dx2 = -1; dx2 <= 1; ++dx2)
                {
                    if (dx2 == 0 && dy2 == 0) continue;
                    int2 q2 = clamp(c + int2(dx2, dy2) * 2, int2(0), int2(gDiDim) - 1);
                    evalStochDiNeighborTap(q2, 1.f, isPrimary, s.isFoliage, s.instanceID, s.posW, s.geoN, halfPitch * 2.2f, viewDir, cosView, 3u, sumDemod, wSum);
                }
            }
        }
        if (wSum <= 1e-5f)
        {
            // Sub-pixel 1-2px bevel/wire/behind-glass gap hemisphere fallback (step 1 + step 2) so thin features never drop sky illumination on odd/even frames
            [unroll] for (uint ring = 1u; ring <= 2u; ++ring)
            {
                if (ring == 2u && wSum > 1e-5f) break;
                [unroll] for (int dy = -1; dy <= 1; ++dy)
                {
                    [unroll] for (int dx = -1; dx <= 1; ++dx)
                    {
                        int2 q = clamp(c + int2(dx, dy) * int(ring), int2(0), int2(gDiDim) - 1);
                        float4 qVal = gStochDiIn[q];
                        float4 niQ4 = gCurrNormInstIn[q];
                        float4 posQ4 = gCurrPosIn[q];
                        if (all(isfinite(qVal)) && ((qVal.a >= 0.f) == isPrimary) && posQ4.w > 0.5f && abs(niQ4.w) >= 0.5f)
                        {
                            float nd = dot(s.geoN, niQ4.xyz);
                            if (nd > 0.15f && distance(posQ4.xyz, s.posW) <= max(8.0f * halfPitch * float(ring), 0.55f))
                            {
                                float w = (nd * nd) / float(ring);
                                sumDemod += w * max(0.f, qVal.rgb);
                                wSum += w;
                            }
                        }
                    }
                }
            }
        }
    }

    // Extreme curved-lens shoulder fallback (!isPrimary): smoothly blend Karis-weighted behind-glass neighbors
    // whenever geometric match confidence wSum is weak (< 0.35) OR 1-pixel lens divergence exceeds 5.5x halfPitch
    // (eliminating 2x2 even/odd checkerboard speckle on strongly curved glass shoulders while keeping flat glass crisp).
    if (!isPrimary)
    {
        bool highDivFull = false;
        if (wSum >= 0.35f)
        {
            float2 currUvF = (float2(id.xy) + 0.5f) / float2(gScreenDim);
            float4 currHF = mul(gViewProj, float4(s.posW, 1.f));
            if (all(isfinite(currHF)) && currHF.w > 1e-5f)
            {
                float2 pinUvF = (currHF.xy / currHF.w) * float2(0.5f, -0.5f) + 0.5f;
                if (length((pinUvF - currUvF) * float2(gScreenDim)) > 6.0f)
                {
                    int2 maxPxF = int2(gScreenDim) - 1;
                    float4 pxF = gPosW[min(int2(id.xy) + int2(1, 0), maxPxF)];
                    float4 pyF = gPosW[min(int2(id.xy) + int2(0, 1), maxPxF)];
                    float divF = 0.f;
                    if (pxF.w > 0.5f && all(isfinite(pxF.xyz))) divF = max(divF, distance(s.posW, pxF.xyz));
                    if (pyF.w > 0.5f && all(isfinite(pyF.xyz))) divF = max(divF, distance(s.posW, pyF.xyz));
                    highDivFull = (divF > 5.5f * halfPitch);
                }
            }
        }
        if (wSum < 0.35f || highDivFull)
        {
            int2 cG = clamp(int2((id.xy + 1u) >> 1u), int2(0), int2(gDiDim) - 1);
            float3 sumGlassK = 0.f;
            float wGlassK = 0.f;
            [unroll] for (int dyG = -1; dyG <= 1; ++dyG)
            {
                [unroll] for (int dxG = -1; dxG <= 1; ++dxG)
                {
                    int2 qG = clamp(cG + int2(dxG, dyG), int2(0), int2(gDiDim) - 1);
                    float4 qValG = gStochDiIn[qG];
                    if (all(isfinite(qValG)) && qValG.a < 0.f && gCurrPosIn[qG].w > 0.5f)
                    {
                        float3 rgbG = max(0.f, qValG.rgb);
                        float wKarisG = 1.f / ((1.f + float(dxG * dxG + dyG * dyG)) * (1.f + luminance(rgbG) * 0.45f));
                        sumGlassK += wKarisG * rgbG;
                        wGlassK += wKarisG;
                    }
                }
            }
            if (wGlassK > 1e-5f)
            {
                float3 glassAvg = sumGlassK / wGlassK;
                float3 curAvg = (wSum > 1e-5f) ? (sumDemod / wSum) : glassAvg;
                float keepW = highDivFull ? 0.40f : saturate(wSum * (1.f / 0.35f));
                sumDemod = lerp(glassAvg, curAvg, keepW);
                wSum = 1.f;
            }
        }
    }

    float3 demodAlb = computeFastPbrDemodAlbedo(s);
    float maxF0Full = max(s.specF0.x, max(s.specF0.y, s.specF0.z));
    float metalMaskFull = saturate((maxF0Full - 0.08f) * 8.f);
    float roughBlendFull = lerp(0.38f, 0.94f, saturate((s.roughness - 0.14f) * 3.0f));
    float filtBlendFull = s.isFoliage ? 0.86f : lerp(roughBlendFull, roughBlendFull * 0.55f, metalMaskFull);
    float normReliefFull = (!s.isFoliage && filtBlendFull > 0.20f) ? clamp(0.5f + 0.5f * dot(s.N, s.geoN), 0.45f, 1.0f) : 1.0f;

    float3 outDemod = (wSum > 1e-6f) ? (sumDemod / wSum) : 0.f;
#if HRENDER_USE_ENVMAP_SAMPLER
    if (wSum <= 1e-6f)
    {
        // Isolated 1px sub-cell sliver (<0.5% pixels): decorrelated sky visibility check avoids 0.0 black column flashes
        UniformSampleGenerator sgSliver = UniformSampleGenerator(id.xy, gFrameSeed ^ 0x517cc1b7u);
        float upLiftS = s.isFoliage ? 1.55f : (0.85f * smoothstep(-0.55f, 0.05f, s.geoN.y));
        float3 nUpS = normalize(s.geoN + float3(0.f, upLiftS, 0.f));
        float2 xiS = sampleNext2D(sgSliver);
        float3 tS = normalize(cross(abs(nUpS.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0), nUpS));
        float angS = M_2PI * xiS.x;
        float3 dirS = sqrt(1.f - xiS.y) * nUpS + sqrt(xiS.y) * (cos(angS) * tS + sin(angS) * cross(nUpS, tS));
        float upPdf = max(1e-4f, dot(nUpS, dirS) * M_1_PI);
        if (dot(dirS, s.geoN) > 0.f && traceBounce0Shadow(computeRayOrigin(s.posW, s.geoN), dirS, kMaxLightDistance))
        {
            float3 slContrib = (evalFastPbrBrdfCos(s, dirS) * gScene.envMap.eval(dirS)) / upPdf;
            outDemod = clampHdrFirefly(slContrib, 6.0f) / (demodAlb * normReliefFull);
        }
    }
#endif
    float maxRad = isPrimary ? 64.f : 12.f;
    gDirectOut[id.xy] = float4(clampHdrFirefly(sunDirect + outDemod * (demodAlb * normReliefFull), maxRad), 1.f);
}
#endif
