// Exact bounce == 0 direct illumination (NEE + WRS/RIS + Glossy BSDF MIS) on VBufferPM terminal & Fresnel-reflected receivers.
// Smooth refractive/specular casters block bounce == 0 direct rays so L S+ D caustics in SS-LPM are never double-counted.
#include "Scene/SceneDefines.slangh"
#include "Utils/Math/MathConstants.slangh"

import Scene.RaytracingInline;
import Scene.Material.MaterialFactory;
import Rendering.Lights.LightHelpers;
import Rendering.Lights.EnvMapSampler;
import Rendering.Lights.EmissiveLightSamplerInterface;
import Rendering.Lights.EmissivePowerSampler;
import Utils.Sampling.UniformSampleGenerator;
import Utils.Geometry.GeometryHelpers;
import Utils.Color.ColorHelpers;

#ifndef HRENDER_FRESNEL_REFLECTION
#define HRENDER_FRESNEL_REFLECTION 0
#endif
#ifndef HRENDER_USE_ENVMAP_SAMPLER
#define HRENDER_USE_ENVMAP_SAMPLER 0
#endif
#ifndef HRENDER_USE_EMISSIVE_SAMPLER
#define HRENDER_USE_EMISSIVE_SAMPLER 0
#endif

cbuffer DirectLightingCB
{
    uint2 gScreenDim;
    uint gFrameSeed;
    uint gRisCandidates;
    uint gEnableDirect;
    uint gDeterministicAnalyticOnly;
    uint gAnalyticCount;
    float gEmissiveScale;
#if HRENDER_USE_ENVMAP_SAMPLER
    EnvMapSampler gEnvMapSampler;
#endif
#if HRENDER_USE_EMISSIVE_SAMPLER
    EmissivePowerSampler gEmissiveSampler;
#endif
};

Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4> gPosW;
Texture2D<float4> gViewWorld;
RWTexture2D<float4> gDirectOut;

#if HRENDER_FRESNEL_REFLECTION
Texture2D<float4> gReflPosW;
Texture2D<float4> gReflNormal;
RWTexture2D<float4> gReflDirectOut;
#endif

struct DirectCandidate
{
    float3 dir;
    float tMax;
    float3 LiOverPdf;
    float srcPdf;
    bool isDelta;
};

float misBalanceWeight(float pdfA, float pdfB)
{
    float denom = pdfA + pdfB;
    return denom > 1e-12f ? (pdfA / denom) : 0.f;
}

float evalFastTargetLum(const ShadingData sd, const BSDFProperties props, float3 L, float3 LiOverPdf)
{
    float3 N = props.guideNormal;
    float NoL = dot(N, L);
    if (NoL <= 1e-5f) return 0.f;

    float3 brdf = props.diffuseReflectionAlbedo * M_1_PI;
    float NoV = max(1e-4f, dot(N, sd.V));
    float3 H = normalize(sd.V + L);
    float NoH = saturate(dot(N, H));
    float VoH = saturate(dot(sd.V, H));
    float a = max(0.03f, props.roughness * props.roughness);
    float a2 = a * a;
    float denom = (NoH * NoH) * (a2 - 1.f) + 1.f;
    float D = a2 / max(1e-6f, M_PI * denom * denom);
    float3 F = props.specularReflectionAlbedo + (1.f - props.specularReflectionAlbedo) * pow(1.f - VoH, 5.f);
    float k = 0.5f * a;
    float G1V = NoV / (NoV * (1.f - k) + k);
    float G1L = NoL / (NoL * (1.f - k) + k);
    brdf += F * (min(D, 32.f) * G1V * G1L / max(1e-4f, 4.f * NoV * NoL));
    return max(0.f, luminance(brdf * (NoL * LiOverPdf)));
}

bool traceBounce0Shadow(float3 rayOrigin, float3 dir, float tMax)
{
    if (!(tMax > 1e-4f) || !all(isfinite(rayOrigin)) || !all(isfinite(dir)))
        return false;
    SceneRayQuery<1> rq;
    return rq.traceVisibilityRay(Ray(rayOrigin, dir, 1e-4f, tMax));
}

float3 evaluateTerminalDirect(uint2 pixel, inout UniformSampleGenerator sg)
{
    HitInfo hit = HitInfo(gVBuffer[pixel]);
    if (!hit.isValid() || hit.getType() != HitType::Triangle)
        return 0.f;

    TriangleHit triHit = hit.getTriangleHit();
    VertexData v = gScene.getVertexData(triHit);
    float3 viewW = gViewWorld[pixel].xyz;
    float viewLen = length(viewW);
    viewW = viewLen > 1e-6f ? (viewW / viewLen) : normalize(gScene.camera.data.posW - v.posW);

    uint materialID = gScene.getMaterialID(triHit.instanceID);
    ShadingData sd = gScene.materials.prepareShadingData(v, materialID, viewW);
    uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
    let material = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), hints);
    float3 geoN = sd.getOrientedFaceNormal();

    float3 totalDirect = 0.f;

    // Exact deterministic path for <= 4 Point/Directional lights (Waterbox, Lens, Curved, Courtyard Pool): 0% noise, 100% crisp!
    if (gDeterministicAnalyticOnly != 0u)
    {
        [loop] for (uint i = 0u; i < gAnalyticCount; ++i)
        {
            LightData light = gScene.getLight(i);
            AnalyticLightSample ls;
            if (!evalLightApproximate(sd.posW, light, ls)) continue;
            if (dot(ls.dir, geoN) <= 0.f || all(ls.Li <= 0.f)) continue;

            float3 brdfCos = material.eval(sd, ls.dir, sg);
            float3 contrib = brdfCos * ls.Li;
            if (all(contrib <= 0.f) || !all(isfinite(contrib))) continue;

            float3 rayOrigin = sd.computeRayOrigin(dot(ls.dir, geoN) >= 0.f);
            float tMax = ls.distance >= kMaxLightDistance * 0.5f ? kMaxLightDistance : max(0.f, ls.distance - 1e-3f);
            if (traceBounce0Shadow(rayOrigin, ls.dir, tMax))
                totalDirect += contrib;
        }
        return max(0.f, totalDirect);
    }

    let props = material.getProperties(sd);

    // 1. Always evaluate Directional lights deterministically (crisp sun shadows without many-light dilution).
    uint nonDirCount = 0u;
    [loop] for (uint i = 0u; i < gAnalyticCount; ++i)
    {
        LightData light = gScene.getLight(i);
        if (LightType(light.type) == LightType::Directional)
        {
            AnalyticLightSample ls;
            if (sampleDirectionalLight(sd.posW, light, ls) && dot(ls.dir, geoN) > 0.f && any(ls.Li > 0.f))
            {
                float3 contrib = material.eval(sd, ls.dir, sg) * ls.Li;
                if (any(contrib > 0.f) && all(isfinite(contrib)))
                {
                    float3 rayOrigin = sd.computeRayOrigin(dot(ls.dir, geoN) >= 0.f);
                    if (traceBounce0Shadow(rayOrigin, ls.dir, kMaxLightDistance))
                        totalDirect += contrib;
                }
            }
        }
        else
        {
            ++nonDirCount;
        }
    }

    // 2. Fast Scalar-Target Weighted RIS across Analytic, Emissive Mesh, and EnvMap lights (1 shadow ray + 1 BSDF eval!).
    bool hasEmissive = false;
#if HRENDER_USE_EMISSIVE_SAMPLER
    hasEmissive = !gScene.lightCollection.isEmpty();
#endif
    bool hasEnv = false;
#if HRENDER_USE_ENVMAP_SAMPLER
    hasEnv = true;
#endif
    bool enumAllAnalytic = (nonDirCount > 0u) && (nonDirCount <= 16u);
    bool sampleAnalyticStoch = (nonDirCount > 16u);

    bool isGlossySurf = (props.roughness < 0.24f) && (luminance(props.specularReflectionAlbedo) > 0.05f || props.roughness < 0.10f);
    bool doBsdfMis = (hasEmissive || hasEnv) && isGlossySurf;

    // 2A. Dedicated Sky EnvMap RIS (never occluded/hijacked by indoor emissive bulbs behind walls!)
    if (hasEnv)
    {
#if HRENDER_USE_ENVMAP_SAMPLER
        DirectCandidate envChosen = {};
        float envWSum = 0.f;
        float envTargetP = 0.f;
        const uint M_env = 4u;
        [unroll] for (uint me = 0u; me < M_env; ++me)
        {
            EnvMapSample els;
            if (gEnvMapSampler.sample(sampleNext2D(sg), els) && els.pdf > 1e-7f && dot(els.dir, geoN) > 0.f)
            {
                float3 liOverPdf = els.Le / els.pdf;
                if (all(isfinite(liOverPdf)))
                {
                    float tp = evalFastTargetLum(sd, props, els.dir, liOverPdf);
                    if (tp > 1e-8f && isfinite(tp))
                    {
                        float wi = tp / float(M_env);
                        envWSum += wi;
                        if (sampleNext1D(sg) * envWSum < wi)
                        {
                            envChosen.dir = els.dir;
                            envChosen.tMax = kMaxLightDistance;
                            envChosen.LiOverPdf = liOverPdf;
                            envChosen.srcPdf = els.pdf;
                            envChosen.isDelta = false;
                            envTargetP = tp;
                        }
                    }
                }
            }
        }
        if (envTargetP > 1e-8f && envWSum > 0.f)
        {
            float3 fCos = material.eval(sd, envChosen.dir, sg);
            if (any(fCos > 1e-6f) && all(isfinite(fCos)))
            {
                float3 rayOrigin = sd.computeRayOrigin(dot(envChosen.dir, geoN) >= 0.f);
                if (traceBounce0Shadow(rayOrigin, envChosen.dir, kMaxLightDistance))
                {
                    float mis = (doBsdfMis && envChosen.srcPdf > 0.f)
                        ? misBalanceWeight(envChosen.srcPdf, material.evalPdf(sd, envChosen.dir))
                        : 1.f;
                    totalDirect += fCos * envChosen.LiOverPdf * (mis * (envWSum / envTargetP));
                }
            }
        }
#endif
    }

    // 2B. Local Analytic + Emissive Mesh RIS
    float wAna = sampleAnalyticStoch ? 1.f : 0.f;
    float wEmi = hasEmissive ? 1.f : 0.f;
    float wStochTotal = wAna + wEmi;

    DirectCandidate chosen = {};
    float resWSum = 0.f;
    float chosenTargetP = 0.f;

    if (enumAllAnalytic)
    {
        [loop] for (uint k = 0u; k < gAnalyticCount; ++k)
        {
            LightData light = gScene.getLight(k);
            if (LightType(light.type) == LightType::Directional) continue;
            AnalyticLightSample ls;
            if (sampleLight(sd.posW, light, sg, ls) && dot(ls.dir, geoN) > 0.f && any(ls.Li > 0.f))
            {
                float targetP = evalFastTargetLum(sd, props, ls.dir, ls.Li);
                if (targetP > 1e-8f && isfinite(targetP))
                {
                    resWSum += targetP;
                    if (sampleNext1D(sg) * resWSum < targetP)
                    {
                        chosen.dir = ls.dir;
                        chosen.tMax = ls.distance >= kMaxLightDistance * 0.5f ? kMaxLightDistance : max(0.f, ls.distance - 1e-3f);
                        chosen.LiOverPdf = ls.Li;
                        chosen.srcPdf = ls.pdf;
                        chosen.isDelta = (ls.pdf <= 0.f);
                        chosenTargetP = targetP;
                    }
                }
            }
        }
    }

    if (wStochTotal > 0.f)
    {
        float pAna = wAna / wStochTotal;
        float pEmi = wEmi / wStochTotal;
        uint M = max(4u, gRisCandidates + (hasEmissive ? 4u : 0u));

        [loop] for (uint m = 0u; m < M; ++m)
        {
            float uFam = sampleNext1D(sg);
            DirectCandidate cand = {};
            bool valid = false;

            if (sampleAnalyticStoch && uFam < pAna)
            {
                uint targetOrd = min(uint(sampleNext1D(sg) * float(nonDirCount)), nonDirCount - 1u);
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
                    float pickProb = pAna / float(nonDirCount);
                    cand.dir = ls.dir;
                    cand.tMax = ls.distance >= kMaxLightDistance * 0.5f ? kMaxLightDistance : max(0.f, ls.distance - 1e-3f);
                    cand.LiOverPdf = ls.Li / pickProb;
                    cand.srcPdf = ls.pdf * pickProb;
                    cand.isDelta = (ls.pdf <= 0.f);
                    valid = all(isfinite(cand.LiOverPdf));
                }
            }
            else if (hasEmissive)
            {
#if HRENDER_USE_EMISSIVE_SAMPLER
                TriangleLightSample tls;
                if (gEmissiveSampler.sampleLight(sd.posW, geoN, true, sg, tls) && tls.pdf > 1e-7f && dot(tls.dir, geoN) > 0.f)
                {
                    float lightPdf = tls.pdf * pEmi;
                    cand.dir = tls.dir;
                    cand.tMax = max(0.f, tls.distance - 2e-3f);
                    cand.LiOverPdf = (tls.Le * gEmissiveScale) / lightPdf;
                    cand.srcPdf = lightPdf;
                    cand.isDelta = false;
                    valid = all(isfinite(cand.LiOverPdf));
                }
#endif
            }

            if (valid)
            {
                float targetP = evalFastTargetLum(sd, props, cand.dir, cand.LiOverPdf);
                if (targetP > 1e-8f && isfinite(targetP))
                {
                    float wi = targetP / float(M);
                    resWSum += wi;
                    if (sampleNext1D(sg) * resWSum < wi)
                    {
                        chosen = cand;
                        chosenTargetP = targetP;
                    }
                }
            }
        }
    }

    if (chosenTargetP > 1e-8f && resWSum > 0.f)
    {
        float3 fCos = material.eval(sd, chosen.dir, sg);
        if (any(fCos > 1e-6f) && all(isfinite(fCos)))
        {
            float3 rayOrigin = sd.computeRayOrigin(dot(chosen.dir, geoN) >= 0.f);
            if (traceBounce0Shadow(rayOrigin, chosen.dir, chosen.tMax))
            {
                float mis = (doBsdfMis && !chosen.isDelta && chosen.srcPdf > 0.f)
                    ? misBalanceWeight(chosen.srcPdf, material.evalPdf(sd, chosen.dir))
                    : 1.f;
                float ucW = resWSum / chosenTargetP;
                totalDirect += fCos * chosen.LiOverPdf * (mis * ucW);
            }
        }
    }

    // 3. Checkerboarded Glossy BSDF Sample with Balance-Heuristic MIS for Area & Sky Specular Highlights
#if HRENDER_USE_EMISSIVE_SAMPLER || HRENDER_USE_ENVMAP_SAMPLER
    if (doBsdfMis)
    {
        bool runChecker = (props.roughness < 0.06f) || (((pixel.x ^ pixel.y ^ gFrameSeed) & 1u) == 0u);
        float checkerWeight = (props.roughness < 0.06f) ? 1.f : 2.f;
        if (runChecker)
        {
            BSDFSample bs = {};
            if (material.sample(sd, sg, bs, true) && bs.pdf > 1e-6f && !bs.isLobe(LobeType::Delta))
            {
                Ray bRay = Ray(sd.computeRayOrigin(!bs.isLobe(LobeType::Transmission)), bs.wo, 1e-4f, kMaxLightDistance);
                SceneRayQuery<1> rq;
                float bHitT = 0.f;
                HitInfo bHit = rq.traceRay(bRay, bHitT, RAY_FLAG_NONE, 0xffu);
                if (!bHit.isValid())
                {
#if HRENDER_USE_ENVMAP_SAMPLER
                    if (hasEnv)
                    {
                        float3 Le = gScene.envMap.eval(bs.wo);
                        if (any(Le > 1e-6f))
                        {
                            float lightPdf = gEnvMapSampler.evalPdf(bs.wo);
                            float mis = misBalanceWeight(bs.pdf, lightPdf);
                            totalDirect += bs.weight * Le * (mis * checkerWeight);
                        }
                    }
#endif
                }
                else if (bHit.getType() == HitType::Triangle)
                {
#if HRENDER_USE_EMISSIVE_SAMPLER
                    if (hasEmissive && wStochTotal > 0.f)
                    {
                        TriangleHit bTri = bHit.getTriangleHit();
                        uint triIdx = gScene.lightCollection.getTriangleIndex(bTri.instanceID, bTri.primitiveIndex);
                        if (triIdx != LightCollection::kInvalidIndex)
                        {
                            VertexData bv = gScene.getVertexData(bTri);
                            uint bMat = gScene.getMaterialID(bTri.instanceID);
                            float3 Le = gScene.materials.evalEmissive(bMat, bv.texC) * gEmissiveScale;
                            if (any(Le > 1e-6f) && dot(bv.faceNormalW, -bs.wo) > 0.f)
                            {
                                TriangleLightHit tlh;
                                tlh.triangleIndex = triIdx;
                                tlh.posW = bv.posW;
                                tlh.normalW = bv.faceNormalW;
                                float pEmi = wEmi / wStochTotal;
                                float lightPdf = gEmissiveSampler.evalPdf(sd.posW, geoN, true, tlh) * pEmi;
                                float mis = misBalanceWeight(bs.pdf, lightPdf);
                                totalDirect += bs.weight * Le * (mis * checkerWeight);
                            }
                        }
                    }
#endif
                }
            }
        }
    }
#endif

    return all(isfinite(totalDirect)) ? max(0.f, totalDirect) : 0.f;
}

#if HRENDER_FRESNEL_REFLECTION
float3 evaluateReflectedDirectIrrad(float3 rPos, float3 rGeoN, inout UniformSampleGenerator sg)
{
    float3 totalIrrad = 0.f;

    if (gDeterministicAnalyticOnly != 0u)
    {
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
                float3 rayOrigin = computeRayOrigin(rPos, rGeoN);
                if (traceBounce0Shadow(rayOrigin, ls.dir, kMaxLightDistance))
                    totalIrrad += ls.Li * cosTh;
            }
        }
        else ++nonDirCount;
    }

    bool hasAnalytic = nonDirCount > 0u;
    bool hasEmissive = false;
#if HRENDER_USE_EMISSIVE_SAMPLER
    hasEmissive = !gScene.lightCollection.isEmpty();
#endif
    bool hasEnv = false;
#if HRENDER_USE_ENVMAP_SAMPLER
    hasEnv = true;
#endif

    float wTotalFam = (hasAnalytic ? 1.f : 0.f) + (hasEmissive ? 1.f : 0.f) + (hasEnv ? 1.f : 0.f);
    if (wTotalFam <= 0.f) return max(0.f, totalIrrad);

    float pAnalytic = (hasAnalytic ? 1.f : 0.f) / wTotalFam;
    float pEmissive = (hasEmissive ? 1.f : 0.f) / wTotalFam;
    float pEnv = (hasEnv ? 1.f : 0.f) / wTotalFam;

    uint M = max(1u, min(gRisCandidates, 4u));
    DirectCandidate chosen = {};
    float wSum = 0.f;
    float chosenPhat = 0.f;

    [loop] for (uint m = 0u; m < M; ++m)
    {
        float uFam = sampleNext1D(sg);
        DirectCandidate cand = {};
        bool valid = false;

        if (hasAnalytic && uFam < pAnalytic)
        {
            uint targetOrd = min(uint(sampleNext1D(sg) * float(nonDirCount)), nonDirCount - 1u);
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
                cand.dir = ls.dir;
                cand.tMax = ls.distance >= kMaxLightDistance * 0.5f ? kMaxLightDistance : max(0.f, ls.distance - 1e-3f);
                cand.LiOverPdf = ls.Li * (cosTh * float(nonDirCount) / pAnalytic);
                valid = any(cand.LiOverPdf > 0.f) && all(isfinite(cand.LiOverPdf));
            }
        }
        else if (hasEmissive && uFam < pAnalytic + pEmissive)
        {
#if HRENDER_USE_EMISSIVE_SAMPLER
            TriangleLightSample tls;
            float cosTh = 0.f;
            if (gEmissiveSampler.sampleLight(rPos, rGeoN, true, sg, tls) && tls.pdf > 1e-7f && (cosTh = dot(tls.dir, rGeoN)) > 0.f)
            {
                cand.dir = tls.dir;
                cand.tMax = max(0.f, tls.distance - 2e-3f);
                cand.LiOverPdf = tls.Le * (gEmissiveScale * cosTh / (tls.pdf * pEmissive));
                valid = any(cand.LiOverPdf > 0.f) && all(isfinite(cand.LiOverPdf));
            }
#endif
        }
        else if (hasEnv)
        {
#if HRENDER_USE_ENVMAP_SAMPLER
            EnvMapSample els;
            float cosTh = 0.f;
            if (gEnvMapSampler.sample(sampleNext2D(sg), els) && els.pdf > 1e-7f && (cosTh = dot(els.dir, rGeoN)) > 0.f)
            {
                cand.dir = els.dir;
                cand.tMax = kMaxLightDistance;
                cand.LiOverPdf = els.Le * (cosTh / (els.pdf * pEnv));
                valid = any(cand.LiOverPdf > 0.f) && all(isfinite(cand.LiOverPdf));
            }
#endif
        }

        float pHat = valid ? max(0.f, luminance(cand.LiOverPdf)) : 0.f;
        wSum += pHat;
        if (pHat > 0.f && sampleNext1D(sg) * wSum < pHat)
        {
            chosen = cand;
            chosenPhat = pHat;
        }
    }

    if (chosenPhat > 0.f && wSum > 0.f)
    {
        float3 rayOrigin = computeRayOrigin(rPos, rGeoN);
        if (traceBounce0Shadow(rayOrigin, chosen.dir, chosen.tMax))
            totalIrrad += chosen.LiOverPdf * (wSum / (float(M) * chosenPhat));
    }
    return max(0.f, totalIrrad);
}
#endif

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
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

    float4 pos = gPosW[id.xy];
    if (pos.w > 0.5f && all(isfinite(pos.xyz)))
        gDirectOut[id.xy] = float4(evaluateTerminalDirect(id.xy, sg), 1.f);
    else
        gDirectOut[id.xy] = 0.f;

#if HRENDER_FRESNEL_REFLECTION
    float4 rPos = gReflPosW[id.xy];
    float4 rNorm = gReflNormal[id.xy];
    if (rPos.w > 0.5f && rNorm.w > 0.f && all(isfinite(rPos.xyz)) && all(isfinite(rNorm.xyz)))
        gReflDirectOut[id.xy] = float4(evaluateReflectedDirectIrrad(rPos.xyz, normalize(rNorm.xyz), sg), 1.f);
    else
        gReflDirectOut[id.xy] = 0.f;
#endif
}
