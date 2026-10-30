// Copyright (c) 2015-24, NVIDIA CORPORATION. All rights reserved.
// Sampling portions adapted from Falcor's BSD-3-Clause licensed material code;
// the full redistribution terms are retained in ../../../LICENSE.md.
// HRender-only compatibility. Never import this from Falcor core.
#include "Rendering/Materials/BSDFConfig.slangh"
#define HRENDER_LEGACY_VNDF 1
import Rendering.Materials.IMaterialInstance;
import Rendering.Materials.StandardMaterialInstance;
import Scene.Material.BasicMaterialData;
import Scene.Material.MaterialSystem;
import Scene.Material.TextureSampler;
import Rendering.Materials.BSDFs.SpecularMicrofacet;
import Rendering.Materials.IsotropicGGX;
import Rendering.Materials.Fresnel;
import Utils.Sampling.SampleGeneratorInterface;
import Utils.Math.MathHelpers;

static const float kLegacyDielectricLobeSelector = 0.1f;
static const float kLegacyMixtureLobeSelector = 0.2f;

// These reproduce the two old branch decisions when the future photon passes
// expose the corresponding lobe probabilities. They are not random streams:
// replacing the first two RNG dimensions would change unrelated samples.
bool legacySelectDielectricReflection(float fresnel)
{
    return kLegacyDielectricLobeSelector < fresnel;
}

uint legacySelectMixtureLobe(float4 probabilities)
{
    float u = kLegacyMixtureLobeSelector;
    if (u < probabilities.x) return 0;
    if (u < probabilities.x + probabilities.y) return 1;
    if (u < probabilities.x + probabilities.y + probabilities.z) return 2;
    return 3;
}

// Falcor 5.2 used Heitz's projected-disk VNDF map. Falcor 9 switched to a
// spherical-cap map: same density, different direction for the same random u.
// Preserve the old map here as well as the number of consumed dimensions.
float3 sampleLegacyGGXVNDF(float alpha, float3 wi, float2 u, out float pdf)
{
    float3 vh = normalize(float3(alpha * wi.x, alpha * wi.y, wi.z));
    float3 t1 = vh.z < 0.9999f ? normalize(cross(float3(0.f, 0.f, 1.f), vh)) : float3(1.f, 0.f, 0.f);
    float3 t2 = cross(vh, t1);
    float radius = sqrt(u.x);
    float phi = 6.283185307179586f * u.y;
    float x = radius * cos(phi);
    float y = radius * sin(phi);
    float s = 0.5f * (1.f + vh.z);
    y = (1.f - s) * sqrt(1.f - x * x) + s * y;
    float3 nh = x * t1 + y * t2 + sqrt(max(0.f, 1.f - x * x - y * y)) * vh;
    float3 h = normalize(float3(alpha * nh.x, alpha * nh.y, max(0.f, nh.z)));
    pdf = evalPdfGGX_VNDF(alpha, wi, h);
    return h;
}

bool sampleLegacyReflection<S : ISampleGenerator>(
    SpecularMicrofacetBRDF b, float3 wi, out float3 wo, out float pdf,
    out float3 weight, out uint lobe, inout S sg)
{
    wo = {}; weight = {}; pdf = 0.f; lobe = (uint)LobeType::SpecularReflection;
    if (wi.z < kMinCosTheta) return false;
    if (b.alpha == 0.f)
    {
        if (!b.hasLobe(LobeType::DeltaReflection)) return false;
        wo = float3(-wi.x, -wi.y, wi.z);
        weight = evalFresnelSchlick(b.albedo, float3(1.f), wi.z);
        lobe = (uint)LobeType::DeltaReflection;
        return true;
    }
    if (!b.hasLobe(LobeType::SpecularReflection)) return false;
    float3 h = sampleLegacyGGXVNDF(b.alpha, wi, sampleNext2D(sg), pdf);
    float wiH = dot(wi, h);
    wo = 2.f * wiH * h - wi;
    if (wo.z < kMinCosTheta) return false;
#if SpecularMaskingFunction == SpecularMaskingFunctionSmithGGXSeparable
    float gOverG1 = evalG1GGX(b.alpha * b.alpha, wo.z);
#else
    float g = evalMaskingSmithGGXCorrelated(b.alpha, wi.z, wo.z);
    float gOverG1 = g * (1.f + evalLambdaGGX(b.alpha * b.alpha, wi.z));
#endif
    pdf /= 4.f * wiH;
    weight = evalFresnelSchlick(b.albedo, float3(1.f), wiH) * gOverG1;
    return true;
}

// Legacy 5.2 dielectric selector/weight policy, with Falcor 9 GGX helpers.
// Preserve the consumed selector dimension even though its value is overridden.
// In particular the old delta transmission omitted eta^2; rough transmission
// included it. Native mode intentionally retains Falcor 9's convention.
bool sampleLegacyDielectric<S : ISampleGenerator>(
    SpecularMicrofacetBSDF b, float3 wi, out float3 wo, out float pdf,
    out float3 weight, out uint lobe, inout S sg)
{
    wo = {}; pdf = 0.f; weight = {}; lobe = (uint)LobeType::SpecularReflection;
    if (wi.z < kMinCosTheta) return false;
    sampleNext1D(sg);
    if (b.alpha == 0.f)
    {
        bool r = b.hasLobe(LobeType::DeltaReflection);
        bool t = b.hasLobe(LobeType::DeltaTransmission);
        if (!(r || t)) return false;
        float cosT;
        float f = evalFresnelDielectric(b.eta, wi.z, cosT);
        bool reflect = r;
        if (r && t) reflect = legacySelectDielectricReflection(f);
        else if (t && f == 1.f) return false;
        weight = reflect ? float3(1.f) : b.transmissionAlbedo;
        if (!(r && t)) weight *= reflect ? f : 1.f - f;
        wo = reflect ? float3(-wi.x, -wi.y, wi.z) : float3(-wi.x * b.eta, -wi.y * b.eta, -cosT);
        lobe = (uint)(reflect ? LobeType::DeltaReflection : LobeType::DeltaTransmission);
        return abs(wo.z) >= kMinCosTheta && ((wo.z > 0.f) == reflect);
    }
    bool r = b.hasLobe(LobeType::SpecularReflection);
    bool t = b.hasLobe(LobeType::SpecularTransmission);
    if (!(r || t)) return false;
#if HRENDER_LEGACY_VNDF
    float3 h = sampleLegacyGGXVNDF(b.alpha, wi, sampleNext2D(sg), pdf);
#else
    float3 h = sampleGGX_NDF(b.alpha, sampleNext2D(sg), pdf);
#endif
    float wiH = dot(wi, h);
    float cosT;
    float f = evalFresnelDielectric(b.eta, wiH, cosT);
    bool reflect = r;
    if (r && t) reflect = legacySelectDielectricReflection(f);
    else if (t && f == 1.f) return false;
    wo = reflect ? 2.f * wiH * h - wi : (b.eta * wiH - cosT) * h - b.eta * wi;
    if (abs(wo.z) < kMinCosTheta || ((wo.z > 0.f) != reflect)) return false;
    float woH = dot(wo, h);
    lobe = (uint)(reflect ? LobeType::SpecularReflection : LobeType::SpecularTransmission);
#if SpecularMaskingFunction == SpecularMaskingFunctionSmithGGXSeparable
    float g = evalMaskingSmithGGXSeparable(b.alpha, wi.z, abs(wo.z));
    float gOverG1 = evalG1GGX(b.alpha * b.alpha, abs(wo.z));
#else
    float g = evalMaskingSmithGGXCorrelated(b.alpha, wi.z, abs(wo.z));
    float gOverG1 = g * (1.f + evalLambdaGGX(b.alpha * b.alpha, wi.z));
#endif
#if HRENDER_LEGACY_VNDF
    weight = float3(gOverG1);
#else
    weight = float3(g * wiH / (wi.z * h.z));
#endif
    if (reflect) pdf /= 4.f * woH;
    else
    {
        float denominator = woH + b.eta * wiH;
        denominator *= denominator;
        pdf = denominator > 0.f ? pdf * abs(woH) / denominator : 3.402823466e+38f;
        weight *= b.transmissionAlbedo * b.eta * b.eta;
    }
    if (r && t) pdf *= reflect ? f : 1.f - f;
    else weight *= reflect ? f : 1.f - f;
    return true;
}

// Keep the concrete pattern-generation step local. Importing StandardMaterial
// itself here would load it twice (scene shader-module + dotted import), which
// makes Slang's named IMaterial type conformance ambiguous at link time.
StandardMaterialInstance setupLegacyStandardInstance(const MaterialSystem ms, const ShadingData sd, uint hints)
{
    BasicMaterialData data = ms.getBasicMaterialData(sd.materialID);
    SamplerState sampler = ms.getTextureSampler(sd.mtl.getDefaultTextureSamplerID());
    let lod = ExplicitLodTextureSampler(0.f);
    StandardBSDFData d = {};
    float ior = float(sd.mtl.getIoR());
    d.eta = sd.frontFacing ? sd.IoR / ior : ior / sd.IoR;
    d.diffuseTransmission = float(data.diffuseTransmission);
    d.specularTransmission = float(data.specularTransmission);
    if (d.diffuseTransmission > 0.f || d.specularTransmission > 0.f)
        d.transmission = ms.sampleTexture(data.texTransmission, sampler, sd.uv, float4(data.transmission, 0.f), lod).rgb;
    float f0 = (ior - 1.f) / (ior + 1.f);
    f0 *= f0;
    float3 base = ms.sampleTexture(data.texBaseColor, sampler, sd.uv, data.baseColor, lod).rgb;
    float4 spec = ms.sampleTexture(data.texSpecular, sampler, sd.uv, data.specular, lod);
    if (data.getShadingModel() == ShadingModel::MetalRough)
    {
        d.diffuse = lerp(base, float3(0.f), spec.b);
        d.specular = lerp(float3(f0), base, spec.b);
        d.roughness = spec.g;
        d.metallic = spec.b;
    }
    else
    {
        d.diffuse = base;
        d.specular = spec.rgb;
        d.roughness = 1.f - spec.a;
        d.metallic = getMetallic(d.diffuse, d.specular);
    }
#if defined(SCENE_DIFFUSE_ALBEDO_MULTIPLIER)
    d.diffuse = saturate(d.diffuse * SCENE_DIFFUSE_ALBEDO_MULTIPLIER);
#endif
    ShadingFrame frame = sd.frame;
    if (isNormalMappingEnabled(hints))
    {
        float3 encoded = ms.sampleTexture(data.texNormalMap, sampler, sd.uv, float4(0.f), lod).rgb;
        frame = computeShadingFrameFromNormalMap(sd, data.getNormalMapType(), encoded);
    }
    flipShadingNormal(sd, frame);
    if (isAdjustShadingNormalEnabled(hints)) adjustShadingNormal(sd, frame);
    float3 emission = {};
    if (sd.frontFacing)
        emission = ms.sampleTexture(data.texEmissive, sampler, sd.uv, float4(data.emissive, 1.f), lod).rgb * data.emissiveFactor;
    d.volumeAnsiotropy = data.volumeAnisotropy;
    d.volumeScattering = data.volumeScattering;
    d.hasEntryPointVolumeProperties = data.getHasEntryPointVolumeProperties();
    d.hasSigmaSGreaterZero = any(data.volumeScattering) > 0.f;
    return StandardMaterialInstance(frame, d, emission);
}

bool sampleLegacyImportancePrepared<S : ISampleGenerator>(
    const ShadingData sd, const StandardMaterialInstance mi, inout S sg,
    out BSDFSample result)
{
    result = {};
    float3 wi = mi.sf.toLocal(sd.V);
    StandardBSDF b = StandardBSDF(wi, sd.mtl, mi.data);
    sampleNext1D(sg);
    uint selected = legacySelectMixtureLobe(float4(b.pDiffuseReflection, b.pDiffuseTransmission,
                                                  b.pSpecularReflection, b.pSpecularTransmission));
    float3 wo = {};
    bool valid = false;
    BSDFContext context = {};
    if (selected == 0u && b.pDiffuseReflection > 0.f)
    {
        valid = b.diffuseReflection.sample(wi, wo, result.pdf, result.weight, result.lobeType, sg, context);
        result.weight *= (1.f - b.specTrans) * (1.f - b.diffTrans) / b.pDiffuseReflection;
        result.pdf *= b.pDiffuseReflection;
        if (b.pSpecularReflection > 0.f) result.pdf += b.pSpecularReflection * b.specularReflection.evalPdf(wi, wo, context);
        if (b.pSpecularTransmission > 0.f) result.pdf += b.pSpecularTransmission * b.specularTransmission.evalPdf(wi, wo, context);
    }
    else if (selected == 1u && b.pDiffuseTransmission > 0.f)
    {
        valid = b.diffuseTransmission.sample(wi, wo, result.pdf, result.weight, result.lobeType, sg, context);
        result.weight *= (1.f - b.specTrans) * b.diffTrans / b.pDiffuseTransmission;
        result.pdf *= b.pDiffuseTransmission;
        if (b.pSpecularTransmission > 0.f) result.pdf += b.pSpecularTransmission * b.specularTransmission.evalPdf(wi, wo, context);
    }
    else if (selected == 2u && b.pSpecularReflection > 0.f)
    {
        valid = sampleLegacyReflection(b.specularReflection, wi, wo, result.pdf, result.weight, result.lobeType, sg);
        result.weight *= (1.f - b.specTrans) / b.pSpecularReflection;
        result.pdf *= b.pSpecularReflection;
        if (b.pDiffuseReflection > 0.f) result.pdf += b.pDiffuseReflection * b.diffuseReflection.evalPdf(wi, wo, context);
        if (b.pSpecularTransmission > 0.f) result.pdf += b.pSpecularTransmission * b.specularTransmission.evalPdf(wi, wo, context);
    }
    else if (selected == 3u && b.pSpecularTransmission > 0.f)
    {
        valid = sampleLegacyDielectric(b.specularTransmission, wi, wo, result.pdf, result.weight, result.lobeType, sg);
        result.weight *= b.specTrans / b.pSpecularTransmission;
        result.pdf *= b.pSpecularTransmission;
        if (b.pDiffuseReflection > 0.f) result.pdf += b.pDiffuseReflection * b.diffuseReflection.evalPdf(wi, wo, context);
        if (b.pDiffuseTransmission > 0.f) result.pdf += b.pDiffuseTransmission * b.diffuseTransmission.evalPdf(wi, wo, context);
        if (b.pSpecularReflection > 0.f) result.pdf += b.pSpecularReflection * b.specularReflection.evalPdf(wi, wo, context);
    }
    result.wo = mi.sf.fromLocal(wo);
    result.BSDFIndex = selected;
    // Deliberate safety repair: old 5.2 forced true even for invalid directions.
    // Do not return initialized-looking garbage as a valid photon/path segment.
    return valid && isValidHemisphereReflectionOrTransmission(sd, mi.sf, wi, wo, result.wo);
}

// 共享原有采样实现；普通路径仍自行准备材质，光子路径可复用已准备的数据。
bool sampleLegacyImportance<S : ISampleGenerator>(
    const MaterialSystem ms, const ShadingData sd, inout S sg,
    out BSDFSample result, uint hints)
{
    let mi = setupLegacyStandardInstance(ms, sd, hints);
    return sampleLegacyImportancePrepared(sd, mi, sg, result);
}

// Diagnostic approximation of old StandardBSDF::sampleReference only:
// - sample a cosine hemisphere to retain the old reference PDF;
// - transmissive materials go straight through (-V), without the 0.5 mixture;
// - eval() already includes the outgoing cosine;
// - retain validity checks, instead of consuming the old forced-valid patch.
// This is biased for transmission and is NOT an unbiased physical sampler.
bool sampleLegacyReference<S : ISampleGenerator>(
    const ShadingData sd, const IMaterialInstance mi, inout S sg, out BSDFSample result)
{
    result = {};
    float2 u = sampleNext2D(sg);
    float pdf;
    float3 woLocal = sample_cosine_hemisphere_concentric(u, pdf);
    bool transmissive = (mi.getLobeTypes(sd) & (uint)LobeType::Transmission) != 0;
    if (transmissive) woLocal = -sd.frame.toLocal(sd.V);
    if (pdf <= 0.f || min(abs(sd.frame.toLocal(sd.V).z), abs(woLocal.z)) < kMinCosTheta)
        return false;
    result.wo = sd.frame.fromLocal(woLocal);
    result.pdf = pdf;
    result.weight = mi.eval(sd, result.wo, sg) / pdf;
    result.lobeType = (uint)(transmissive ? LobeType::DiffuseTransmission : LobeType::DiffuseReflection);
    return true;
}

// Shared by VBufferPM, SSPM and RTPM. All modes consume the caller's generator.
// Modes: 0 native importance; 1 legacy importance; 2 legacy reference diagnostic.
// Non-Standard materials deliberately use the native interface in mode 1.
bool sampleHRenderMaterial<S : ISampleGenerator>(
    const MaterialSystem ms, const ShadingData sd, const IMaterialInstance nativeMi,
    inout S sg, out BSDFSample result, uint mode, uint hints = 0u)
{
    if (mode == 2u) return sampleLegacyReference(sd, nativeMi, sg, result);
    if (mode == 1u && sd.mtl.getMaterialType() == MaterialType::Standard)
        return sampleLegacyImportance(ms, sd, sg, result, hints);
    BSDFSample nativeResult = {};
    bool valid = nativeMi.sample(sd, sg, nativeResult, true);
    result = {};
    if (valid) result = nativeResult;
    return valid;
}
