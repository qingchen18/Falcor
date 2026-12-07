// HRender 阶段 A：显式区分相机 radiance 与光子 importance/flux。
// 不改变 Falcor 核心或 LegacySampling；完整 BSDF 由真实随机数选择分支。
import HRender.Shaders.LegacySampling;
import Rendering.Materials.IMaterialInstance;
import Rendering.Materials.StandardMaterialInstance;
import Scene.Material.MaterialSystem;
import Rendering.Materials.Fresnel;
import Utils.Sampling.SampleGeneratorInterface;

bool isTransportReceiver(const ShadingData sd)
{
    // 当前密度估计只保存通量，不能在终点重建一般方向相关 BRDF。
    // 因此只将真正的 Lambert 材质作为接收面，而不是按粗糙度猜测。
    return sd.mtl.getMaterialType() == MaterialType::PBRTDiffuse;
}

bool isGeneralPbrSpecularCaster(const ShadingData sd, const BSDFProperties properties)
{
    if (properties.isTransmissive && properties.roughness <= 0.12f &&
        all(properties.diffuseTransmissionAlbedo <= 1e-3f) &&
        all(properties.diffuseReflectionAlbedo <= 0.08f))
        return true;
    if (!properties.isTransmissive && properties.roughness <= 0.06f &&
        all(properties.diffuseReflectionAlbedo <= 1e-4f) && any(properties.specularReflectionAlbedo > 0.02f))
        return true;
    return false;
}

bool isGeneralPbrReceiver(const ShadingData sd, const BSDFProperties properties)
{
    if (isGeneralPbrSpecularCaster(sd, properties))
        return false;
    if (!properties.isTransmissive && all(properties.diffuseReflectionAlbedo <= 1e-6f) &&
        all(properties.specularReflectionAlbedo <= 1e-6f))
        return false;
    return true;
}

float transportEta(const ShadingData sd)
{
    float ior = float(sd.mtl.getIoR());
    return sd.frontFacing ? sd.IoR / ior : ior / sd.IoR;
}

bool sampleTransportMaterial<S : ISampleGenerator>(
    const ShadingData sd, const IMaterialInstance material,
    inout S sg, out BSDFSample result, bool radiance)
{
    result = {};
    BSDFSample nativeSample = {};
    if (!material.sample(sd, sg, nativeSample, true)) return false;
    result = nativeSample;
    float eta = transportEta(sd);
    // Standard 的镜面透射返回 radiance 权重；PBRTDielectric 返回 importance 权重。
    // 这里只换 transport mode，不能重复乘 Fresnel 或再除一次分支概率。
    bool specularTransmission = result.isLobe(LobeType::SpecularTransmission) || result.isLobe(LobeType::DeltaTransmission);
    if (specularTransmission)
    {
        if (!radiance && sd.mtl.getMaterialType() == MaterialType::Standard && !sd.mtl.isThinSurface())
            result.weight /= eta * eta;
        if (radiance && sd.mtl.getMaterialType() == MaterialType::PBRTDielectric)
            result.weight *= eta * eta;
    }
    if (!radiance)
    {
        // 平滑法线也使 radiance/importance 不对称；方向仍由原 BSDF 采样。
        // 使用实际材质着色法线，不以几何法线替换水面形状，也不截断高权重。
        float3 ns = material.getProperties(sd).guideNormal;
        float numerator = abs(dot(sd.V, ns) * dot(result.wo, sd.faceN));
        float denominator = abs(dot(sd.V, sd.faceN) * dot(result.wo, ns));
        if (denominator == 0.f) return false;
        result.weight *= numerator / denominator;
    }
    return all(isfinite(result.weight)) && all(result.weight >= 0.f) && all(isfinite(result.wo));
}

bool sampleGeneralPbrPhotonMaterial<S : ISampleGenerator>(
    const ShadingData sd, const IMaterialInstance material, const BSDFProperties properties,
    bool isReceiver, inout S sg, out BSDFSample result)
{
    result = {};
    BSDFSample nativeSample = {};
    if (!material.sample(sd, sg, nativeSample, true)) return false;
    result = nativeSample;
    float eta = transportEta(sd);
    bool specularTransmission = result.isLobe(LobeType::SpecularTransmission) || result.isLobe(LobeType::DeltaTransmission);
    if (specularTransmission && sd.mtl.getMaterialType() == MaterialType::Standard && !sd.mtl.isThinSurface())
        result.weight /= max(1e-4f, eta * eta);

    float3 ns = properties.guideNormal;
    float denom = abs(dot(sd.V, sd.faceN) * dot(result.wo, ns));
    if (denom <= 1e-7f) return false;
    float numer = abs(dot(sd.V, ns) * dot(result.wo, sd.faceN));
    float adjoint = numer / denom;
    // Bound grazing normal-map singularities on rough PBR surfaces while keeping smooth optics accurate.
    result.weight *= isReceiver ? min(adjoint, 2.f) : min(adjoint, 8.f);
    return all(isfinite(result.weight)) && all(result.weight >= 0.f) && all(isfinite(result.wo));
}

// 低噪声实时近似只保留透射分量和全反射；不是完整的玻璃积分。
// 返回 false 表示材质不适用，应走完整 BSDF。valid 单独表示方向是否有效。
bool sampleWeightedTransmission(const MaterialSystem ms, const ShadingData sd,
    const BSDFProperties properties, uint hints, out BSDFSample result, out bool valid)
{
    result = {};
    valid = false;
    if (sd.mtl.getMaterialType() != MaterialType::Standard || sd.mtl.isThinSurface() || properties.roughness != 0.f)
        return false;
    let instance = setupLegacyStandardInstance(ms, sd, hints);
    if (instance.data.specularTransmission < 1.f - 1e-6f) return false;
    float3 wi = instance.sf.toLocal(sd.V);
    float cosT;
    float eta = instance.data.eta;
    float F = evalFresnelDielectric(eta, wi.z, cosT);
    bool reflection = F >= 1.f;
    float3 wo = reflection ? float3(-wi.x, -wi.y, wi.z) : float3(-eta * wi.x, -eta * wi.y, -cosT);
    result.wo = instance.sf.fromLocal(wo);
    result.weight = reflection ? float3(1.f) : sqrt(instance.data.transmission) * (1.f - F) * eta * eta;
    result.pdf = 1.f; // 确定性分量的权重，不能冒充随机 BSDF 的 PDF。
    result.lobeType = (uint)(reflection ? LobeType::DeltaReflection : LobeType::DeltaTransmission);
    valid = wi.z > 0.f && all(isfinite(result.wo)) && all(isfinite(result.weight));
    return true;
}

// 通用 PBR 相机镜面/电介质确定性传输（覆盖嵌套电介质优先级、非单位外介质 IoR、薄片玻璃与 <=0.12 微粗糙透射表面）。
bool sampleGeneralPbrCameraCaster(
    const MaterialSystem ms, const ShadingData sd, const BSDFProperties properties,
    uint hints, uint pathLength, out BSDFSample result, out bool valid, out float fReflOut, out float3 rDirOut)
{
    result = {};
    valid = false;
    fReflOut = 0.f;
    rDirOut = 0.f;
    if (!isGeneralPbrSpecularCaster(sd, properties))
        return false;

    if (properties.isTransmissive)
    {
        float3 geoN = sd.getOrientedFaceNormal();
        if (sd.mtl.getMaterialType() == MaterialType::Standard)
        {
            let instance = setupLegacyStandardInstance(ms, sd, hints);
            if (instance.data.specularTransmission < 0.5f)
                return false;
            float3 shadeN = instance.sf.N;
            if (dot(shadeN, geoN) < 0.f) shadeN = -shadeN;
            if (dot(sd.V, shadeN) <= 1e-4f) shadeN = geoN;
            float cosI = saturate(dot(sd.V, shadeN));
            rDirOut = reflect(-sd.V, shadeN);
            if (dot(rDirOut, geoN) <= 1e-4f)
                rDirOut = reflect(-sd.V, geoN);

            if (sd.mtl.isThinSurface())
            {
                float thinEta = 1.f / max(1.0001f, float(sd.mtl.getIoR()));
                float cosT;
                float F1 = evalFresnelDielectric(thinEta, cosI, cosT);
                float fThin = (2.f * F1) / max(1e-6f, 1.f + F1);
                fReflOut = fThin * instance.data.specularTransmission;
                float3 woThin = -sd.V;
                if (dot(woThin, geoN) >= -1e-4f) woThin = normalize(woThin - 0.02f * geoN);
                result.wo = woThin;
                result.weight = max(0.f, instance.data.transmission) * ((1.f - fThin) * instance.data.specularTransmission);
                result.pdf = 1.f;
                result.lobeType = (uint)LobeType::DeltaTransmission;
                valid = all(isfinite(result.wo)) && all(isfinite(result.weight));
                return true;
            }

            float cosT;
            float eta = instance.data.eta;
            float F = evalFresnelDielectric(eta, cosI, cosT);
            fReflOut = F * instance.data.specularTransmission;
            bool reflection = (F >= 1.f - 1e-6f) && (pathLength < 10u);
            float3 transTint = sqrt(max(0.f, instance.data.transmission));
            if (F >= 1.f - 1e-6f && !reflection)
            {
                float3 woEsc = -sd.V;
                if (dot(woEsc, geoN) >= -1e-4f) woEsc = normalize(woEsc - 0.05f * geoN);
                result.wo = woEsc;
                result.weight = transTint * instance.data.specularTransmission;
                result.pdf = 1.f;
                result.lobeType = (uint)LobeType::DeltaTransmission;
                valid = all(isfinite(result.wo)) && all(isfinite(result.weight));
                return true;
            }

            float3 wo = reflection ? rDirOut : normalize((eta * cosI - cosT) * shadeN - eta * sd.V);
            // Enforce strict geometric-triangle hemisphere consistency so computeRayOrigin and interiorList never self-intersect or invert medium state
            if (reflection && dot(wo, geoN) <= 1e-4f)
            {
                wo = reflect(-sd.V, geoN);
            }
            else if (!reflection && dot(wo, geoN) >= -1e-4f)
            {
                float cosIg = max(1e-4f, dot(sd.V, geoN));
                float cosTg;
                float Fg = evalFresnelDielectric(eta, cosIg, cosTg);
                if (Fg >= 1.f - 1e-6f && pathLength < 10u)
                {
                    reflection = true;
                    wo = reflect(-sd.V, geoN);
                }
                else
                {
                    wo = (Fg < 1.f - 1e-6f) ? normalize((eta * cosIg - cosTg) * geoN - eta * sd.V) : normalize(-sd.V - 0.05f * geoN);
                }
            }
            result.wo = wo;
            result.weight = reflection ? float3(1.f) : transTint * ((1.f - min(F, 0.96f)) * eta * eta * instance.data.specularTransmission);
            result.pdf = 1.f;
            result.lobeType = (uint)(reflection ? LobeType::DeltaReflection : LobeType::DeltaTransmission);
            valid = all(isfinite(result.wo)) && all(isfinite(result.weight));
            return true;
        }
        else if (sd.mtl.getMaterialType() == MaterialType::PBRTDielectric)
        {
            float3 N = properties.guideNormal;
            if (dot(N, geoN) < 0.f) N = -N;
            if (dot(sd.V, N) <= 1e-4f) N = geoN;
            float cosI = saturate(dot(sd.V, N));
            float eta = transportEta(sd);
            float cosT;
            float F = evalFresnelDielectric(eta, cosI, cosT);
            rDirOut = reflect(-sd.V, N);
            if (dot(rDirOut, geoN) <= 1e-4f) rDirOut = reflect(-sd.V, geoN);
            fReflOut = F;
            bool reflection = (F >= 1.f - 1e-6f) && (pathLength < 10u);
            if (F >= 1.f - 1e-6f && !reflection)
            {
                float3 woEsc = -sd.V;
                if (dot(woEsc, geoN) >= -1e-4f) woEsc = normalize(woEsc - 0.05f * geoN);
                result.wo = woEsc;
                result.weight = float3(1.f);
                result.pdf = 1.f;
                result.lobeType = (uint)LobeType::DeltaTransmission;
                valid = all(isfinite(result.wo));
                return true;
            }
            float3 wo = reflection ? rDirOut : normalize((eta * cosI - cosT) * N - eta * sd.V);
            if (reflection && dot(wo, geoN) <= 1e-4f)
                wo = reflect(-sd.V, geoN);
            else if (!reflection && dot(wo, geoN) >= -1e-4f)
            {
                float cosIg = max(1e-4f, dot(sd.V, geoN));
                float cosTg;
                float Fg = evalFresnelDielectric(eta, cosIg, cosTg);
                if (Fg >= 1.f - 1e-6f && pathLength < 10u) { reflection = true; wo = reflect(-sd.V, geoN); }
                else wo = (Fg < 1.f - 1e-6f) ? normalize((eta * cosIg - cosTg) * geoN - eta * sd.V) : normalize(-sd.V - 0.05f * geoN);
            }
            result.wo = wo;
            result.weight = reflection ? float3(1.f) : float3((1.f - min(F, 0.96f)) * eta * eta);
            result.pdf = 1.f;
            result.lobeType = (uint)(reflection ? LobeType::DeltaReflection : LobeType::DeltaTransmission);
            valid = all(isfinite(result.wo)) && all(isfinite(result.weight));
            return true;
        }
    }
    else
    {
        float3 N = properties.guideNormal;
        if (dot(N, sd.V) < 0.f) N = -N;
        float cosI = saturate(dot(sd.V, N));
        if (cosI <= 1e-5f)
            return true;
        result.wo = reflect(-sd.V, N);
        result.weight = evalFresnelSchlick(properties.specularReflectance, float3(1.f), cosI);
        result.pdf = 1.f;
        result.lobeType = (uint)LobeType::DeltaReflection;
        valid = all(isfinite(result.wo)) && all(isfinite(result.weight));
        return true;
    }
    return false;
}
