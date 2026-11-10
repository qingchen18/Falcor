import Scene.Raytracing;
import Scene.Material.MaterialFactory;
import Utils.Sampling.UniformSampleGenerator;
import Rendering.Materials.Fresnel;
#include "Common.slangh"
#include "../LegacySampling.slang"
RWStructuredBuffer<Terminal> gTerminals;
RWStructuredBuffer<uint> gCounters;
#include "Counters.slangh"
#if REALTIME_CAMERA_POLICY == 4
struct CameraAlternative
{
    float3 origin;
    float3 direction;
    float3 relativeWeight;
    float mass;
    uint depth;
    uint signature;
};
#endif
struct CameraPath
{
    float3 origin;
    float3 direction;
    float3 throughput;
    float3 emission;
    UniformSampleGenerator sg;
    uint terminated;
    uint branch;
    uint split;
    uint length;
    uint signature;
#if REALTIME_CAMERA_POLICY == 4
    float preferredProbability;
    CameraAlternative alternative;
#endif
};
void event(uint i) { addCounter(i,1u); }
void saveTerminal(inout CameraPath path, TriangleHit hit, VertexData vertex, ShadingData sd, BSDFProperties properties)
{
    Terminal t = {};
    t.position = float4(vertex.posW,1);
    t.normal = float4(sd.getOrientedFaceNormal(), properties.roughness);
    float scale = path.split != 0u || REALTIME_CAMERA_POLICY != 0 ? 1.f : .5f;
    t.throughput = float4(path.throughput * scale,1);
    t.emission = float4(path.emission * scale,1);
    bool transmission=any(properties.diffuseTransmissionAlbedo>0.f) || any(properties.specularTransmissionAlbedo>0.f);
    t.albedo = float4(properties.diffuseReflectionAlbedo,float((sd.frontFacing?1u:0u)|(transmission?2u:0u)));
    t.view = float4(-WorldRayDirection(),1);
    t.hit = HitInfo(hit).pack();
    t.key = uint4(hit.instanceID.index, uint(sd.materialID), hit.primitiveIndex, path.signature);
    gTerminals[terminalIndex(DispatchRaysIndex().xy, path.branch)] = t;
    path.terminated = 1u;
    event(18);
}
[shader("miss")]
void miss(inout CameraPath path)
{
#if QUALITY_ENV
    path.emission += path.throughput * gScene.envMap.eval(WorldRayDirection());
    event(15);
#endif
    path.terminated = 1u;
    event(9);
}
[shader("anyhit")]
void anyHit(inout CameraPath path, BuiltInTriangleIntersectionAttributes a)
{
    let instance = getGeometryInstanceID();
    VertexData v = getVertexData(instance, PrimitiveIndex(), a);
    if (gScene.materials.alphaTest(v, gScene.getMaterialID(instance), 0.f)) IgnoreHit();
}
[shader("closesthit")]
void closestHit(inout CameraPath path, BuiltInTriangleIntersectionAttributes a)
{
    TriangleHit hit;
    hit.instanceID = getGeometryInstanceID(); hit.primitiveIndex = PrimitiveIndex(); hit.barycentrics = a.barycentrics;
    VertexData vertex = gScene.getVertexData(hit);
    ShadingData sd = gScene.materials.prepareShadingData(vertex, gScene.getMaterialID(hit.instanceID), -WorldRayDirection());
    uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
    let material = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), hints);
    let properties = material.getProperties(sd);
    ++path.length;
    path.emission += path.throughput * properties.emission;
    bool receiver = any(properties.diffuseReflectionAlbedo > 1e-6f) || (nativeReceivers && properties.roughness > 0.f);
    if (receiver) { saveTerminal(path, hit, vertex, sd, properties); return; }

    // Policy 3 follows one deterministic transmission path through ideal
    // dielectric interfaces, with physical transmission weights. It deliberately
    // omits non-TIR camera reflection; this is a material approximation, not an
    // unbiased estimator of the full BSDF. All TIR events remain reflections.
    bool preferTransmission = REALTIME_CAMERA_POLICY == 3 || (REALTIME_CAMERA_POLICY == 4 && path.branch == 0u);
    if (((splitCamera && path.split == 0u) || preferTransmission) && properties.roughness == 0.f &&
        sd.mtl.getMaterialType() == MaterialType::Standard && !sd.mtl.isThinSurface())
    {
        let instance = setupLegacyStandardInstance(gScene.materials, sd, hints);
        if (instance.data.specularTransmission >= 1.f - 1e-6f)
        {
            float3 wi = instance.sf.toLocal(sd.V);
            float eta = instance.data.eta;
            float cosT;
            float F = evalFresnelDielectric(eta, wi.z, cosT);
            bool reflection = preferTransmission ? F >= 1.f : path.branch == 0u;
#if REALTIME_CAMERA_POLICY == 4
            if (!reflection)
            {
                // The discarded Fresnel lobes partition the complement of
                // the preferred path by the first interface where they differ.
                float mass = path.preferredProbability * F;
                if (mass > 0.f && path.length < maxBounces)
                {
                    float total = path.alternative.mass + mass;
                    if (sampleNext1D(path.sg) * total < mass)
                    {
                        path.alternative.origin = sd.computeRayOrigin(true);
                        path.alternative.direction = instance.sf.fromLocal(float3(-wi.x, -wi.y, wi.z));
                        path.alternative.relativeWeight = path.throughput / path.preferredProbability;
                        path.alternative.depth = path.length;
                        path.alternative.signature = path.signature * 16777619u ^ 1u;
                    }
                    path.alternative.mass = total;
                }
                path.preferredProbability *= 1.f - F;
            }
#endif
            path.split = 1u;
            // Shared emission before the split is integrated once across the
            // two siblings; emission reached after it keeps the branch weight.
            if (REALTIME_CAMERA_POLICY == 0) path.emission *= .5f;
            path.signature = path.signature * 16777619u ^ (reflection ? 1u : 2u);
            if (!reflection && F >= 1.f) { path.throughput = {}; path.terminated = 3u; return; }
            float3 wo = reflection ? float3(-wi.x,-wi.y,wi.z) : float3(-eta*wi.x,-eta*wi.y,-cosT);
            float3 transmission = sd.mtl.isThinSurface() ? instance.data.transmission : sqrt(instance.data.transmission);
            path.throughput *= reflection ? float3(F) : transmission * ((1.f-F)*eta*eta);
            path.direction = instance.sf.fromLocal(wo);
            path.origin = sd.computeRayOrigin(reflection);
            if (path.branch != 0u) sampleNext1D(path.sg);
            if (!all(isfinite(path.throughput)) || !all(isfinite(path.direction))) { path.terminated=5u; event(20); }
            event(REALTIME_CAMERA_POLICY == 3 ? 36u : 13u);
            return;
        }
    }
    BSDFSample sample = {};
#if REALTIME_CAMERA_POLICY == 1
    // Isolate the old camera choice/weight policy. Photon transport and the
    // receiver estimator remain unchanged; this is not the full thesis port.
    bool valid=sampleHRenderMaterial(gScene.materials,sd,material,path.sg,sample,1u,hints);
#else
    bool valid=material.sample(sd,path.sg,sample,true);
#endif
    if (!valid) { path.terminated=2u;event(11);return; }
    if (!all(isfinite(sample.wo)) || !all(isfinite(sample.weight)))
    { path.terminated=5u;event(20);return; }
    if (any(sample.weight<0.f))
    { path.terminated = 2u; event(11); return; }
    float3 weight = sample.weight;
    // Falcor's PBRT dielectric instance samples importance throughput. Camera
    // transport needs its radiance eta^2, while Standard already includes it.
    if (sd.mtl.getMaterialType() == MaterialType::PBRTDielectric && sample.isLobe(LobeType::Transmission))
    {
        float ior = float(sd.mtl.getIoR());
        float eta = sd.frontFacing ? sd.IoR/ior : ior/sd.IoR;
        weight *= eta*eta;
    }
    path.throughput *= weight;
    if (!all(isfinite(path.throughput))) { path.terminated=5u;event(20);return; }
    path.signature = path.signature * 16777619u ^ (sample.isLobe(LobeType::Transmission) ? 2u : 1u);
    path.origin = sd.computeRayOrigin(sample.isLobe(LobeType::Reflection)); path.direction = sample.wo;
    event(REALTIME_CAMERA_POLICY == 1 ? 36u : 14u);
}

void traceCameraPath(inout CameraPath path, uint firstBounce)
{
    RayDesc ray;
    ray.Origin = path.origin;
    ray.Direction = path.direction;
    ray.TMin = 0.f;
    ray.TMax = 10000.f;
    uint segments = 0u;
    for (uint bounce = firstBounce; bounce < maxBounces && path.terminated == 0u; ++bounce)
    {
        TraceRay(gScene.rtAccel, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, path);
        ++segments;
        ray.Origin = path.origin;
        ray.Direction = path.direction;
    }
    addCounter(47u, segments);
    if (path.terminated == 0u) event(10);
    uint index = terminalIndex(DispatchRaysIndex().xy, path.branch);
    if (gTerminals[index].position.w == 0.f)
    {
        Terminal t = {};
        float scale = path.split != 0u || REALTIME_CAMERA_POLICY != 0 ? 1.f : .5f;
        t.emission = float4(path.emission * scale, 1);
        t.view.w = float(path.terminated == 0u ? 4u : path.terminated);
        t.key.w = path.signature;
        gTerminals[index] = t;
    }
}

[shader("raygeneration")]
void rayGen()
{
    uint2 pixel = DispatchRaysIndex().xy;
    const uint pathBudget = REALTIME_CAMERA_POLICY == 0 ? 2u : 1u;
    // A policy switch must not leave a previous second receiver or its emission.
    if (pathBudget == 1u) gTerminals[terminalIndex(pixel,1u)] = {};
    for (uint branch=0u; branch<pathBudget; ++branch)
    {
        uint index = terminalIndex(pixel,branch);
        gTerminals[index] = {};
        CameraPath path = {};
        path.branch = branch; path.throughput = float3(1); path.signature = 2166136261u;
#if REALTIME_CAMERA_POLICY == 4
        path.preferredProbability = 1.f;
#endif
        path.sg = UniformSampleGenerator(pixel, seed ^ (epoch * 747796405u) ^ (splitCamera ? 0u : branch * 2891336453u));
        float2 jitter = jitterCamera ? sampleNext2D(path.sg) : float2(.5f);
        float2 p = (float2(pixel) + jitter) / float2(screenDim);
        float2 ndc = p * float2(2,-2) + float2(-1,1);
        let camera = gScene.camera.data;
        path.origin = camera.posW;
        path.direction = normalize(ndc.x*camera.cameraU + ndc.y*camera.cameraV + camera.cameraW);
        traceCameraPath(path, 0u);
#if REALTIME_CAMERA_POLICY == 4
        if (path.alternative.mass > 0.f)
        {
            CameraPath tail = {};
            tail.branch = 1u;
            tail.origin = path.alternative.origin;
            tail.direction = path.alternative.direction;
            tail.throughput = path.alternative.relativeWeight * path.alternative.mass;
            tail.signature = path.alternative.signature;
            tail.length = path.alternative.depth;
            tail.sg = UniformSampleGenerator(pixel, seed ^ (epoch * 747796405u) ^ 2891336453u);
            traceCameraPath(tail, path.alternative.depth);
        }
#endif
        // Until the first split both siblings have identical RNG and primary
        // jitter. If no split occurred, integrate this identical path once.
        if (stage>=6u && splitCamera && branch==0u && path.split==0u)
        {
            Terminal t=gTerminals[index];
            t.throughput.rgb*=2.f;t.emission.rgb*=2.f;
            gTerminals[index]=t;
            gTerminals[terminalIndex(pixel,1u)]={};
            break;
        }
    }
}
