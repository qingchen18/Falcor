// HRender desktop VBufferPM: specular transport followed by a rough terminal hit.
import Scene.Raytracing;
import Scene.Material.MaterialFactory;
import Utils.Sampling.UniformSampleGenerator;
import Utils.Math.MathHelpers;
import HRender.Shaders.LegacySampling;

cbuffer PerFrame
{
    uint gSamplingMode;
    uint gMaxPathLength;
    float gRoughnessCutoff;
    uint gHistoryValid;
};

RWTexture2D<PackedHitInfo> gVBuffer;
RWTexture2D<float4> gViewWorld;
RWTexture2D<float4> gThp;
RWTexture2D<float4> gEmissive;
RWTexture2D<float4> gPosW;
RWTexture2D<float4> gNormalWRoughnessMaterialID;
RWTexture2D<float4> gDiffuseRadianceHitDist;
RWTexture2D<float4> SVGF_NormalW;
RWTexture2D<float2> SVGF_NormalFwidth;
RWTexture2D<float> gLinDepth;
RWTexture2D<float2> gMVec;
RWTexture2D<float4> gDiffuseDepth;
RWTexture2D<float4> gPathInfo;
RWStructuredBuffer<uint> gStatistics;

// Statistics layout matches VBufferPM::Statistics, reset on every execute.
void count(uint index) { InterlockedAdd(gStatistics[index], 1u); }

struct RayData
{
    float3 throughput;
    uint terminated;
    float3 origin;
    uint pathLength;
    float3 direction;
    float pathDistance;
    uint transmissions;
    UniformSampleGenerator sg;
};

struct DepthData { uint hit; };

TriangleHit currentTriangle(BuiltInTriangleIntersectionAttributes attributes)
{
    TriangleHit hit;
    hit.instanceID = getGeometryInstanceID();
    hit.primitiveIndex = PrimitiveIndex();
    hit.barycentrics = attributes.barycentrics;
    return hit;
}

void writeTerminal(uint2 pixel, TriangleHit hit, VertexData vertex, ShadingData sd,
                   BSDFProperties properties, RayData path)
{
    float viewZ = -mul(gScene.camera.data.viewMat, float4(vertex.posW, 1.f)).z;
    float3 normal = properties.guideNormal;
    if (!all(isfinite(vertex.posW)) || !all(isfinite(normal)) ||
        !all(isfinite(path.throughput)) || !isfinite(viewZ))
    {
        count(7);
        return;
    }
    gVBuffer[pixel] = HitInfo(hit).pack();
    gViewWorld[pixel] = float4(-WorldRayDirection(), 1.f);
    gThp[pixel] = float4(path.throughput, 1.f);
    gEmissive[pixel] = float4(properties.emission, 1.f);
    gPosW[pixel] = float4(vertex.posW, 1.f);
    gNormalWRoughnessMaterialID[pixel] = float4(ndir_to_oct_unorm(normal), properties.roughness, 0.f);
    gDiffuseRadianceHitDist[pixel] = float4(properties.diffuseReflectionAlbedo, viewZ);
    SVGF_NormalW[pixel] = float4(normal, 1.f);
    SVGF_NormalFwidth[pixel] = {};
    gLinDepth[pixel] = viewZ;
    if (gHistoryValid != 0u)
    {
        float3 previous = gScene.getPrevPosW(hit);
        float4 previousH = mul(gScene.camera.data.prevViewProjMatNoJitter, float4(previous, 1.f));
        float4 currentH = mul(gScene.camera.data.viewProjMatNoJitter, float4(vertex.posW, 1.f));
        if (all(isfinite(previousH)) && all(isfinite(currentH)) && previousH.w > 1e-6f && currentH.w > 1e-6f)
        {
            // Terminal projection, not primary pixel: refracted/mirror terminal
            // points need not lie on the original pinhole ray. Subtracting the
            // current projection removes their static offset. This remains a
            // terminal-point approximation for moving optical paths.
            float2 pixelCenter = float2(pixel) + 0.5f;
            float2 motion = calcMotionVector(pixelCenter, previousH, DispatchRaysDimensions().xy)
                          - calcMotionVector(pixelCenter, currentH, DispatchRaysDimensions().xy);
            if (all(isfinite(motion))) gMVec[pixel] = motion;
            else count(7);
        }
    }
    gPathInfo[pixel] = float4(float(path.pathLength), path.pathDistance, float(path.transmissions), float(sd.materialID));
    count(0);
}

[shader("miss")]
void primaryMiss(inout RayData path)
{
    path.terminated = 1;
    count(1);
}

[shader("anyhit")]
void primaryAnyHit(inout RayData path, BuiltInTriangleIntersectionAttributes attributes)
{
    let instance = getGeometryInstanceID();
    VertexData vertex = getVertexData(instance, PrimitiveIndex(), attributes);
    if (gScene.materials.alphaTest(vertex, gScene.getMaterialID(instance), 0.f)) IgnoreHit();
}

[shader("closesthit")]
void primaryClosestHit(inout RayData path, BuiltInTriangleIntersectionAttributes attributes)
{
    TriangleHit hit = currentTriangle(attributes);
    VertexData vertex = gScene.getVertexData(hit);
    ShadingData sd = gScene.materials.prepareShadingData(vertex, gScene.getMaterialID(hit.instanceID), -WorldRayDirection());
    uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
    let material = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), hints);
    let properties = material.getProperties(sd);
    path.pathLength++;
    path.pathDistance += RayTCurrent();
    // A rough terminal surface is a receiver, even if its outgoing BSDF has no
    // valid sample. Do not scatter past it or consume uninitialized sample data.
    if (properties.roughness > gRoughnessCutoff)
    {
        writeTerminal(DispatchRaysIndex().xy, hit, vertex, sd, properties, path);
        path.terminated = 1;
        return;
    }
    BSDFSample sample;
    bool valid = sampleHRenderMaterial(gScene.materials, sd, material, path.sg, sample, gSamplingMode, hints);
    if (!valid)
    {
        path.terminated = 1;
        count(4);
        return;
    }
    if (!all(isfinite(sample.wo)) || !all(isfinite(sample.weight)) || !isfinite(sample.pdf))
    {
        path.terminated = 1;
        count(7);
        return;
    }
    path.throughput *= sample.weight;
    if (!all(isfinite(path.throughput))) { path.terminated = 1; count(7); return; }
    if (sample.isLobe(LobeType::Transmission)) { count(2); path.transmissions++; }
    else count(3);
    path.origin = sd.computeRayOrigin(sample.isLobe(LobeType::Reflection));
    path.direction = sample.wo;
}

[shader("miss")]
void depthMiss(inout DepthData depth)
{
    // Keep the primary result. Old code reused its miss shader and erased it.
    depth.hit = 0;
}

[shader("anyhit")]
void depthAnyHit(inout DepthData depth, BuiltInTriangleIntersectionAttributes attributes)
{
    let instance = getGeometryInstanceID();
    VertexData vertex = getVertexData(instance, PrimitiveIndex(), attributes);
    uint materialID = gScene.getMaterialID(instance);
    if (gScene.materials.alphaTest(vertex, materialID, 0.f)) { IgnoreHit(); return; }
    ShadingData sd = gScene.materials.prepareShadingData(vertex, materialID, -WorldRayDirection());
    let material = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f));
    if (material.getProperties(sd).roughness <= gRoughnessCutoff) IgnoreHit();
}

[shader("closesthit")]
void depthClosestHit(inout DepthData depth, BuiltInTriangleIntersectionAttributes attributes)
{
    VertexData vertex = getVertexData(getGeometryInstanceID(), PrimitiveIndex(), attributes);
    float4 projected = mul(gScene.camera.data.viewProjMatNoJitter, float4(vertex.posW, 1.f));
    float z = projected.z / projected.w;
    if (all(isfinite(vertex.posW)) && isfinite(z))
    {
        gDiffuseDepth[DispatchRaysIndex().xy] = float4(vertex.posW, z);
        depth.hit = 1;
        count(6);
    }
    else count(7);
}

[shader("raygeneration")]
void rayGen()
{
    uint2 pixel = DispatchRaysIndex().xy;
    uint2 dimensions = DispatchRaysDimensions().xy;
    RayData path = {};
    path.throughput = float3(1.f);
    path.sg = UniformSampleGenerator(pixel, 0u);
    // The old camera stage consumed jitter2D + lens2D, even with both disabled.
    sampleNext2D(path.sg);
    sampleNext2D(path.sg);
    Ray cameraRay = gScene.camera.computeRayPinhole(pixel, dimensions, false);
    RayDesc ray = cameraRay.toRayDesc();
    path.origin = ray.Origin;
    path.direction = ray.Direction;
    for (uint bounce = 0; bounce < gMaxPathLength; ++bounce)
    {
        TraceRay(gScene.rtAccel, RAY_FLAG_FORCE_NON_OPAQUE, 0xff, 0, getRayTypeCount(), 0, ray, path);
        if (path.terminated != 0u) break;
        ray.Origin = path.origin;
        ray.Direction = path.direction;
        ray.TMin = 0.f;
    }
    if (path.terminated == 0u) count(5);
    DepthData depth = {};
    TraceRay(gScene.rtAccel, RAY_FLAG_FORCE_NON_OPAQUE, 0xff, 1, getRayTypeCount(), 1, cameraRay.toRayDesc(), depth);
}
