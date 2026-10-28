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
    uint gAdaptiveSSPM;
    uint gUpdateReceiverAtlas;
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
RWTexture2D<float4> sspmReceiverPosition;
RWTexture2D<float4> sspmReceiverNormalArea;
RWTexture2D<uint2> sspmReceiverSurface;
RWTexture2D<float4> sspmTerminalNormal;
RWTexture2D<uint2> sspmTerminalSurface;
RWTexture2D<float4> sspmV6TerminalTriangle0;
RWTexture2D<float4> sspmV6TerminalTriangle1;
RWTexture2D<float4> sspmV6TerminalTriangle2;
RWTexture2D<uint> sspmV6TerminalPrimitive;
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

struct DepthData
{
    uint hit;
    float3 position;
    float3 normal;
    uint2 surface;
};

bool isDiffuseReceiver(BSDFProperties properties)
{
    return any(properties.diffuseReflectionAlbedo > 1e-6f);
}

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
    if (gAdaptiveSSPM == 0u) gEmissive[pixel] = float4(properties.emission, 1.f);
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
    if (gAdaptiveSSPM != 0u)
    {
        sspmTerminalNormal[pixel] = float4(sd.getOrientedFaceNormal(), 1.f);
        sspmTerminalSurface[pixel] = uint2(hit.instanceID.index, uint(sd.materialID));
        StaticVertexData vertices[3];
        gScene.getVertexData(hit, vertices);
        float4x4 world = gScene.getWorldMatrix(hit.instanceID);
        sspmV6TerminalTriangle0[pixel] = float4(mul(world, float4(vertices[0].position, 1.f)).xyz, 1.f);
        sspmV6TerminalTriangle1[pixel] = float4(mul(world, float4(vertices[1].position, 1.f)).xyz, 1.f);
        sspmV6TerminalTriangle2[pixel] = float4(mul(world, float4(vertices[2].position, 1.f)).xyz, 1.f);
        sspmV6TerminalPrimitive[pixel] = hit.primitiveIndex;
    }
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
    if (gAdaptiveSSPM != 0u)
    {
        float3 emitted = path.throughput * properties.emission;
        if (all(isfinite(emitted)))
            gEmissive[DispatchRaysIndex().xy] += float4(emitted, 0.f);
        else count(7);
    }
    // A rough terminal surface is a receiver, even if its outgoing BSDF has no
    // valid sample. Do not scatter past it or consume uninitialized sample data.
    if (gAdaptiveSSPM != 0u ? isDiffuseReceiver(properties) : properties.roughness > gRoughnessCutoff)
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
    let properties = material.getProperties(sd);
    if (gAdaptiveSSPM != 0u ? !isDiffuseReceiver(properties) : properties.roughness <= gRoughnessCutoff) IgnoreHit();
}

[shader("closesthit")]
void depthClosestHit(inout DepthData depth, BuiltInTriangleIntersectionAttributes attributes)
{
    VertexData vertex = getVertexData(getGeometryInstanceID(), PrimitiveIndex(), attributes);
    if (gAdaptiveSSPM != 0u)
    {
        if (all(isfinite(vertex.posW)) && all(isfinite(vertex.faceNormalW)))
        {
            depth.hit = 1u;
            depth.position = vertex.posW;
            depth.normal = dot(-WorldRayDirection(), vertex.faceNormalW) >= 0.f ? vertex.faceNormalW : -vertex.faceNormalW;
            depth.surface = uint2(getGeometryInstanceID().index, gScene.getMaterialID(getGeometryInstanceID()));
        }
        return;
    }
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

RayDesc receiverRay(float2 imagePosition, uint2 dimensions)
{
    float2 ndc = imagePosition / float2(dimensions) * float2(2.f, -2.f) + float2(-1.f, 1.f);
    float3 direction = normalize(ndc.x * gScene.camera.data.cameraU + ndc.y * gScene.camera.data.cameraV
                               + gScene.camera.data.cameraW);
    RayDesc ray;
    ray.Origin = gScene.camera.data.posW;
    ray.Direction = direction;
    float invCos = 1.f / dot(normalize(gScene.camera.data.cameraW), direction);
    ray.TMin = gScene.camera.data.nearZ * invCos;
    ray.TMax = gScene.camera.data.farZ * invCos;
    return ray;
}

void writeReceiverAtlas(uint2 pixel, uint2 dimensions, DepthData center)
{
    if (center.hit == 0u) return;
    float4 projected = mul(gScene.camera.data.viewProjMatNoJitter, float4(center.position, 1.f));
    if (projected.w <= 0.f || !all(isfinite(projected))) return;
    gDiffuseDepth[pixel] = float4(center.position, projected.z / projected.w);
    count(6);

    // A plane-intersection footprint is only valid when all four corner rays
    // actually see this same planar receiver. Reject partially covered pixels;
    // this is a conservative visible-area estimate, not an exact edge integral.
    float3 corners[4];
    float2 offsets[4] = {float2(0.f, 0.f), float2(1.f, 0.f), float2(1.f, 1.f), float2(0.f, 1.f)};
    bool fullCoverage = true;
    for (uint i = 0u; i < 4u; ++i)
    {
        RayDesc ray = receiverRay(float2(pixel) + offsets[i], dimensions);
        float denominator = dot(center.normal, ray.Direction);
        if (abs(denominator) < 1e-5f) { fullCoverage = false; break; }
        float t = dot(center.normal, center.position - ray.Origin) / denominator;
        if (!isfinite(t) || t < ray.TMin || t > ray.TMax) { fullCoverage = false; break; }
        corners[i] = ray.Origin + t * ray.Direction;
        DepthData corner = {};
        TraceRay(gScene.rtAccel, RAY_FLAG_FORCE_NON_OPAQUE, 0xff, 1, getRayTypeCount(), 1, ray, corner);
        float planeTolerance = max(1e-6f, length(corners[i] - center.position) * 1e-3f);
        if (corner.hit == 0u || any(corner.surface != center.surface) || dot(corner.normal, center.normal) < 0.999f ||
            abs(dot(center.normal, corner.position - center.position)) > planeTolerance)
        { fullCoverage = false; break; }
    }
    if (!fullCoverage) return;
    float area = 0.5f * (length(cross(corners[1] - corners[0], corners[2] - corners[0])) +
                         length(cross(corners[2] - corners[0], corners[3] - corners[0])));
    if (!(area > 1e-12f) || !isfinite(area)) return;
    sspmReceiverPosition[pixel] = float4(center.position, 1.f);
    sspmReceiverNormalArea[pixel] = float4(center.normal, area);
    sspmReceiverSurface[pixel] = center.surface;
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
    if (gAdaptiveSSPM == 0u || gUpdateReceiverAtlas != 0u)
    {
        DepthData depth = {};
        TraceRay(gScene.rtAccel, RAY_FLAG_FORCE_NON_OPAQUE, 0xff, 1, getRayTypeCount(), 1, cameraRay.toRayDesc(), depth);
        if (gAdaptiveSSPM != 0u) writeReceiverAtlas(pixel, dimensions, depth);
    }
}
