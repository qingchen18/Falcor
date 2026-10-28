// Active legacy 2x2 gather. Instance slots 0/1 are caustic/global, masks 1/2.
#include "Utils/Math/MathConstants.slangh"
import Scene.Raytracing;
import Scene.Intersection;
import Scene.Material.MaterialFactory;
import Utils.Sampling.SampleGenerator;

cbuffer CB
{
    float gCausticRadius;
    float gGlobalRadius;
    uint gFrameCount;
    uint gCollectCausticPhotons;
    uint gCollectGlobalPhotons;
    uint2 gScreenDimensions;
};

struct PhotonAabb { float3 minimum; float3 maximum; };
Texture2D<PackedHitInfo> gVBuffer;
Texture2D<float4> gViewWorld;
Texture2D<float> gLinDepth;
Texture2D<float4> gPosW;
RWTexture2D<float4> gRadianceMap;
RaytracingAccelerationStructure gPhotonAS;
Texture2D<float4> gPhotonFlux[2];
Texture2D<float4> gPhotonDir[2];
StructuredBuffer<PhotonAabb> gPhotonAABB[2];

struct RayData
{
    float3 radiance;
    uint pad;
    PackedHitInfo packedHitInfo;
    SampleGenerator sg;
};
struct SphereAttributes { float2 unused; };

[shader("miss")]
void miss(inout RayData data : SV_RayPayload) {}

[shader("anyhit")]
void anyHit(inout RayData data : SV_RayPayload, SphereAttributes attributes : SV_IntersectionAttributes)
{
    const uint slot = InstanceIndex();
    const uint index = PrimitiveIndex();
    const uint2 uv = uint2(index / 512u, index % 512u);
    float3 flux, direction;
    if (slot == 0) { flux = gPhotonFlux[0][uv].xyz; direction = gPhotonDir[0][uv].xyz; }
    else { flux = gPhotonFlux[1][uv].xyz; direction = gPhotonDir[1][uv].xyz; }
    const TriangleHit hit = HitInfo(data.packedHitInfo).getTriangleHit();
    const VertexData vertex = gScene.getVertexData(hit);
    const uint materialID = gScene.getMaterialID(hit.instanceID);
    ShadingData sd = gScene.materials.prepareShadingData(vertex, materialID, -WorldRayDirection());
    let material = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), (uint)MaterialInstanceHints::AdjustShadingNormal);
    data.radiance += material.eval(sd, -direction, data.sg) * flux;
    // Accumulate every sphere; accepting a hit must not shorten subsequent traversal.
    IgnoreHit();
}

[shader("intersection")]
void intersection()
{
    const uint slot = InstanceIndex();
    const uint index = PrimitiveIndex();
    PhotonAabb bounds;
    if (slot == 0) bounds = gPhotonAABB[0][index];
    else bounds = gPhotonAABB[1][index];
    const float3 center = (bounds.minimum + bounds.maximum) * 0.5f;
    const float radius = slot == 0 ? gCausticRadius : gGlobalRadius;
    const float3 delta = ObjectRayOrigin() - center;
    SphereAttributes attributes;
    attributes.unused = float2(0.f);
    if (dot(delta, delta) < radius * radius) ReportHit(RayTCurrent(), 0, attributes);
}

[shader("raygeneration")]
void rayGen()
{
    const uint2 output = DispatchRaysIndex().xy;
    const uint2 pixel = output * 2u;
    if (any(pixel >= gScreenDimensions)) return;
    gRadianceMap[output] = float4(0.f);
    RayData data;
    data.radiance = float3(0.f); data.pad = 0;
    data.packedHitInfo = gVBuffer[pixel];
    data.sg = SampleGenerator(output, gFrameCount);
    const HitInfo hit = HitInfo(data.packedHitInfo);
    if (!hit.isValid() || gPosW[pixel].w == 0.f) return;
    RayDesc ray;
    ray.Origin = gPosW[pixel].xyz;
    ray.Direction = -gViewWorld[pixel].xyz;
    ray.TMin = 1e-6f; ray.TMax = 2e-6f;
    const uint flags = RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | RAY_FLAG_SKIP_TRIANGLES;
    float3 radiance = float3(0.f);
    if (gCollectCausticPhotons != 0)
    {
        TraceRay(gPhotonAS, flags, 1, 0, getRayTypeCount(), 0, ray, data);
        radiance += data.radiance / (M_PI * gCausticRadius * gCausticRadius);
        data.radiance = float3(0.f);
    }
    if (gCollectGlobalPhotons != 0)
    {
        TraceRay(gPhotonAS, flags, 2, 0, getRayTypeCount(), 0, ray, data);
        radiance += data.radiance / (M_PI * gGlobalRadius * gGlobalRadius);
    }
    gRadianceMap[output] = float4(radiance, gLinDepth[pixel]);
}
