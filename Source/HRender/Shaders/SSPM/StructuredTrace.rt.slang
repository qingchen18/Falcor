#include "StructuredCaustics.slangh"
import HRender.Shaders.TransportSampling;
import Scene.Raytracing;
import Utils.Math.MathHelpers;
import Utils.Geometry.GeometryHelpers;
import Scene.Material.MaterialFactory;
import Rendering.Lights.LightHelpers;

cbuffer StructuredFrame
{
    uint resolution;
    uint lightID;
};
RWStructuredBuffer<StructuredVertex> vertices;

struct Payload
{
    float3 position;
    uint phase; // 0 等待水面，1 等待 Lambert 接收面。
    float3 normal;
    uint valid;
    float3 direction;
    uint instance;
    float3 weight;
    uint padding;
};

[shader("miss")]
void miss(inout Payload p : SV_RayPayload) { p.valid = 0u; }

[shader("anyhit")]
void anyHit(inout Payload p : SV_RayPayload, BuiltInTriangleIntersectionAttributes a : SV_IntersectionAttributes)
{
    GeometryInstanceID id = getGeometryInstanceID();
    VertexData v = getVertexData(id, PrimitiveIndex(), a);
    if (gScene.materials.alphaTest(v, gScene.getMaterialID(id), 0.f)) IgnoreHit();
}

[shader("closesthit")]
void closestHit(inout Payload p : SV_RayPayload, BuiltInTriangleIntersectionAttributes a : SV_IntersectionAttributes)
{
    p.valid = 0u;
    GeometryInstanceID id = getGeometryInstanceID();
    VertexData v = getVertexData(id, PrimitiveIndex(), a);
    ShadingData sd = gScene.materials.prepareShadingData(v, gScene.getMaterialID(id), -WorldRayDirection());
    p.position = v.posW;
    p.normal = sd.getOrientedFaceNormal();
    p.instance = id.index;
    if (p.phase == 1u)
    {
        p.valid = isTransportReceiver(sd) ? 1u : 0u;
        return;
    }
    uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
    let material = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), hints);
    BSDFSample s = {};
    bool valid;
    if (!sampleWeightedTransmission(gScene.materials, sd, material.getProperties(sd), hints, s, valid) ||
        !valid || !s.isLobe(LobeType::DeltaTransmission)) return;
    // helper 返回 radiance 的确定性分量；这里转成光源 importance，和 G 的输运约定一致。
    float eta = transportEta(sd);
    float3 ns = material.getProperties(sd).guideNormal;
    float denominator = abs(dot(sd.V, sd.faceN) * dot(s.wo, ns));
    if (denominator == 0.f) return;
    p.weight = s.weight / (eta * eta) * abs(dot(sd.V, ns) * dot(s.wo, sd.faceN)) / denominator;
    p.direction = s.wo;
    p.valid = all(isfinite(p.weight)) && all(p.weight >= 0.f) ? 1u : 0u;
}

[shader("raygeneration")]
void rayGen()
{
    uint2 pixel = DispatchRaysIndex().xy;
    uint side = 2u * resolution + 1u;
    uint index = pixel.y * side + pixel.x;
    StructuredVertex v = (StructuredVertex)0;
    if (lightID != 0xffffffffu)
    {
        LightData light = gScene.getLight(lightID);
        float2 uv = float2(pixel) / float(2u * resolution);
        float3 local = sample_cone(uv, cos(light.openingAngle));
        float3 axis = light.dirW;
        float3 tangent = normalize(cross(axis, abs(axis.x) < .99f ? float3(1,0,0) : float3(0,1,0)));
        float3 direction = local.x * tangent + local.y * cross(tangent, axis) + local.z * axis;
        RayDesc ray;
        ray.Origin = light.posW + .01f * direction;
        ray.Direction = direction;
        ray.TMin = .01f;
        ray.TMax = 1000.f;
        Payload p = (Payload)0;
        TraceRay(gScene.rtAccel, 0, 0xff, 0, 1, 0, ray, p);
        if (p.valid != 0u)
        {
            v.water = p.instance;
            v.weight = p.weight;
            ray.Origin = computeRayOrigin(p.position, dot(p.direction,p.normal) >= 0.f ? p.normal : -p.normal);
            ray.Direction = p.direction;
            p.phase = 1u;
            TraceRay(gScene.rtAccel, 0, 0xff, 0, 1, 0, ray, p);
            if (p.valid != 0u)
            {
                v.position = p.position;
                v.normal = p.normal;
                v.receiver = p.instance + 1u;
            }
        }
    }
    vertices[index] = v;
}
