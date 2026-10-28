// Falcor 5.2 photon transport, with bounded stores and per-photon deterministic RNG.
#include "Utils/Math/MathConstants.slangh"
import HRender.Shaders.LegacySampling;
import Scene.Raytracing;
import Utils.Math.MathHelpers;
import Utils.Sampling.SampleGenerator;
import Scene.Material.MaterialFactory;
import Rendering.Lights.LightHelpers;
import Utils.Color.ColorHelpers;

cbuffer CB
{
    uint gFrameCount;
    uint gSeed;
    uint gMaxRecursion;
    uint gSamplingMode;
    float gCausticRadius;
    float gGlobalRadius;
    float gGlobalRejection;
    float gEmissiveScale;
    float gSpecRoughCutoff;
    uint gMultiDiffuseCaustic;
    uint2 gCapacity;
};

struct PhotonAabb { float3 minimum; float3 maximum; };
Texture2D<int> gLightSample;
StructuredBuffer<uint> gNumPhotonsPerEmissive;
StructuredBuffer<uint> gNumPhotonsPerLight;
RWStructuredBuffer<uint> gPhotonCounter;
RWStructuredBuffer<PhotonAabb> gPhotonAABB[2];
RWTexture2D<float4> gPhotonFlux[2];
RWTexture2D<float4> gPhotonDir[2];

struct RayData
{
    float3 thp;
    float3 origin;
    bool terminated;
    float3 direction;
    bool diffuseHit;
    SampleGenerator sg;
    float3 normal;
};

uint makeSeed(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

float3 toWorld(float3 axis, float3 direction)
{
    float3 tangent = normalize(cross(axis, abs(axis.x) < 0.99f ? float3(1,0,0) : float3(0,1,0)));
    return direction.x * tangent + direction.y * cross(tangent, axis) + direction.z * axis;
}

void storePhoton(uint slot, float3 position, float3 direction, float3 flux, float3 normal)
{
    uint index;
    InterlockedAdd(gPhotonCounter[slot], 1u, index);
    if (index >= gCapacity[slot]) return;
    const uint2 uv = uint2(index / 512u, index % 512u);
    const float radius = slot == 0 ? gCausticRadius : gGlobalRadius;
    PhotonAabb aabb;
    aabb.minimum = position - radius;
    aabb.maximum = position + radius;
    const float theta = acos(clamp(normal.y, -1.f, 1.f));
    const float phi = atan2(normal.z, normal.x);
    // Static branches keep resource-array access uniform across D3D12 implementations.
    if (slot == 0)
    {
        gPhotonAABB[0][index] = aabb;
        gPhotonFlux[0][uv] = float4(flux, theta);
        gPhotonDir[0][uv] = float4(direction, phi);
    }
    else
    {
        gPhotonAABB[1][index] = aabb;
        gPhotonFlux[1][uv] = float4(flux, theta);
        gPhotonDir[1][uv] = float4(direction, phi);
    }
}

[shader("miss")]
void miss(inout RayData data : SV_RayPayload) { data.terminated = true; }

[shader("closesthit")]
void closestHit(inout RayData data : SV_RayPayload, BuiltInTriangleIntersectionAttributes attribs : SV_IntersectionAttributes)
{
    GeometryInstanceID instanceID = getGeometryInstanceID();
    VertexData vertex = getVertexData(instanceID, PrimitiveIndex(), attribs);
    uint materialID = gScene.getMaterialID(instanceID);
    ShadingData sd = gScene.materials.prepareShadingData(vertex, materialID, -WorldRayDirection());
    const uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
    let material = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), hints);
    let properties = material.getProperties(sd);
    BSDFSample sample = {};
    bool valid = sampleHRenderMaterial(gScene.materials, sd, material, data.sg, sample, gSamplingMode, hints);
    if (!valid || !all(isfinite(sample.weight)) || !all(isfinite(sample.wo)) || any(sample.weight < 0.f))
    { data.terminated = true; return; }
    data.origin = sd.computeRayOrigin(!sample.isLobe(LobeType::Transmission));
    data.direction = sample.wo;
    data.thp *= sample.weight;
    data.diffuseHit = sample.isLobe(LobeType::Diffuse) || (sample.isLobe(LobeType::Reflection) && properties.roughness > gSpecRoughCutoff);
    data.normal = sd.faceN;
    if (!all(isfinite(data.thp)) || any(data.thp < 0.f)) data.terminated = true;
}

[shader("anyhit")]
void anyHit(inout RayData data : SV_RayPayload, BuiltInTriangleIntersectionAttributes attribs : SV_IntersectionAttributes)
{
    GeometryInstanceID instanceID = getGeometryInstanceID();
    VertexData vertex = getVertexData(instanceID, PrimitiveIndex(), attribs);
    if (gScene.materials.alphaTest(vertex, gScene.getMaterialID(instanceID), 0.f)) IgnoreHit();
}

[shader("raygeneration")]
void rayGen()
{
    const uint2 launch = DispatchRaysIndex().xy;
    const uint2 dimensions = DispatchRaysDimensions().xy;
    const int assignment = gLightSample[launch];
    if (assignment == 0) return;
    RayData data;
    data.thp = float3(1.f); data.origin = float3(0.f); data.terminated = false;
    data.direction = float3(0.f); data.diffuseHit = false; data.normal = float3(0.f);
    data.sg = SampleGenerator(launch, makeSeed(launch.y * dimensions.x + launch.x + gSeed) + gFrameCount);
    const bool analytic = assignment < 0;
    const uint lightID = uint(analytic ? -assignment - 1 : assignment - 1);
    float3 lightPos = float3(0.f), lightDir = float3(0,1,0), lightIntensity = float3(0.f);
    float lightArea = 1.f, openingAngle = M_PI, penumbraAngle = 0.f;
    uint kind = 0;
    uint count;
    if (analytic) count = gNumPhotonsPerLight[lightID];
    else count = gNumPhotonsPerEmissive[lightID];
    if (count == 0) return;
    if (analytic)
    {
        if (lightID >= gScene.getLightCount()) return;
        LightData light = gScene.getLight(lightID);
        if (light.type != uint(LightType::Point)) return;
        lightPos = light.posW; lightDir = light.dirW; lightIntensity = light.intensity;
        openingAngle = light.openingAngle; penumbraAngle = light.penumbraAngle;
        kind = openingAngle < M_PI * 0.5f ? 2u : 0u;
    }
    else
    {
        EmissiveTriangle triangle = gScene.lightCollection.getTriangle(lightID);
        const float3 barycentrics = sample_triangle(sampleNext2D(data.sg));
        lightPos = triangle.getPosition(barycentrics); lightDir = triangle.normal; lightArea = triangle.area;
        lightIntensity = gScene.materials.evalEmissive(triangle.materialID, triangle.getTexCoord(barycentrics)) * gEmissiveScale;
        kind = 1;
    }
    const float3 random = sampleNext3D(data.sg);
    float directionPdf = 0.f;
    float3 direction;
    if (kind == 0) { direction = sample_sphere(random.xy); directionPdf = M_1_4PI; }
    else if (kind == 1) direction = sample_cosine_hemisphere_polar(random.xy, directionPdf);
    else
    {
        const float cosine = cos(openingAngle - penumbraAngle * random.z);
        direction = sample_cone(random.xy, cosine);
        directionPdf = 1.f / max(1e-20f, M_2PI * (1.f - cosine));
    }
    direction = toWorld(lightDir, direction);
    float3 lightFlux = lightIntensity / (float(count) * directionPdf);
    if (!analytic) lightFlux *= abs(dot(lightDir, direction)) * lightArea;
    if (!all(isfinite(lightFlux)) || any(lightFlux < 0.f)) return;
    RayDesc ray;
    ray.Origin = lightPos + 0.01f * direction; ray.Direction = direction;
    ray.TMin = 0.01f; ray.TMax = 1000.f;
    bool wasSpecular = false;
    [loop]
    for (uint bounce = 0; bounce < gMaxRecursion && !data.terminated; ++bounce)
    {
        float3 photonFlux = lightFlux * data.thp;
        TraceRay(gScene.rtAccel, 0, 0xff, 0, rayTypeCount, 0, ray, data);
        if (data.terminated) break;
        const bool diffuse = data.diffuseHit;
        const float roulette = sampleNext1D(data.sg);
        if (diffuse && (roulette <= gGlobalRejection || wasSpecular) && all(isfinite(photonFlux)))
        {
            if (!wasSpecular) photonFlux /= gGlobalRejection;
            storePhoton(wasSpecular ? 0u : 1u, data.origin, ray.Direction, photonFlux, data.normal);
        }
        const float survival = min(1.f, max(0.f, luminance(data.thp)));
        if (sampleNext1D(data.sg) < 1.f - survival || survival <= 0.f) break;
        data.thp /= survival;
        if (gMultiDiffuseCaustic != 0) wasSpecular = !diffuse;
        else
        {
            if (bounce == 0) wasSpecular = !diffuse;
            wasSpecular = wasSpecular && !diffuse;
        }
        ray.Origin = data.origin; ray.Direction = data.direction;
    }
}
