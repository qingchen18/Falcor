// Desktop port of HRender 5.2 SSPM photon generation.
// Local compatibility sampling and safe float-CAS screen accumulation live outside Falcor core.
#include "Utils/Math/MathConstants.slangh"
import HRender.Shaders.LegacySampling;
import Scene.Raytracing;
import Utils.Math.MathHelpers;
import Utils.Sampling.SampleGenerator;
import Scene.Material.MaterialFactory;
import Rendering.Lights.LightHelpers;
import Utils.Color.ColorHelpers;

cbuffer PerFrame
{
    uint2 screenDim;
    float4x4 viewProjMat;
    uint gFrameCount;
    uint gRandomSeed;
    uint gMaxRecursion;
    uint gSamplingMode;
    float gGlobalRejection;
    float gEmissiveScale;
    float gSpecRoughCutoff;
    float gAnalyticInvPdf;
    float gDepthTolerance;
    bool gEnableGlobal;
    bool gEnableCaustic;
};

Texture2D<int> gLightSample;
StructuredBuffer<uint> gNumPhotonsPerEmissive;
Texture2D<float4> gDiffuseDepth;
RWByteAddressBuffer gFluxBits;
RWStructuredBuffer<uint> gCounters;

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

void countEvent(uint index)
{
    uint ignored;
    InterlockedAdd(gCounters[index], 1u, ignored);
}

uint makeSeed(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

void atomicAddFloat(uint address, float contribution)
{
    uint expected = gFluxBits.Load(address);
    [loop]
    while (true)
    {
        uint desired = asuint(asfloat(expected) + contribution);
        uint original;
        gFluxBits.InterlockedCompareExchange(address, expected, desired, original);
        if (original == expected) break;
        expected = original;
    }
}

void accumulatePhoton(uint2 pixel, float3 value)
{
    uint address = (pixel.y * screenDim.x + pixel.x) * 12u;
    atomicAddFloat(address, value.x);
    atomicAddFloat(address + 4u, value.y);
    atomicAddFloat(address + 8u, value.z);
}

float3 toWorld(float3 axis, float3 direction)
{
    float3 tangent = normalize(cross(axis, abs(axis.x) < 0.99f ? float3(1,0,0) : float3(0,1,0)));
    float3 bitangent = cross(tangent, axis);
    return direction.x * tangent + direction.y * bitangent + direction.z * axis;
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
    uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
    let material = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), hints);
    let properties = material.getProperties(sd);
    BSDFSample sample = {};
    bool valid = sampleHRenderMaterial(gScene.materials, sd, material, data.sg, sample, gSamplingMode, hints);
    if (!valid || !all(isfinite(sample.weight)) || !all(isfinite(sample.wo)) || any(sample.weight < 0.f))
    {
        data.terminated = true;
        countEvent(6);
        return;
    }
    data.origin = sd.computeRayOrigin(!sample.isLobe(LobeType::Transmission));
    data.direction = sample.wo;
    data.thp *= sample.weight;
    data.diffuseHit = sample.isLobe(LobeType::Diffuse) || (sample.isLobe(LobeType::Reflection) && properties.roughness > gSpecRoughCutoff);
    data.normal = sd.faceN;
    if (!all(isfinite(data.thp)) || any(data.thp < 0.f))
    {
        data.terminated = true;
        countEvent(6);
    }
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
    uint2 launchIndex = DispatchRaysIndex().xy;
    uint2 launchDim = DispatchRaysDimensions().xy;
    int lightIndex = gLightSample[launchIndex];
    if (lightIndex == 0) return;
    countEvent(0);
    RayData data;
    data.thp = float3(1.f);
    data.origin = float3(0.f);
    data.terminated = false;
    data.direction = float3(0.f);
    data.diffuseHit = false;
    data.normal = float3(0.f);
    uint seed = makeSeed(launchIndex.y * launchDim.x + launchIndex.x + gRandomSeed);
    data.sg = SampleGenerator(launchIndex, seed + gFrameCount);

    bool analytic = lightIndex < 0;
    uint lightID = uint(analytic ? -lightIndex - 1 : lightIndex - 1);
    float inversePdf = gAnalyticInvPdf;
    float3 lightPos = float3(0.f);
    float3 lightDir = float3(0,1,0);
    float3 lightIntensity = float3(0.f);
    float lightArea = 1.f;
    float openingAngle = M_PI;
    float penumbraAngle = 0.f;
    uint kind = 0;
    if (analytic)
    {
        if (lightID >= gScene.getLightCount()) return;
        LightData light = gScene.getLight(lightID);
        if (light.type != uint(LightType::Point)) return;
        lightPos = light.posW;
        lightDir = light.dirW;
        lightIntensity = light.intensity;
        openingAngle = light.openingAngle;
        penumbraAngle = light.penumbraAngle;
        kind = openingAngle < M_PI * 0.5f ? 2u : 0u;
    }
    else
    {
        LightCollection collection = gScene.lightCollection;
        uint photonCount = gNumPhotonsPerEmissive[lightID];
        if (photonCount == 0) return;
        inversePdf = 1.f / float(photonCount);
        EmissiveTriangle triangle = collection.getTriangle(lightID);
        float3 barycentrics = sample_triangle(sampleNext2D(data.sg));
        lightPos = triangle.getPosition(barycentrics);
        lightDir = triangle.normal;
        lightArea = triangle.area;
        lightIntensity = gScene.materials.evalEmissive(triangle.materialID, triangle.getTexCoord(barycentrics)) * gEmissiveScale;
        kind = 1;
    }
    float3 random = sampleNext3D(data.sg);
    float directionPdf = 0.f;
    float3 direction;
    if (kind == 0)
    {
        direction = sample_sphere(random.xy);
        directionPdf = M_1_4PI;
    }
    else if (kind == 1) direction = sample_cosine_hemisphere_polar(random.xy, directionPdf);
    else
    {
        float cosine = cos(openingAngle - penumbraAngle * random.z);
        direction = sample_cone(random.xy, cosine);
        directionPdf = 1.f / max(1e-20f, M_2PI * (1.f - cosine));
    }
    direction = toWorld(lightDir, direction);
    float3 lightFlux = lightIntensity * inversePdf;
    if (!analytic) lightFlux *= abs(dot(lightDir, direction)) * lightArea;
    lightFlux /= analytic ? float(launchDim.x * launchDim.y) * directionPdf : directionPdf;
    if (!all(isfinite(lightFlux))) { countEvent(6); return; }
    RayDesc ray;
    ray.Origin = lightPos + 0.01f * direction;
    ray.Direction = direction;
    ray.TMin = 0.01f;
    ray.TMax = 1000.f;
    bool wasSpecular = false;
    [loop]
    for (uint bounce = 0; bounce < gMaxRecursion && !data.terminated; ++bounce)
    {
        float3 photonFlux = lightFlux * data.thp;
        TraceRay(gScene.rtAccel, 0, 0xff, 0, rayTypeCount, 0, ray, data);
        if (data.terminated) break;
        bool diffuse = data.diffuseHit;
        float roulette = sampleNext1D(data.sg);
        if (diffuse && (roulette <= gGlobalRejection || wasSpecular))
        {
            countEvent(1);
            countEvent(wasSpecular ? 2u : 3u);
            if ((wasSpecular && gEnableCaustic) || (!wasSpecular && gEnableGlobal))
            {
                if (!wasSpecular) photonFlux /= gGlobalRejection;
                float4 projected = mul(viewProjMat, float4(data.origin, 1.f));
                if (!all(isfinite(projected)) || projected.w <= 0.f)
                { countEvent(5); }
                else
                {
                    float3 ndc = projected.xyz / projected.w;
                    float2 coord = ndc.xy * float2(0.5f, -0.5f) + 0.5f;
                    if (any(coord < 0.f) || any(coord >= 1.f) || ndc.z < 0.f || ndc.z > 1.f)
                    { countEvent(5); }
                    else
                    {
                        uint2 pixel = uint2(coord * float2(screenDim));
                        if (abs(ndc.z - gDiffuseDepth[pixel].w) <= gDepthTolerance)
                        {
                            float3 contribution = photonFlux * 100.f * abs(dot(ray.Direction, data.normal));
                            if (all(isfinite(contribution)) && all(contribution >= 0.f))
                            { accumulatePhoton(pixel, contribution); countEvent(4); }
                            else countEvent(6);
                        }
                        else countEvent(7);
                    }
                }
            }
        }
        float survival = min(1.f, max(0.f, luminance(data.thp)));
        if (sampleNext1D(data.sg) < 1.f - survival || survival <= 0.f) break;
        data.thp /= survival;
        if (bounce == 0) wasSpecular = !diffuse;
        wasSpecular = wasSpecular && !diffuse;
        ray.Origin = data.origin;
        ray.Direction = data.direction;
    }
}
