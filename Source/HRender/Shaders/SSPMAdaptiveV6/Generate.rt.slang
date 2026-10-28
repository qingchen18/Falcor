// Incident-power transport with independent source-normalized cross-fit folds.
#include "Utils/Math/MathConstants.slangh"
import Scene.Raytracing;
import Utils.Math.MathHelpers;
import Utils.Sampling.SampleGenerator;
import Scene.Material.MaterialFactory;
import Rendering.Lights.LightHelpers;

cbuffer GenerateCB
{
    uint2 screenDim;
    float4x4 viewProjMat;
    uint gFrameCount;
    uint gRandomSeed;
    uint gMaxBounces;
    float gNormalThreshold;
    float gPlaneTolerance;
    float gEmissiveScale;
    bool gEnableGlobal;
    bool gEnableCaustic;
    bool gOpaqueFastPath;
    bool gAuxCellAggregation;
};
Texture2D<int> gLightSample;
StructuredBuffer<uint2> gAnalyticQuotas;
StructuredBuffer<uint2> gEmissiveQuotas;
Texture2D<float4> gReceiverPosition;
Texture2D<float4> gReceiverNormalArea;
Texture2D<uint2> gReceiverSurface;
RWByteAddressBuffer gCausticBits;
RWByteAddressBuffer gGlobalBits;
RWStructuredBuffer<uint> gCounters;
#include "AuxReceiver.slangh"

struct RayData
{
    float3 power;
    float3 origin;
    float3 direction;
    SampleGenerator sg;
    uint terminated;
    uint allPriorSpecular;
    uint sawSpecular;
    uint bounce;
    uint fold;
    uint auxiliaryShard; // 76-byte payload including the 16-byte uniform SG.
};

[ForceInline]
void count(uint index)
{
    // Diagnostic events only. Compute the active count before narrowing to the
    // first lane, and never assume a varying event index is uniform. No DXR
    // thread-repacking operation occurs within this wave-intrinsic scope.
    if (WaveActiveAllEqual(index))
    {
        uint events = WaveActiveCountBits(true);
        if (WaveIsFirstLane()) InterlockedAdd(gCounters[index], events);
    }
    else InterlockedAdd(gCounters[index], 1u);
}
uint makeSeed(uint value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}
void atomicPower(RWByteAddressBuffer buffer, uint address, float value)
{
    uint expected = buffer.Load(address);
    [loop]
    while (true)
    {
        uint original;
        buffer.InterlockedCompareExchange(address, expected, asuint(asfloat(expected) + value), original);
        if (original == expected) break;
        expected = original;
    }
}
void accumulate(RWByteAddressBuffer buffer, uint2 pixel, float3 power, uint fold)
{
    uint address = (pixel.y * screenDim.x + pixel.x) * 32u + fold * 16u;
    atomicPower(buffer, address, power.x);
    atomicPower(buffer, address + 4u, power.y);
    atomicPower(buffer, address + 8u, power.z);
    uint ignored;
    buffer.InterlockedAdd(address + 12u, 1u, ignored);
}

bool deposit(float3 position, float3 faceNormal, uint2 surface, float3 power, bool caustic, uint fold)
{
    if ((caustic && !gEnableCaustic) || (!caustic && !gEnableGlobal)) return false;
    float4 projected = mul(viewProjMat, float4(position, 1.f));
    if (!all(isfinite(projected)) || projected.w <= 0.f) { count(5); return false; }
    float3 ndc = projected.xyz / projected.w;
    float2 uv = ndc.xy * float2(.5f, -.5f) + .5f;
    if (any(uv < 0.f) || any(uv >= 1.f) || ndc.z < 0.f || ndc.z > 1.f) { count(5); return false; }
    uint2 pixel = uint2(uv * float2(screenDim));
    float4 receiver = gReceiverPosition[pixel];
    float4 normalArea = gReceiverNormalArea[pixel];
    float3 delta = position - receiver.xyz;
    float footprint = sqrt(max(0.f, normalArea.w));
    bool matches = receiver.w > .5f && all(gReceiverSurface[pixel] == surface) &&
        dot(faceNormal, normalArea.xyz) >= gNormalThreshold && footprint > 0.f &&
        abs(dot(normalArea.xyz, delta)) <= max(1e-6f, gPlaneTolerance * footprint);
    if (!matches) { count(7); return false; }
    // Photon power already accounts for source and direction PDFs. Surface
    // density (power / receiver area) supplies the projection cosine once.
    if (caustic) accumulate(gCausticBits, pixel, power, fold);
    else accumulate(gGlobalBits, pixel, power, fold);
    count(4);
    return true;
}

[shader("miss")]
void miss(inout RayData path : SV_RayPayload) { path.terminated = 1u; }

[shader("anyhit")]
void anyHit(inout RayData path : SV_RayPayload, BuiltInTriangleIntersectionAttributes attributes : SV_IntersectionAttributes)
{
    let instance = getGeometryInstanceID();
    VertexData vertex = getVertexData(instance, PrimitiveIndex(), attributes);
    if (gScene.materials.alphaTest(vertex, gScene.getMaterialID(instance), 0.f)) IgnoreHit();
}

[shader("closesthit")]
void closestHit(inout RayData path : SV_RayPayload, BuiltInTriangleIntersectionAttributes attributes : SV_IntersectionAttributes)
{
    let instance = getGeometryInstanceID();
    VertexData vertex = getVertexData(instance, PrimitiveIndex(), attributes);
    uint materialID = gScene.getMaterialID(instance);
    ShadingData sd = gScene.materials.prepareShadingData(vertex, materialID, -WorldRayDirection());
    uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
    let material = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), hints);
    let properties = material.getProperties(sd);
    bool receiver = any(properties.diffuseReflectionAlbedo > 0.f);
    bool deposited = false;
    if (receiver)
    {
        count(1);
        bool caustic = path.allPriorSpecular != 0u && path.sawSpecular != 0u;
        if (caustic) count(2u);
        else count(3u);
        // Deposit the ARRIVING power, before sampling, throughput, or roulette.
        // Absorbing receivers and paths ending here still receive illumination.
        deposited = deposit(vertex.posW, sd.getOrientedFaceNormal(), uint2(instance.index, materialID), path.power, caustic, path.fold);
        // Independent fixed geometry patches need BOTH visible and hidden
        // photon hits. Fold powers estimate full sources, so combine at 1/2.
        depositAuxiliary(vertex.posW, sd.getOrientedFaceNormal(), uint2(instance.index, materialID), PrimitiveIndex(), .5f * path.power, caustic, path.auxiliaryShard);
    }
    if (path.bounce + 1u >= gMaxBounces)
    {
        path.terminated = 1u;
        if (deposited) count(9);
        return;
    }
    BSDFSample sample = {};
    bool valid = material.sample(sd, path.sg, sample, true);
    if (!valid || !all(isfinite(sample.wo)) || !all(isfinite(sample.weight)) || any(sample.weight < 0.f))
    {
        path.terminated = 1u;
        count(6);
        if (deposited) count(9);
        return;
    }
    float3 weight = sample.weight;
    // Native StandardBSDF returns radiance-mode eta^2 on specular transmission.
    // Photon power follows the adjoint/importance convention. Diffuse
    // transmission has no such factor and must not be corrected.
    if (sd.mtl.getMaterialType() == MaterialType::Standard && sample.isLobe(LobeType::Transmission) && !sample.isLobe(LobeType::Diffuse))
    {
        float ior = float(sd.mtl.getIoR());
        float eta = sd.frontFacing ? sd.IoR / ior : ior / sd.IoR;
        weight /= max(eta * eta, 1e-12f);
    }
    path.power *= weight;
    if (!all(isfinite(path.power)) || any(path.power < 0.f)) { path.terminated = 1u; count(6); return; }
    if (!any(path.power > 0.f)) { path.terminated = 1u; if (deposited) count(9); return; }
    if (path.bounce >= 2u)
    {
        float survival = clamp(max(weight.x, max(weight.y, weight.z)), .05f, .95f);
        if (sampleNext1D(path.sg) >= survival) { path.terminated = 1u; if (deposited) count(9); return; }
        path.power /= survival;
    }
    bool specular = !sample.isLobe(LobeType::Diffuse);
    path.allPriorSpecular = path.allPriorSpecular != 0u && specular ? 1u : 0u;
    path.sawSpecular = path.sawSpecular != 0u || specular ? 1u : 0u;
    path.origin = sd.computeRayOrigin(sample.isLobe(LobeType::Reflection));
    path.direction = sample.wo;
}

float3 toWorld(float3 axis, float3 local)
{
    float3 tangent = normalize(cross(axis, abs(axis.x) < .99f ? float3(1,0,0) : float3(0,1,0)));
    return tangent * local.x + cross(axis, tangent) * local.y + axis * local.z;
}

[shader("raygeneration")]
void rayGen()
{
    uint2 index = DispatchRaysIndex().xy;
    int encodedSource = gLightSample[index];
    if (encodedSource == 0) return; // Padding never changes a light's per-photon power.
    uint packedSource = uint(abs(encodedSource));
    uint fold = packedSource & 1u;
    int source = encodedSource < 0 ? -int(packedSource >> 1u) : int(packedSource >> 1u);
    count(0);
    uint flatIndex = index.y * DispatchRaysDimensions().x + index.x;
    RayData path = {};
    path.sg = SampleGenerator(index, makeSeed(flatIndex + gRandomSeed) + gFrameCount);
    path.allPriorSpecular = 1u;
    path.fold = fold;
    // Storage partition only: consumes no RNG and changes no photon weight.
    path.auxiliaryShard = flatIndex & (kAuxPrivatePowerShards - 1u);
    float3 position, direction, power;
    if (source < 0)
    {
        uint lightID = uint(-source - 1);
        LightData light = gScene.getLight(lightID);
        uint quota = gAnalyticQuotas[lightID][fold];
        float2 u = sampleNext2D(path.sg);
        float pdf;
        if (light.openingAngle >= M_PI)
        {
            direction = sample_sphere(u);
            pdf = M_1_4PI;
        }
        else
        {
            float cosine = cos(light.openingAngle);
            direction = toWorld(normalize(light.dirW), sample_cone(u, cosine));
            pdf = 1.f / max(1e-20f, M_2PI * (1.f - cosine));
        }
        float cosTheta = clamp(dot(direction, light.dirW), -1.f, 1.f);
        float falloff = cosTheta < light.cosOpeningAngle ? 0.f : 1.f;
        if (light.penumbraAngle > 0.f)
            falloff *= smoothstep(0.f, light.penumbraAngle, light.openingAngle - acos(cosTheta));
        power = light.intensity * (falloff / (float(quota) * pdf));
        position = light.posW;
    }
    else
    {
        uint triangleID = uint(source - 1);
        EmissiveTriangle triangle = gScene.lightCollection.getTriangle(triangleID);
        float3 barycentrics = sample_triangle(sampleNext2D(path.sg));
        position = triangle.getPosition(barycentrics);
        float pdf;
        float3 local = sample_cosine_hemisphere_polar(sampleNext2D(path.sg), pdf);
        direction = toWorld(triangle.normal, local);
        float3 emission = gScene.materials.evalEmissive(triangle.materialID, triangle.getTexCoord(barycentrics));
        // Cosine sampling cancels the source cosine exactly, including the u=0
        // limit, so no division by a near-zero sampled PDF is necessary.
        power = emission * (gEmissiveScale * triangle.area * M_PI / float(gEmissiveQuotas[triangleID][fold]));
    }
    if (!all(isfinite(power)) || any(power < 0.f) || !all(isfinite(direction))) { count(6); return; }
    if (!any(power > 0.f)) { count(8); return; }
    path.power = power;
    RayDesc ray;
    ray.Origin = position + direction * 1e-5f;
    ray.Direction = direction;
    ray.TMin = 0.f;
    ray.TMax = 10000.f;
    [loop]
    for (uint bounce = 0; bounce < gMaxBounces && path.terminated == 0u; ++bounce)
    {
        path.bounce = bounce;
        // Scene BLAS flags identify opaque materials. NONE skips only their
        // redundant alpha-test any-hit calls; masked materials keep any-hit.
        uint rayFlags = gOpaqueFastPath ? RAY_FLAG_NONE : RAY_FLAG_FORCE_NON_OPAQUE;
        TraceRay(gScene.rtAccel, rayFlags, 0xff, 0, rayTypeCount, 0, ray, path);
        ray.Origin = path.origin;
        ray.Direction = path.direction;
    }
}
