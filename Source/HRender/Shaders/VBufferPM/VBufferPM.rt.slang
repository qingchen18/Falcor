// HRender desktop VBufferPM: specular transport followed by a rough terminal hit.
#include "Scene/SceneDefines.slangh"
import Scene.Raytracing;
import Scene.Material.MaterialFactory;
import Utils.Sampling.UniformSampleGenerator;
import Utils.Math.MathHelpers;
import HRender.Shaders.LegacySampling;
import HRender.Shaders.TransportSampling;
import Rendering.Materials.Fresnel;
import Rendering.Materials.TexLODHelpers;

#ifndef HRENDER_WEIGHTED_TRANSMISSION
#define HRENDER_WEIGHTED_TRANSMISSION 0
#endif
#ifndef HRENDER_MINIMAL_VBUFFER
#define HRENDER_MINIMAL_VBUFFER 0
#endif
#ifndef HRENDER_FRESNEL_REFLECTION
#define HRENDER_FRESNEL_REFLECTION 0
#endif
#ifndef HRENDER_WRITE_VBUFFER_HIT
#define HRENDER_WRITE_VBUFFER_HIT 0
#endif
#ifndef HRENDER_GENERAL_PBR
#define HRENDER_GENERAL_PBR 0
#endif
#if HRENDER_GENERAL_PBR
import Rendering.Materials.InteriorListHelpers;
#endif

cbuffer PerFrame
{
    uint gSamplingMode;
    uint gMaxPathLength;
    float gRoughnessCutoff;
    uint gHistoryValid;
    uint gAdaptiveSSPM;
    uint gUpdateReceiverAtlas;
    float2 gGamePixelScale;
    float3 gCutawayInterior;
    float  gPixelSpreadTan;
    float2 gCameraJitter;
    uint   gMotionJitterActive;
};
#if HRENDER_CAMERA_CUTAWAY
StructuredBuffer<uint> gCutawayEnclosures;

bool cutawayBackface(VertexData vertex,GeometryInstanceID instance)
{
    if(gCutawayEnclosures[instance.index]==0u) return false;
    float3 normal=vertex.faceNormalW;
    float inward=dot(normal,gCutawayInterior-vertex.posW);
    if(abs(inward)<1e-5f) return false;
    if(inward<0.f) normal=-normal;
    return dot(normal,-WorldRayDirection())<0.f;
}
#endif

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
#if HRENDER_FRESNEL_REFLECTION
RWTexture2D<float4> sspmReflPosW;
RWTexture2D<float4> sspmReflNormal;
RWTexture2D<uint2> sspmReflSurface;
RWTexture2D<float4> sspmReflThroughput;
#endif
RWStructuredBuffer<uint> gStatistics;

// Statistics layout matches VBufferPM::Statistics, reset on every execute.
void count(uint index)
{
    uint n = WaveActiveCountBits(true);
    if (WaveIsFirstLane()) InterlockedAdd(gStatistics[index], n);
}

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
#if HRENDER_GENERAL_PBR
    InteriorList interiorList;
    uint rejectedHits;
#endif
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

// Energy-conserving split-sum GGX directional-hemispherical reflectance for PBR indirect irradiance
float2 evalSplitSumEnvBrdf(float roughness, float NoV)
{
    const float4 c0 = float4(-1.0f, -0.0275f, -0.572f, 0.022f);
    const float4 c1 = float4(1.0f, 0.0425f, 1.04f, -0.04f);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28f * NoV)) * r.x + r.y;
    return clamp(float2(-1.04f, 1.04f) * a004 + r.zw, 0.0f, 1.0f);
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
    float3 receiverAlbedo = properties.diffuseReflectionAlbedo;
    float effRoughness = properties.roughness;
#if HRENDER_GENERAL_PBR
    // Ray-cone angular footprint + steep (>77 deg) grazing Toksvig normal-map anti-aliasing prevents 1px grazing glints without dulling close-ups
    float3 geoFaceN = sd.getOrientedFaceNormal();
    float absGeoNoV = abs(dot(geoFaceN, sd.V));
    float grazingFoot = (1.f - saturate(absGeoNoV * 4.5f)) * saturate(path.pathDistance * gPixelSpreadTan * 75.f);
    float normDev = saturate(1.f - dot(normal, geoFaceN));
    float toksvigRough = clamp(sqrt(normDev) * grazingFoot * 0.95f, 0.f, 0.24f);
    float coneRough = clamp(path.pathDistance * gPixelSpreadTan * 1.45f + 0.085f * grazingFoot, 0.f, 0.20f);
    effRoughness = saturate(sqrt(effRoughness * effRoughness + coneRough * coneRough + toksvigRough * toksvigRough));
    bool isFoliageCard = (sd.mtl.getAlphaMode() == AlphaMode::Mask) || any(properties.diffuseTransmissionAlbedo > 1e-3f);
    if (!isFoliageCard && grazingFoot > 1e-3f)
        normal = normalize(lerp(normal, geoFaceN, 0.30f * grazingFoot));
    if (!isFoliageCard && any(properties.specularReflectionAlbedo > 1e-5f))
    {
        float NoV = saturate(dot(normal, sd.V));
        float2 ab = evalSplitSumEnvBrdf(effRoughness, NoV);
        float f90 = saturate(50.0f * max(properties.specularReflectionAlbedo.r,
                             max(properties.specularReflectionAlbedo.g, properties.specularReflectionAlbedo.b)));
        float3 rSpec = saturate(properties.specularReflectionAlbedo * ab.x + f90 * ab.y);
        receiverAlbedo = properties.diffuseReflectionAlbedo * (1.0f - rSpec) + rSpec;
    }
#endif
#if HRENDER_FRESNEL_REFLECTION
    if ((path.transmissions & 0x80000000u) != 0u)
    {
        float3 geoN = sd.getOrientedFaceNormal();
        float4 projR = mul(gScene.camera.data.viewProjMatNoJitter, float4(vertex.posW, 1.f));
        float incR = abs(dot(geoN, normalize(gScene.camera.data.posW - vertex.posW)));
        float fpR = max(1e-6f, length(gGamePixelScale * projR.w) / max(incR, .1f));
        sspmReflPosW[pixel] = float4(vertex.posW, 1.f);
        sspmReflNormal[pixel] = float4(geoN, fpR);
        sspmReflSurface[pixel] = uint2(hit.instanceID.index, uint(sd.materialID));
        sspmReflThroughput[pixel] = float4(path.throughput * receiverAlbedo * (1.f / 3.14159265358979323846f), 1.f);
        return;
    }
#endif
#if !HRENDER_MINIMAL_VBUFFER || HRENDER_WRITE_VBUFFER_HIT
    gVBuffer[pixel] = HitInfo(hit).pack();
#if HRENDER_GENERAL_PBR
    if (path.pathLength > 1u)
        gViewWorld[pixel] = float4(-WorldRayDirection(), 1.f);
#else
    gViewWorld[pixel] = float4(-WorldRayDirection(), 1.f);
#endif
#endif
    gThp[pixel] = float4(path.throughput, 1.f);
    if (gAdaptiveSSPM == 0u && !HRENDER_WEIGHTED_TRANSMISSION) gEmissive[pixel] = float4(properties.emission, 1.f);
    gPosW[pixel] = float4(vertex.posW, 1.f);
#if HRENDER_GENERAL_PBR
    uint packedSpecF0 = uint(saturate(properties.specularReflectionAlbedo.x) * 255.0f + 0.5f)
                      | (uint(saturate(properties.specularReflectionAlbedo.y) * 255.0f + 0.5f) << 8u)
                      | (uint(saturate(properties.specularReflectionAlbedo.z) * 255.0f + 0.5f) << 16u)
                      | (uint(saturate(max(properties.diffuseTransmissionAlbedo.x, max(properties.diffuseTransmissionAlbedo.y, properties.diffuseTransmissionAlbedo.z))) * 255.0f + 0.5f) << 24u);
    gNormalWRoughnessMaterialID[pixel] = float4(properties.diffuseReflectionAlbedo, asfloat(packedSpecF0));
#elif !HRENDER_MINIMAL_VBUFFER
    gNormalWRoughnessMaterialID[pixel] = float4(ndir_to_oct_unorm(normal), properties.roughness, 0.f);
#endif
    gDiffuseRadianceHitDist[pixel] = float4(receiverAlbedo, viewZ);
#if !HRENDER_MINIMAL_VBUFFER || HRENDER_GENERAL_PBR
    SVGF_NormalW[pixel] = float4(normal, effRoughness);
#endif
#if !HRENDER_MINIMAL_VBUFFER
    SVGF_NormalFwidth[pixel] = {};
#endif
    gLinDepth[pixel] = viewZ;
#if (!HRENDER_MINIMAL_VBUFFER || HRENDER_WRITE_VBUFFER_HIT) && !HRENDER_GENERAL_PBR
    float2 motionOut = 0.f;
    if (gHistoryValid != 0u)
    {
        float3 previous = gScene.getPrevPosW(hit);
        float4 previousH = mul(gScene.camera.data.prevViewProjMatNoJitter, float4(previous, 1.f));
        float4 currentH = mul(gScene.camera.data.viewProjMatNoJitter, float4(vertex.posW, 1.f));
        if (all(isfinite(previousH)) && all(isfinite(currentH)) && previousH.w > 1e-6f && currentH.w > 1e-6f)
        {
            float2 pixelCenter = float2(pixel) + 0.5f;
            float2 motion = calcMotionVector(pixelCenter, previousH, DispatchRaysDimensions().xy)
                          - calcMotionVector(pixelCenter, currentH, DispatchRaysDimensions().xy);
            if (all(isfinite(motion))) motionOut = motion;
            else count(7);
        }
    }
    gMVec[pixel] = motionOut;
#endif
    gPathInfo[pixel] = float4(float(path.pathLength), path.pathDistance, float(path.transmissions & 0x3FFFFFFFu), float(sd.materialID));
    if (gAdaptiveSSPM != 0u || HRENDER_GAME_RECEIVERS)
    {
        float3 geometricNormal = sd.getOrientedFaceNormal();
        float footprint = 1.f;
        uint matFlags = uint(sd.materialID);
#if HRENDER_GAME_RECEIVERS
        float4 projected = mul(gScene.camera.data.viewProjMatNoJitter, float4(vertex.posW,1.f));
        float incidence = abs(dot(geometricNormal,normalize(gScene.camera.data.posW-vertex.posW)));
        footprint = max(1e-6f,length(gGamePixelScale*projected.w)/max(incidence,.1f));
#if HRENDER_GENERAL_PBR
        if (sd.mtl.getAlphaMode() == AlphaMode::Mask)
            matFlags |= 0x80000000u;
        if ((path.transmissions & 0x40000000u) != 0u)
            matFlags |= 0x40000000u;
#endif
#if HRENDER_MINIMAL_VBUFFER
        if (path.pathLength == 1u)
        {
            float z = projected.z / projected.w;
            if (isfinite(z))
            {
                gDiffuseDepth[pixel] = float4(vertex.posW, z);
                sspmReceiverNormalArea[pixel] = float4(geometricNormal, footprint);
                sspmReceiverSurface[pixel] = uint2(hit.instanceID.index, matFlags);
                count(6);
            }
            else count(7);
        }
#endif
#endif
        sspmTerminalNormal[pixel] = float4(geometricNormal, footprint);
        sspmTerminalSurface[pixel] = uint2(hit.instanceID.index, matFlags);
    }
    count(0);
}

[shader("miss")]
void primaryMiss(inout RayData path)
{
#if HRENDER_GENERAL_PBR && (USE_ENV_LIGHT || USE_ENV_BACKGROUND)
    float3 envRad = path.throughput * gScene.envMap.eval(WorldRayDirection());
    if (all(isfinite(envRad)))
        gEmissive[DispatchRaysIndex().xy] += float4(envRad, 0.f);
#endif
    path.terminated = 2; // Miss; success is 1, rejected BSDF is 3, nonfinite is 4.
    count(1);
}

[shader("anyhit")]
void primaryAnyHit(inout RayData path, BuiltInTriangleIntersectionAttributes attributes)
{
    let instance = getGeometryInstanceID();
    VertexData vertex = getVertexData(instance, PrimitiveIndex(), attributes);
    if (gScene.materials.alphaTest(vertex, gScene.getMaterialID(instance), 0.f)) {IgnoreHit();return;}
#if HRENDER_CAMERA_CUTAWAY
    // 剖视只影响相机可见性。光子射线仍保留完整墙体遮挡，透射表面背面也保留。
    if(cutawayBackface(vertex,instance))
    {
        ShadingData sd=gScene.materials.prepareShadingData(vertex,gScene.getMaterialID(instance),-WorldRayDirection());
        let material=gScene.materials.getMaterialInstance(sd,ExplicitLodTextureSampler(0.f));
        if(!material.getProperties(sd).isTransmissive) IgnoreHit();
    }
#endif
}

[shader("closesthit")]
void primaryClosestHit(inout RayData path, BuiltInTriangleIntersectionAttributes attributes)
{
    TriangleHit hit = currentTriangle(attributes);
    VertexData vertex = gScene.getVertexData(hit);
    uint materialID = gScene.getMaterialID(hit.instanceID);
    ShadingData sd = gScene.materials.prepareShadingData(vertex, materialID, -WorldRayDirection());
#if HRENDER_GENERAL_PBR
    if (!path.interiorList.isEmpty())
    {
        uint topMatID = path.interiorList.getTopMaterialID();
        let topMtl = gScene.materials.getMaterial(topMatID);
        let vp = topMtl.getHomogeneousVolumeProperties(gScene.materials, topMatID);
        path.throughput *= exp(-(vp.sigmaA + vp.sigmaS) * RayTCurrent());
    }
    uint nestedPriority = sd.mtl.getNestedPriority();
    if (!path.interiorList.isTrueIntersection(nestedPriority))
    {
        if (path.rejectedHits < 16u)
        {
            path.rejectedHits++;
            path.interiorList.handleIntersection(sd.materialID, nestedPriority, sd.frontFacing);
            path.origin = sd.computeRayOrigin(false);
        }
        else path.terminated = 3;
        return;
    }
    sd.IoR = computeOutsideIoR(path.interiorList, sd.materialID, sd.frontFacing);
#endif
    uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
    path.pathLength++;
    path.pathDistance += RayTCurrent();
#if HRENDER_GENERAL_PBR
    if ((path.transmissions & 0x80000000u) == 0u)
    {
        if (gHistoryValid != 0u)
        {
            float3 prevHitPos = gScene.getPrevPosW(hit);
            if (all(isfinite(prevHitPos)) && dot(prevHitPos - vertex.posW, prevHitPos - vertex.posW) > 1e-7f)
                path.transmissions |= 0x40000000u;
            if (path.pathLength == 1u)
            {
                uint2 px = DispatchRaysIndex().xy;
                float2 motionOut = 0.f;
                float4 previousH = mul(gScene.camera.data.prevViewProjMatNoJitter, float4(prevHitPos, 1.f));
                float4 currentH = mul(gScene.camera.data.viewProjMatNoJitter, float4(vertex.posW, 1.f));
                if (all(isfinite(previousH)) && all(isfinite(currentH)) && previousH.w > 1e-6f && currentH.w > 1e-6f)
                {
                    float2 pixelCenter = float2(px) + 0.5f;
                    float2 motion = calcMotionVector(pixelCenter, previousH, DispatchRaysDimensions().xy)
                                  - calcMotionVector(pixelCenter, currentH, DispatchRaysDimensions().xy);
                    if (all(isfinite(motion))) motionOut = motion;
                    else count(7);
                }
                gMVec[px] = motionOut;
            }
        }
        else if (path.pathLength == 1u)
        {
            gMVec[DispatchRaysIndex().xy] = 0.f;
        }
    }
    ExplicitGradientTextureSampler rayConeLod = ExplicitGradientTextureSampler(0.f, 0.f);
    if (gPixelSpreadTan > 0.f && gScene.materials.getMaterialHeader(materialID).getAlphaMode() != AlphaMode::Mask)
    {
        float3 triPos[3];
        float2 triUv[3];
        gScene.getVertexPositionsW(hit.instanceID, hit.primitiveIndex, triPos);
        gScene.getVertexTexCoords(hit.instanceID, hit.primitiveIndex, triUv);
        float2 ddx = 0.f, ddy = 0.f;
        computeAnisotropicEllipseAxes(vertex.posW, vertex.faceNormalW, WorldRayDirection(),
            max(1e-5f, path.pathDistance * gPixelSpreadTan), triPos, triUv, vertex.texC, ddx, ddy);
        if (all(isfinite(ddx)) && all(isfinite(ddy)))
        {
            ddx = clamp(ddx * 0.78f, -0.02f, 0.02f);
            ddy = clamp(ddy * 0.78f, -0.02f, 0.02f);
            rayConeLod = ExplicitGradientTextureSampler(ddx, ddy);
        }
    }
    let material = gScene.materials.getMaterialInstance(sd, rayConeLod, hints);
#else
    let material = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), hints);
#endif
    let properties = material.getProperties(sd);
    if (gAdaptiveSSPM != 0u || HRENDER_WEIGHTED_TRANSMISSION)
    {
        float3 emitted = path.throughput * properties.emission;
#if HRENDER_GENERAL_PBR
        // Prefilter unresolved sub-pixel 1000x bulb filament pinpoints seen through curved glass refraction or Fresnel reflection
        if (path.pathLength >= 2u || (path.transmissions & 0x80000000u) != 0u)
            emitted = min(emitted, float3(6.0f));
#endif
        if (all(isfinite(emitted)))
            gEmissive[DispatchRaysIndex().xy] += float4(emitted, 0.f);
        else count(7);
    }
    // A rough terminal surface is a receiver, even if its outgoing BSDF has no
    // valid sample. Do not scatter past it or consume uninitialized sample data.
    if (HRENDER_GENERAL_PBR ? isGeneralPbrReceiver(sd, properties) :
        (HRENDER_CONSISTENT_TRANSPORT ? isTransportReceiver(sd) :
        (gAdaptiveSSPM != 0u ? isDiffuseReceiver(properties) : properties.roughness > gRoughnessCutoff)))
    {
        writeTerminal(DispatchRaysIndex().xy, hit, vertex, sd, properties, path);
        path.terminated = 1;
        return;
    }
    BSDFSample sample = {};
    bool valid = false;
#if HRENDER_GENERAL_PBR && HRENDER_WEIGHTED_TRANSMISSION == 1
    float fRefl = 0.f;
    float3 rDir = 0.f;
    bool handled = sampleGeneralPbrCameraCaster(gScene.materials, sd, properties, hints, path.pathLength, sample, valid, fRefl, rDir);
#if HRENDER_FRESNEL_REFLECTION
    if (handled && (path.transmissions & 0x80000000u) == 0u && path.pathLength == 1u &&
        fRefl >= 0.004f && fRefl < 1.f - 1e-6f)
    {
        float3 rOrg = sd.computeRayOrigin(true);
        if (all(isfinite(rDir)) && all(isfinite(rOrg)))
        {
            uint2 px = DispatchRaysIndex().xy;
            sspmReflPosW[px] = float4(rOrg, -1.f);
            sspmReflNormal[px] = float4(rDir, 0.f);
            sspmReflThroughput[px] = float4(path.throughput * fRefl, 0.f);
        }
    }
#endif
    if (!handled) valid = sampleTransportMaterial(sd, material, path.sg, sample, true);
#else
#if HRENDER_FRESNEL_REFLECTION
    if ((path.transmissions & 0x80000000u) == 0u && path.pathLength == 1u &&
        properties.roughness <= 0.f && !sd.mtl.isThinSurface())
    {
        float fRefl = 0.f;
        float3 rDir = 0.f;
        if (sd.mtl.getMaterialType() == MaterialType::Standard)
        {
            let stdInst = setupLegacyStandardInstance(gScene.materials, sd, hints);
            if (stdInst.data.specularTransmission >= 1.f - 1e-6f)
            {
                float3 wi = stdInst.sf.toLocal(sd.V);
                float cosT;
                if (wi.z > 0.f) fRefl = evalFresnelDielectric(stdInst.data.eta, wi.z, cosT);
                rDir = stdInst.sf.fromLocal(float3(-wi.x, -wi.y, wi.z));
            }
        }
        else if (sd.mtl.getMaterialType() == MaterialType::PBRTDielectric)
        {
            float eta = transportEta(sd);
            float cosI = abs(dot(sd.V, properties.guideNormal));
            float cosT;
            if (cosI > 0.f) fRefl = evalFresnelDielectric(eta, cosI, cosT);
            rDir = reflect(-sd.V, properties.guideNormal);
        }
        if (fRefl >= 0.004f && fRefl < 1.f)
        {
            float3 rOrg = sd.computeRayOrigin(true);
            if (all(isfinite(rDir)) && all(isfinite(rOrg)))
            {
                uint2 px = DispatchRaysIndex().xy;
                sspmReflPosW[px] = float4(rOrg, -1.f);
                sspmReflNormal[px] = float4(rDir, 0.f);
                sspmReflThroughput[px] = float4(path.throughput * fRefl, 0.f);
            }
        }
    }
#endif
#if HRENDER_CONSISTENT_TRANSPORT
    bool handled = false;
    if (HRENDER_WEIGHTED_TRANSMISSION == 1)
        handled = sampleWeightedTransmission(gScene.materials, sd, properties, hints, sample, valid);
    if (!handled) valid = sampleTransportMaterial(sd, material, path.sg, sample, true);
#elif HRENDER_WEIGHTED_TRANSMISSION
    // Restricted real-time approximation: integrate the first-order transmitted
    // path and retain TIR. Non-TIR camera reflection is deliberately omitted.
    bool idealTransmission = false;
    if (properties.roughness == 0.f && sd.mtl.getMaterialType() == MaterialType::Standard && !sd.mtl.isThinSurface())
    {
        let instance = setupLegacyStandardInstance(gScene.materials, sd, hints);
        if (instance.data.specularTransmission >= 1.f - 1e-6f)
        {
            idealTransmission = true;
            float3 wi = instance.sf.toLocal(sd.V);
            float cosT;
            float eta = instance.data.eta;
            float F = evalFresnelDielectric(eta, wi.z, cosT);
            bool reflection = F >= 1.f;
            float3 wo = reflection ? float3(-wi.x, -wi.y, wi.z) : float3(-eta * wi.x, -eta * wi.y, -cosT);
            sample.wo = instance.sf.fromLocal(wo);
            // Policy 2 retains the thesis delta-transmission weight (no Fresnel
            // probability factor or radiance eta^2). It is a biased compatibility
            // policy, kept separate from policy 1's physical first-order weight.
            float transmissionWeight = HRENDER_WEIGHTED_TRANSMISSION == 2 ? 1.f : (1.f - F) * eta * eta;
            sample.weight = reflection ? float3(1.f) : sqrt(instance.data.transmission) * transmissionWeight;
            sample.pdf = 1.f; // Deterministic material policy, not the original BSDF PDF.
            sample.lobeType = reflection ? (uint)LobeType::DeltaReflection : (uint)LobeType::DeltaTransmission;
            valid = wi.z > 0.f && all(isfinite(sample.wo)) && all(isfinite(sample.weight));
        }
    }
    if (!idealTransmission)
    {
        if (HRENDER_WEIGHTED_TRANSMISSION == 2)
            valid = sampleHRenderMaterial(gScene.materials, sd, material, path.sg, sample, gSamplingMode, hints);
        else valid = material.sample(sd, path.sg, sample, true);
        // PBRT dielectric samples importance throughput; camera transport is radiance.
        if (HRENDER_WEIGHTED_TRANSMISSION == 1 && valid && sd.mtl.getMaterialType() == MaterialType::PBRTDielectric && sample.isLobe(LobeType::Transmission))
        {
            float ior = float(sd.mtl.getIoR());
            float eta = sd.frontFacing ? sd.IoR / ior : ior / sd.IoR;
            sample.weight *= eta * eta;
        }
    }
#else
    valid = sampleHRenderMaterial(gScene.materials, sd, material, path.sg, sample, gSamplingMode, hints);
#endif
#endif
    if (!valid)
    {
        path.terminated = 3;
        count(4);
        return;
    }
    if (!all(isfinite(sample.wo)) || !all(isfinite(sample.weight)) || !isfinite(sample.pdf))
    {
        path.terminated = 4;
        count(7);
        return;
    }
    path.throughput *= sample.weight;
    if (!all(isfinite(path.throughput))) { path.terminated = 4; count(7); return; }
    if (sample.isLobe(LobeType::Transmission))
    {
        count(2);
        path.transmissions++;
#if HRENDER_GENERAL_PBR
        if (!sd.mtl.isThinSurface())
            path.interiorList.handleIntersection(sd.materialID, sd.mtl.getNestedPriority(), sd.frontFacing);
#endif
    }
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
    if (HRENDER_GENERAL_PBR ? !isGeneralPbrReceiver(sd, properties) :
        (HRENDER_CONSISTENT_TRANSPORT ? !isTransportReceiver(sd) :
        (gAdaptiveSSPM != 0u ? !isDiffuseReceiver(properties) : properties.roughness <= gRoughnessCutoff))) IgnoreHit();
#if HRENDER_CAMERA_CUTAWAY
    if(cutawayBackface(vertex,instance) && !properties.isTransmissive) IgnoreHit();
#endif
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
#if HRENDER_GAME_RECEIVERS
        uint2 pixel = DispatchRaysIndex().xy;
        float3 oriented = dot(-WorldRayDirection(), vertex.faceNormalW) >= 0.f ? vertex.faceNormalW : -vertex.faceNormalW;
        float footprint = max(1e-6f,length(gGamePixelScale*projected.w)/max(abs(dot(oriented,-WorldRayDirection())),.1f));
        uint dMatId = gScene.getMaterialID(getGeometryInstanceID());
        uint dMatFlags = dMatId;
#if HRENDER_GENERAL_PBR
        if (gScene.materials.getMaterialHeader(dMatId).getAlphaMode() == AlphaMode::Mask)
            dMatFlags |= 0x80000000u;
#endif
        sspmReceiverNormalArea[pixel] = float4(oriented, footprint); // Pixel diagonal, not area; no corner rays.
        sspmReceiverSurface[pixel] = uint2(getGeometryInstanceID().index, dMatFlags);
#endif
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
        const uint kCornerRayFlags = HRENDER_CAMERA_CUTAWAY ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE;
        TraceRay(gScene.rtAccel, kCornerRayFlags, 0xff, 1, getRayTypeCount(), 1, ray, corner);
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
    bool jitteredStart = HRENDER_GENERAL_PBR && any(gCameraJitter != 0.f);
    RayDesc ray = jitteredStart
        ? receiverRay(float2(pixel) + 0.5f + gCameraJitter, dimensions)
        : cameraRay.toRayDesc();
    path.origin = ray.Origin;
    path.direction = ray.Direction;
    const uint kPrimaryRayFlags = HRENDER_CAMERA_CUTAWAY ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE;
    for (uint bounce = 0; bounce < gMaxPathLength; ++bounce)
    {
        TraceRay(gScene.rtAccel, kPrimaryRayFlags, 0xff, 0, getRayTypeCount(), 0, ray, path);
        if (path.terminated != 0u) break;
        ray.Origin = path.origin;
        ray.Direction = path.direction;
        ray.TMin = 0.f;
    }
    if (path.terminated == 0u) count(5);
#if HRENDER_WEIGHTED_TRANSMISSION
    if (gPosW[pixel].w == 0.f)
        gPathInfo[pixel] = float4(float(path.pathLength), path.pathDistance, float(path.transmissions & 0x3FFFFFFFu),
                                -float(path.terminated == 0u ? 5u : path.terminated));
#endif
    if (gAdaptiveSSPM == 0u || gUpdateReceiverAtlas != 0u)
    {
#if HRENDER_MINIMAL_VBUFFER
        if (path.terminated != 2u && !(path.terminated == 1u && path.pathLength == 1u))
#endif
        {
            DepthData depth = {};
            TraceRay(gScene.rtAccel, RAY_FLAG_FORCE_NON_OPAQUE, 0xff, 1, getRayTypeCount(), 1, ray, depth);
            if (gAdaptiveSSPM != 0u) writeReceiverAtlas(pixel, dimensions, depth);
        }
    }
#if HRENDER_FRESNEL_REFLECTION
    float4 pendingRefl = sspmReflPosW[pixel];
    if (pendingRefl.w < -0.5f)
    {
        sspmReflPosW[pixel] = float4(0.f);
        RayData reflPath = {};
        reflPath.throughput = sspmReflThroughput[pixel].rgb;
        reflPath.transmissions = 0x80000000u;
        reflPath.sg = path.sg;
        RayDesc rRay;
        rRay.Origin = pendingRefl.xyz;
        rRay.Direction = sspmReflNormal[pixel].xyz;
        rRay.TMin = 0.f;
        rRay.TMax = cameraRay.tMax;
        reflPath.origin = rRay.Origin;
        reflPath.direction = rRay.Direction;
        for (uint rb = 0u; rb < (HRENDER_GENERAL_PBR ? 20u : 3u); ++rb)
        {
            TraceRay(gScene.rtAccel, kPrimaryRayFlags, 0xff, 0, getRayTypeCount(), 0, rRay, reflPath);
            if (reflPath.terminated != 0u) break;
            rRay.Origin = reflPath.origin;
            rRay.Direction = reflPath.direction;
            rRay.TMin = 0.f;
        }
    }
#endif
}
