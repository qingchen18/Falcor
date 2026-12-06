// Pure Screen-Space Game GI:
// 1. csResetPerFrame       : Clears Disocclusion Micro-Hash, Visible Bounds, and Active Caster Mask
// 2. csTraceCamera         : Inline RayQuery camera + nested-dielectric/mirror specular prefix + Fresnel reflection
// 3. csRegisterDisoccluded : View-driven registration of disoccluded terminal pixels into the 262K-slot Micro-Hash
// 4. csDirectLightingGTAO  : Decoupled bounce==0 RIS Direct Lighting + MIS BSDF Specular + Screen-Space GTAO

#ifndef GAME_GI_NEED_SCENE
#define GAME_GI_NEED_SCENE 1
#endif

#define INTERIOR_LIST_SLOT_COUNT 4
#if GAME_GI_NEED_SCENE
#include "Scene/SceneDefines.slangh"
#endif
#include "Utils/Math/MathConstants.slangh"

#if GAME_GI_NEED_SCENE
import Scene.RaytracingInline;
import Scene.HitInfo;
import Scene.Material.ShadingUtils;
import Rendering.Materials.IMaterialInstance;
import Rendering.Materials.Fresnel;
import Rendering.Materials.IsotropicGGX;
import Rendering.Materials.InteriorListHelpers;
import Rendering.Lights.EnvMapSampler;
import Rendering.Lights.EmissiveLightSamplerInterface;
import Rendering.Lights.EmissivePowerSampler;
import Rendering.Lights.LightHelpers;
import Utils.Geometry.GeometryHelpers;
import Utils.Math.MathHelpers;
import Utils.Color.ColorHelpers;
import Utils.Sampling.TinyUniformSampleGenerator;
#endif

#include "GameGICommon.slangh"

#ifndef USE_ENV_LIGHT
#define USE_ENV_LIGHT 0
#endif
#ifndef USE_EMISSIVE_LIGHTS
#define USE_EMISSIVE_LIGHTS 0
#endif
#ifndef USE_ANALYTIC_LIGHTS
#define USE_ANALYTIC_LIGHTS 0
#endif

cbuffer PerFrameCB
{
    GameGIFrameCB gFrame;
#if GAME_GI_NEED_SCENE && USE_ENV_LIGHT
    EnvMapSampler gEnvMapSampler;
#endif
#if GAME_GI_NEED_SCENE && USE_EMISSIVE_LIGHTS
    EmissivePowerSampler gEmissiveSampler;
#endif
};

// Pyramid L0..L7 metadata
RWStructuredBuffer<uint2> gPyrMeta;
RWStructuredBuffer<float> gPyrArea;

// Visible bounds & global control
RWStructuredBuffer<uint> gVisibleBounds;
RWStructuredBuffer<uint> gActiveCasterMask; // 128 uints = 4096 instance bits

// Disocclusion Micro-Hash (262,144 slots)
RWStructuredBuffer<uint2> gDisoccKeys;
RWByteAddressBuffer       gDisoccFlux; // 12 bytes/slot (RGB float)

// Terminal G-Buffer outputs
#if GAME_GI_NEED_SCENE
RWTexture2D<PackedHitInfo> gTermHit;
RWTexture2D<PackedHitInfo> gReflHit;
#endif
RWTexture2D<float4>        gTermPosW;         // .xyz = posW, .w = pathLength (0 = miss, 1 = primary, >=2 = specular chain)
RWTexture2D<float4>        gTermViewDir;      // .xyz = incident V toward previous vertex, .w = linearViewZ
RWTexture2D<float4>        gTermNormRough;    // .xyz = shading guideNormal, .w = roughness
RWTexture2D<float4>        gTermGeoNormArea;  // .xyz = oriented faceNormal, .w = world footprint width
RWTexture2D<float4>        gTermDiffAlbedo;   // .rgb = diffuseReflectionAlbedo + diffuseTransmissionAlbedo
RWTexture2D<float4>        gTermSpecAlbedo;   // .rgb = specularReflectance (F0), .a = metallic/specWeight
RWTexture2D<float4>        gTermThp;          // .rgb = camera path throughput (including wine Beer-Lambert)
RWTexture2D<float4>        gTermEmissive;     // .rgb = accumulated self-emission + sky background
RWTexture2D<float2>        gMVec;             // screen UV motion vector

// First-interface Fresnel reflection branch
RWTexture2D<float4>        gReflPosW;         // .xyz = posW, .w = valid (1.0 or 0.0)
RWTexture2D<float4>        gReflViewDir;      // .xyz = V, .w = footprint width
RWTexture2D<float4>        gReflGeoNorm;      // .xyz = faceNormal, .w = roughness
RWTexture2D<float4>        gReflThp;          // .rgb = reflection throughput (F * cameraThp)
RWTexture2D<float4>        gReflAlbedo;       // .rgb = reflected receiver diffuse albedo

// Direct Lighting + GTAO outputs
RWTexture2D<float4>        gDirectOut;        // .rgb = terminal direct radiance (pre-thp), .a = GTAO
RWTexture2D<float4>        gReflDirectOut;    // .rgb = reflection branch direct radiance (pre-reflThp)

// Analytic non-directional light indices for RIS
StructuredBuffer<uint>     gLocalAnalyticIds;
StructuredBuffer<uint>     gDirAnalyticIds;
cbuffer DirectCountsCB
{
    uint gLocalAnalyticCount;
    uint gDirAnalyticCount;
    uint gCurrentPyrLevel;
    uint gPadDirect;
};

// ============================================================================
// 1. Per-Frame Fast Reset (Disocclusion Micro-Hash + Bounds + Caster Mask)
// ============================================================================
[numthreads(256, 1, 1)]
void csResetPerFrame(uint3 dtid : SV_DispatchThreadID)
{
    uint idx = dtid.x;
    if (idx < kDisoccSlots)
    {
        gDisoccKeys[idx] = uint2(0u, 0u);
        gDisoccFlux.Store3(idx * 12u, uint3(0u, 0u, 0u));
    }
    if (idx < 128u)
    {
        gActiveCasterMask[idx] = 0u;
    }
    if (idx == 0u)
    {
        uint posInf = giOrderedFloat(1e30f);
        uint negInf = giOrderedFloat(-1e30f);
        gVisibleBounds[0] = posInf;
        gVisibleBounds[1] = negInf;
        gVisibleBounds[2] = posInf;
        gVisibleBounds[3] = negInf;
        gVisibleBounds[4] = posInf;
        gVisibleBounds[5] = negInf;
        [unroll] for (uint b = 6u; b < 16u; ++b) gVisibleBounds[b] = 0u;
        gVisibleBounds[16] = posInf;
        gVisibleBounds[17] = negInf;
        gVisibleBounds[18] = posInf;
        gVisibleBounds[19] = negInf;
        gVisibleBounds[20] = posInf;
        gVisibleBounds[21] = negInf;
        gVisibleBounds[22] = 0u;
        gVisibleBounds[23] = 0u;
    }
}

#if GAME_GI_NEED_SCENE
float3 evalVolumeTransmittance(uint topMaterialID, float hitT)
{
    if (topMaterialID == InteriorList::kNoMaterial || hitT <= 0.f) return float3(1.f);
    if (gScene.materials.isBasicMaterial(topMaterialID))
    {
        BasicMaterialData md = gScene.materials.getBasicMaterialData(topMaterialID);
        float3 sigmaT = max(float3(0.f), float3(md.volumeAbsorption) + float3(md.volumeScattering));
        if (any(sigmaT > 0.f)) return exp(-sigmaT * hitT);
    }
    return float3(1.f);
}

bool isSmoothSpecularCaster(const ShadingData sd, const BSDFProperties props)
{
    if (props.roughness >= 0.06f) return false;
    if (props.isTransmissive) return true;
    return all(props.diffuseReflectionAlbedo <= 1e-4f) && any(props.specularReflectionAlbedo > 1e-3f);
}

void computeLeafFootprintAndKey(uint2 px, float3 posW, float3 geoNorm, out uint2 key, out float area, out float fpWidth)
{
    key = uint2(0u, 0u);
    area = 0.f;
    float3 rel = posW - gFrame.cameraPos;
    float dist = length(rel);
    float3 ray = giCameraRay(gFrame, float2(px) + 0.5f);
    float3 dx = gFrame.cameraU * gFrame.invScreenDim.x;
    float3 dy = gFrame.cameraV * gFrame.invScreenDim.y;
    float denom = dot(ray, geoNorm);
    float horizon = abs(dot(dx, geoNorm)) + abs(dot(dy, geoNorm)) + 1e-6f;
    float h = dot(rel, geoNorm);
    float quadArea = 0.f;
    if (abs(denom) > 1.25f * horizon)
    {
        float3 corners[4];
        [unroll] for (uint i = 0u; i < 4u; ++i)
        {
            float3 cRay = ray + ((i & 1u) ? dx : -dx) + ((i & 2u) ? dy : -dy);
            corners[i] = h * (cRay / dot(cRay, geoNorm) - ray / denom);
        }
        quadArea = 0.5f * length(cross(corners[3] - corners[0], corners[2] - corners[1]));
    }
    else
    {
        float rayLen = max(length(ray), 1e-6f);
        float cosLimb = max(abs(denom) / rayLen, 0.045f);
        quadArea = (4.f * length(cross(dx, dy)) / (rayLen * rayLen)) * (dist * dist) / cosLimb;
    }
    fpWidth = max(1e-5f, sqrt(max(quadArea, 1e-12f)));
    if (quadArea > 1e-16f && isfinite(quadArea))
    {
        key = giPackSurfaceKey(geoNorm, rel);
        area = quadArea;
    }
}

// ============================================================================
// 2. Inline Camera + Nested Dielectric / Mirror Specular Chain + Pinhole Leaf
// ============================================================================
[numthreads(8, 8, 1)]
void csTraceCamera(uint3 dtid : SV_DispatchThreadID)
{
    uint2 px = dtid.xy;
    if (any(px >= gFrame.screenDim)) return;

    uint leafIdx = px.y * gFrame.screenDim.x + px.x;
    uint2 outPyrKey = uint2(0u, 0u);
    float outPyrArea = 0.f;

    TinyUniformSampleGenerator sg = TinyUniformSampleGenerator(px, gFrame.frameIndex * 7919u + gFrame.randomSeed);
    Ray camRay = gScene.camera.computeRayPinhole(px, gFrame.screenDim, false);

    Ray ray = camRay;
    float3 thp = float3(1.f);
    float3 emissiveSum = float3(0.f);
    InteriorList interiorList = {};
    uint specBounces = 0u;
    bool hitTerminal = false;
    float2 primaryMVec = float2(0.f);
    bool hasPrimaryMVec = false;

    bool pendingRefl = false;
    float3 reflOrigin = 0.f;
    float3 reflDir = 0.f;
    float3 reflThroughput = 0.f;

    [loop] for (uint step = 0u; step < 8u; ++step)
    {
        float hitT = 0.f;
        HitInfo hit = traceSceneRay<1>(ray, hitT, RAY_FLAG_NONE, 0xffu, false);
        if (!hit.isValid())
        {
#if USE_ENV_LIGHT
            emissiveSum += thp * gScene.envMap.eval(ray.dir);
#endif
            break;
        }

        thp *= evalVolumeTransmittance(interiorList.getTopMaterialID(), hitT);
        if (all(thp <= 1e-5f) || !all(isfinite(thp))) break;

        if (hit.getType() != HitType::Triangle) break;
        TriangleHit triHit = hit.getTriangleHit();
        VertexData v = gScene.getVertexData(triHit);
        uint materialID = gScene.getMaterialID(triHit.instanceID);

        if (step == 0u)
        {
            float3 prevPosW = gScene.getPrevPosW(triHit);
            float4 prevH = mul(gFrame.prevViewProj, float4(prevPosW, 1.f));
            float4 currH = mul(gFrame.viewProj, float4(v.posW, 1.f));
            if (prevH.w > 1e-5f && currH.w > 1e-5f)
            {
                float2 currUv = currH.xy / currH.w * float2(0.5f, -0.5f) + 0.5f;
                float2 prevUv = prevH.xy / prevH.w * float2(0.5f, -0.5f) + 0.5f;
                primaryMVec = prevUv - currUv;
                hasPrimaryMVec = all(isfinite(primaryMVec));
            }
        }

        ShadingData sd = gScene.materials.prepareShadingData(v, materialID, -ray.dir);
        uint nestedPriority = sd.mtl.getNestedPriority();
        if (!interiorList.isTrueIntersection(nestedPriority))
        {
            interiorList.handleIntersection(materialID, nestedPriority, sd.frontFacing);
            ray = Ray(sd.computeRayOrigin(false), ray.dir, 0.f, 1e6f);
            continue;
        }

        sd.IoR = computeOutsideIoR(interiorList, materialID, sd.frontFacing);
        let lod = ExplicitLodTextureSampler(0.f);
        uint hints = (uint)MaterialInstanceHints::AdjustShadingNormal;
        let mi = gScene.materials.getMaterialInstance(sd, lod, hints);
        let props = mi.getProperties(sd);

        emissiveSum += thp * props.emission;

        if (!isSmoothSpecularCaster(sd, props) || specBounces >= 6u)
        {
            float3 geoN = sd.getOrientedFaceNormal();
            float viewZ = -mul(gFrame.viewMat, float4(v.posW, 1.f)).z;
            uint2 leafKey; float leafArea; float fpW;
            computeLeafFootprintAndKey(px, v.posW, geoN, leafKey, leafArea, fpW);

            if (specBounces == 0u)
            {
                outPyrKey  = leafKey;
                outPyrArea = leafArea;
            }
            else
            {
                float4 proj = mul(gFrame.viewProj, float4(v.posW, 1.f));
                float cosInc = max(0.12f, abs(dot(geoN, -ray.dir)));
                fpW = max(1e-5f, max(abs(proj.w), length(v.posW - gFrame.cameraPos)) * gFrame.pixelWorldScale / cosInc);
            }

            float2 mvec = primaryMVec;
            if (specBounces == 0u || (!hasPrimaryMVec))
            {
                float3 prevT = gScene.getPrevPosW(triHit);
                float4 prevTH = mul(gFrame.prevViewProj, float4(prevT, 1.f));
                float4 currTH = mul(gFrame.viewProj, float4(v.posW, 1.f));
                if (prevTH.w > 1e-5f && currTH.w > 1e-5f && specBounces == 0u)
                {
                    float2 cUv = (float2(px) + 0.5f) * gFrame.invScreenDim;
                    float2 pUv = prevTH.xy / prevTH.w * float2(0.5f, -0.5f) + 0.5f;
                    mvec = pUv - cUv;
                }
            }

            gTermHit[px] = hit.pack();
            gTermPosW[px] = float4(v.posW, float(specBounces + 1u));
            gTermViewDir[px] = float4(-ray.dir, viewZ);
            gTermNormRough[px] = float4(normalize(props.guideNormal), props.roughness);
            gTermGeoNormArea[px] = float4(geoN, fpW);
            gTermDiffAlbedo[px] = float4(props.diffuseReflectionAlbedo + props.diffuseTransmissionAlbedo, 1.f);
            gTermSpecAlbedo[px] = float4(props.specularReflectance, luminance(props.specularReflectionAlbedo));
            gTermThp[px] = float4(thp, 1.f);
            gMVec[px] = all(isfinite(mvec)) ? mvec : float2(0.f);
            hitTerminal = true;

            // Wave-reduced Visible Bounds update (sampled 1 per 4x4 block to minimize atomic traffic!)
            if (((px.x | px.y) & 3u) == 0u && all(isfinite(v.posW)))
            {
                InterlockedMin(gVisibleBounds[0], giOrderedFloat(v.posW.x));
                InterlockedMax(gVisibleBounds[1], giOrderedFloat(v.posW.x));
                InterlockedMin(gVisibleBounds[2], giOrderedFloat(v.posW.y));
                InterlockedMax(gVisibleBounds[3], giOrderedFloat(v.posW.y));
                InterlockedMin(gVisibleBounds[4], giOrderedFloat(v.posW.z));
                InterlockedMax(gVisibleBounds[5], giOrderedFloat(v.posW.z));
            }
            break;
        }

        // Mark visible specular caster instance & 3D bounding box so Photon Guiding targets wine glasses / lenses / mirrors!
        uint instBit = triHit.instanceID.index & 4095u;
        InterlockedOr(gActiveCasterMask[instBit >> 5u], 1u << (instBit & 31u));
        if (specBounces == 0u && (((px.x | px.y) & 3u) == 0u) && all(isfinite(v.posW)))
        {
            InterlockedMin(gVisibleBounds[16], giOrderedFloat(v.posW.x));
            InterlockedMax(gVisibleBounds[17], giOrderedFloat(v.posW.x));
            InterlockedMin(gVisibleBounds[18], giOrderedFloat(v.posW.y));
            InterlockedMax(gVisibleBounds[19], giOrderedFloat(v.posW.y));
            InterlockedMin(gVisibleBounds[20], giOrderedFloat(v.posW.z));
            InterlockedMax(gVisibleBounds[21], giOrderedFloat(v.posW.z));
        }

        // Smooth dielectric deterministic split on first interface (refraction main + Fresnel reflection branch)
        float3 nextDir = 0.f;
        bool isTrans = false;
        if (props.isTransmissive && !sd.mtl.isThinSurface())
        {
            float iorIn = float(sd.mtl.getIoR());
            float eta = sd.frontFacing ? (sd.IoR / max(iorIn, 1e-4f)) : (iorIn / max(sd.IoR, 1e-4f));
            float3 n = normalize(props.guideNormal);
            if (dot(sd.V, n) < 0.f) n = -n;
            float cosI = saturate(dot(sd.V, n));
            float cosT = 0.f;
            float F = evalFresnelDielectric(1.f / max(eta, 1e-4f), cosI, cosT);
            // Note: Falcor's evalFresnelDielectric(eta_i_over_t_or_rel) — let's check exact Snells law directly to be 100% immune to convention!
            float sin2T = eta * eta * max(0.f, 1.f - cosI * cosI);
            if (sin2T >= 1.f)
            {
                F = 1.f;
                cosT = 0.f;
            }
            else
            {
                cosT = sqrt(max(0.f, 1.f - sin2T));
                float rParl = (cosI - eta * cosT) / max(cosI + eta * cosT, 1e-6f);
                float rPerp = (eta * cosI - cosT) / max(eta * cosI + cosT, 1e-6f);
                F = 0.5f * (rParl * rParl + rPerp * rPerp);
            }

            if (specBounces == 0u && F >= 0.005f && F < 0.999f)
            {
                pendingRefl = true;
                reflOrigin = sd.computeRayOrigin(true);
                reflDir = reflect(-sd.V, n);
                reflThroughput = thp * F;
            }

            if (F >= 0.9999f)
            {
                nextDir = reflect(-sd.V, n);
                isTrans = false;
            }
            else
            {
                nextDir = normalize(eta * (-sd.V) + (eta * cosI - cosT) * n);
                isTrans = true;
                float3 transTint = float3(1.f);
                if (gScene.materials.isBasicMaterial(materialID))
                {
                    BasicMaterialData md = gScene.materials.getBasicMaterialData(materialID);
                    transTint = sqrt(max(float3(0.f), float3(md.transmission)));
                }
                // Camera traces radiance -> no 1/eta^2 scaling needed on solid dielectric radiance! (Wait: check legacy TransportSampling: Standard radiance is (1-F)*eta^2? Wait: along a closed glass object air->glass->air, eta12^2 * eta21^2 = 1, while underwater camera in air->water has L_air = (n_air/n_water)^2 * (1-F) * L_water! Let's include eta*eta so single-interface Waterbox matches PathTracer 100%!)
                thp *= transTint * (1.f - F) * (eta * eta);
                interiorList.handleIntersection(materialID, nestedPriority, sd.frontFacing);
            }
        }
        else
        {
            BSDFSample bs = {};
            if (!mi.sample(sd, sg, bs, true) || (!bs.isLobe(LobeType::Delta) && bs.pdf <= 0.f) || all(bs.weight <= 0.f)) break;
            nextDir = bs.wo;
            isTrans = bs.isLobe(LobeType::Transmission);
            thp *= bs.weight;
            if (isTrans && !sd.mtl.isThinSurface())
                interiorList.handleIntersection(materialID, nestedPriority, sd.frontFacing);
        }

        if (!all(isfinite(nextDir)) || !all(isfinite(thp))) break;
        ray = Ray(sd.computeRayOrigin(!isTrans), nextDir, 0.f, 1e6f);
        ++specBounces;
    }

    if (!hitTerminal)
    {
        gTermPosW[px] = float4(0.f);
        gMVec[px]     = float2(0.f);
    }

    // If primary hit was specular/transmissive (specBounces > 0), trace lightweight straight pinhole receiver query
    // so Primary Screen Pyramid L0 remains continuous behind windows & water!
    if (specBounces > 0u)
    {
        Ray pinRay = camRay;
        [loop] for (uint pStep = 0u; pStep < 4u; ++pStep)
        {
            float pT = 0.f;
            HitInfo pHit = traceSceneRay<1>(pinRay, pT, RAY_FLAG_NONE, 0xffu, false);
            if (!pHit.isValid() || pHit.getType() != HitType::Triangle) break;
            TriangleHit pTri = pHit.getTriangleHit();
            uint pMat = gScene.getMaterialID(pTri.instanceID);
            bool pSmoothTrans = false;
            bool pSmoothMirror = false;
            if (gScene.materials.isBasicMaterial(pMat))
            {
                BasicMaterialData pmd = gScene.materials.getBasicMaterialData(pMat);
                float rgh = float(pmd.specular.g);
                pSmoothTrans  = (rgh < 0.08f) && (float(pmd.specularTransmission) > 0.5f);
                pSmoothMirror = (rgh < 0.08f) && (float(pmd.specular.b) > 0.9f) && !pSmoothTrans;
            }
            if (pSmoothMirror) break;
            VertexData pv = gScene.getVertexData(pTri);
            float3 pGeoN = dot(pv.faceNormalW, -pinRay.dir) >= 0.f ? pv.faceNormalW : -pv.faceNormalW;
            if (!pSmoothTrans)
            {
                float lFp;
                computeLeafFootprintAndKey(px, pv.posW, pGeoN, outPyrKey, outPyrArea, lFp);
                break;
            }
            pinRay = Ray(computeRayOrigin(pv.posW, -pGeoN), pinRay.dir, 0.f, 1e6f);
        }
    }

    gPyrMeta[leafIdx] = outPyrKey;
    gPyrArea[leafIdx] = outPyrArea;

    // Trace secondary first-interface Fresnel reflection branch if active
    bool wroteRefl = false;
    if (pendingRefl && any(reflThroughput > 1e-3f))
    {
        Ray rRay = Ray(reflOrigin, reflDir, 0.f, 1e6f);
        float3 rThp = reflThroughput;
        [loop] for (uint rStep = 0u; rStep < 2u; ++rStep)
        {
            float rT = 0.f;
            HitInfo rHit = traceSceneRay<1>(rRay, rT, RAY_FLAG_NONE, 0xffu, false);
            if (!rHit.isValid())
            {
#if USE_ENV_LIGHT
                emissiveSum += rThp * gScene.envMap.eval(rRay.dir);
#endif
                break;
            }
            if (rHit.getType() != HitType::Triangle) break;
            TriangleHit rTri = rHit.getTriangleHit();
            VertexData rv = gScene.getVertexData(rTri);
            uint rMat = gScene.getMaterialID(rTri.instanceID);
            ShadingData rsd = gScene.materials.prepareShadingData(rv, rMat, -rRay.dir);
            let rmi = gScene.materials.getMaterialInstance(rsd, ExplicitLodTextureSampler(0.f), (uint)MaterialInstanceHints::AdjustShadingNormal);
            let rProps = rmi.getProperties(rsd);
            emissiveSum += rThp * rProps.emission;

            if (!isSmoothSpecularCaster(rsd, rProps))
            {
                float3 rGeoN = rsd.getOrientedFaceNormal();
                float rDist = length(rv.posW - gFrame.cameraPos);
                float rFp = max(1e-4f, rDist * gFrame.pixelWorldScale / max(0.15f, abs(dot(rGeoN, -rRay.dir))));
                gReflHit[px] = rHit.pack();
                gReflPosW[px] = float4(rv.posW, 1.f);
                gReflViewDir[px] = float4(-rRay.dir, rFp);
                gReflGeoNorm[px] = float4(rGeoN, rProps.roughness);
                gReflThp[px] = float4(rThp, 1.f);
                gReflAlbedo[px] = float4(rProps.diffuseReflectionAlbedo + rProps.diffuseTransmissionAlbedo, 1.f);
                wroteRefl = true;
                break;
            }
            BSDFSample rbs = {};
            if (!rmi.sample(rsd, sg, rbs, true) || (!rbs.isLobe(LobeType::Delta) && rbs.pdf <= 0.f)) break;
            rThp *= rbs.weight;
            rRay = Ray(rsd.computeRayOrigin(!rbs.isLobe(LobeType::Transmission)), rbs.wo, 0.f, 1e6f);
        }
    }
    if (!wroteRefl)
    {
        gReflPosW[px] = float4(0.f);
    }
    gTermEmissive[px] = float4(all(isfinite(emissiveSum)) ? max(0.f, emissiveSum) : float3(0.f), 1.f);
}
#endif // GAME_GI_NEED_SCENE

// ============================================================================
// 3. View-Driven Disocclusion Micro-Hash Registration
// ============================================================================
float evalPrimaryPyramidTrust(float3 posW, float3 geoNorm)
{
    float3 relT = posW - gFrame.cameraPos;
    float distT = length(relT);
    float cosPin = dot(-relT, geoNorm) / max(distT, 1e-6f);
    float tapTol = 2.2f * distT * gFrame.pixelWorldScale / max(0.12f, abs(cosPin)) + 2e-4f * max(gFrame.sceneRadius, 1.f);
    if (cosPin <= 0.10f) return 0.f;

    float4 clip = mul(gFrame.viewProj, float4(posW, 1.f));
    if (clip.w <= 1e-4f || !all(isfinite(clip))) return 0.f;
    float invW = 1.f / clip.w;
    float zc = clip.z * invW;
    if (zc <= 0.f || zc >= 1.f) return 0.f;
    float2 filmPos = (clip.xy * invW * float2(0.5f, -0.5f) + 0.5f) * float2(gFrame.screenDim);
    if (any(filmPos < 0.5f) || any(filmPos >= float2(gFrame.screenDim) - 0.5f)) return 0.f;

    int2 base0 = int2(floor(filmPos - 0.5f));
    [unroll] for (uint k = 0u; k < 4u; ++k)
    {
        int2 q = clamp(base0 + int2(int(k & 1u), int(k >> 1u)), int2(0), int2(gFrame.screenDim) - 1);
        uint idx = uint(q.y) * gFrame.screenDim.x + uint(q.x);
        if (!giPointMatchesCell(gFrame, relT, geoNorm, tapTol * 1.6f, uint2(q), gPyrMeta[idx], 0u))
            return 0.f;
    }

    static const int2 kDirs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    static const int kSteps[3] = { 2, 5, 8 };
    static const float kScores[3] = { 0.25f, 0.55f, 0.85f };
    float ringScore = 1.f;
    [unroll] for (uint d = 0u; d < 4u; ++d)
    {
        [unroll] for (uint r = 0u; r < 3u; ++r)
        {
            int2 qr = clamp(int2(filmPos) + kDirs[d] * kSteps[r], int2(0), int2(gFrame.screenDim) - 1);
            uint2 keyR = gPyrMeta[uint(qr.y) * gFrame.screenDim.x + uint(qr.x)];
            float3 rNorm; float rH;
            if (giUnpackSurfaceKey(keyR, rNorm, rH) &&
                !giPointMatchesCell(gFrame, relT, geoNorm, tapTol * (1.8f + 0.5f * float(r)), uint2(qr), keyR, 0u))
            {
                float3 rRel = giReconstructRelPos(gFrame, uint2(qr), 0u, rNorm, rH);
                if (length(rRel) < distT)
                {
                    ringScore = min(ringScore, kScores[r]);
                    break;
                }
            }
        }
    }

    float borderDist = min(min(filmPos.x, float(gFrame.screenDim.x) - filmPos.x),
                           min(filmPos.y, float(gFrame.screenDim.y) - filmPos.y));
    return ringScore * smoothstep(0.5f, 8.5f, borderDist) * smoothstep(0.10f, 0.25f, cosPin);
}

void insertDisoccKey(uint2 key)
{
    uint baseSlot = giDisoccHashSlot(key);
    [loop] for (uint p = 0u; p < kDisoccMaxProbe; ++p)
    {
        uint slot = (baseSlot + p) & kDisoccMask;
        uint2 existing = gDisoccKeys[slot];
        if (existing.x == key.x && existing.y == key.y) return;
        if (existing.y == 0u)
        {
            uint prevHi = 0u;
            InterlockedCompareExchange(gDisoccKeys[slot].y, 0u, key.y, prevHi);
            if (prevHi == 0u)
            {
                gDisoccKeys[slot].x = key.x;
                return;
            }
            if (prevHi == key.y && gDisoccKeys[slot].x == key.x) return;
        }
    }
}

void registerDisoccSurfacePoint(float3 posW, float3 geoNorm, float fpWidth)
{
    if (evalPrimaryPyramidTrust(posW, geoNorm) >= 0.999f) return;

    float bloomScale = 1.f / max(0.25f, gFrame.sceneRadius * 0.04f);
    int3 bCenter = int3(floor((posW - gFrame.sceneCenter) * bloomScale));
    [unroll] for (int dz = -1; dz <= 1; ++dz)
    [unroll] for (int dy = -1; dy <= 1; ++dy)
    [unroll] for (int dx = -1; dx <= 1; ++dx)
    {
        uint bit = giDisoccBloomBit(bCenter + int3(dx, dy, dz));
        InterlockedOr(gVisibleBounds[6u + (bit >> 5u)], 1u << (bit & 31u));
    }

    float3 relScene = posW - gFrame.sceneCenter;
    int expCaustic = giDisoccCausticScaleExp(gFrame);
    int expGi      = giDisoccGiScaleExp(gFrame);

    [unroll] for (uint mode = 0u; mode < 2u; ++mode)
    {
        bool isCaustic = (mode == 0u);
        if (isCaustic && gFrame.enableCaustics == 0u) continue;
        if (!isCaustic && gFrame.enableGlobalGI == 0u) continue;

        int scExp = isCaustic ? expCaustic : expGi;
        float cellSize = giScaleExpToSize(scExp);
        float2 uvGrid; int szMain; int szAdj; uint axisId; float cellArea;
        giDisoccProject(relScene, geoNorm, cellSize, uvGrid, szMain, szAdj, axisId, cellArea);
        bool frontSign = (axisId == 1u) ? (geoNorm.y >= 0.f) : ((axisId == 0u) ? (geoNorm.x >= 0.f) : (geoNorm.z >= 0.f));

        int2 baseUv = int2(floor(uvGrid - 0.5f));
        [unroll] for (uint k = 0u; k < 4u; ++k)
        {
            int2 qUv = baseUv + int2(int(k & 1u), int(k >> 1u));
            insertDisoccKey(giPackDisoccKey2D(qUv, szMain, axisId, frontSign, scExp, isCaustic));
            insertDisoccKey(giPackDisoccKey2D(qUv, szAdj,  axisId, frontSign, scExp, isCaustic));
        }
    }
}

[numthreads(8, 8, 1)]
void csRegisterDisoccluded(uint3 dtid : SV_DispatchThreadID)
{
    uint2 px = dtid.xy;
    if (any(px >= gFrame.screenDim)) return;

    float4 tPos = gTermPosW[px];
    if (tPos.w >= 1.5f)
    {
        float4 tGeo = gTermGeoNormArea[px];
        registerDisoccSurfacePoint(tPos.xyz, tGeo.xyz, tGeo.w);
    }

    float4 rPos = gReflPosW[px];
    if (rPos.w > 0.5f)
    {
        registerDisoccSurfacePoint(rPos.xyz, gReflGeoNorm[px].xyz, gReflViewDir[px].w);
    }
}

#if GAME_GI_NEED_SCENE
// ============================================================================
// 4. Decoupled Direct Lighting (Fast RIS + MIS Specular) + Screen-Space GTAO
// ============================================================================
// Zero-vertex-fetch shadow ray that transmits through thin architectural glass panes!
float3 traceDirectShadow(float3 origin, float3 dir, float maxDist)
{
    float3 trans = float3(1.f);
    Ray ray = Ray(origin, dir, 1e-4f, max(1e-3f, maxDist - 2e-4f));
    [loop] for (uint step = 0u; step < 3u; ++step)
    {
        float hitT = 0.f;
        HitInfo hit = traceSceneRay<1>(ray, hitT, RAY_FLAG_NONE, 0xffu, false);
        if (!hit.isValid()) return trans;
        if (hit.getType() != HitType::Triangle) return 0.f;

        TriangleHit triHit = hit.getTriangleHit();
        uint matID = gScene.getMaterialID(triHit.instanceID);
        MaterialHeader hdr = gScene.materials.getMaterialHeader(matID);

        if (hdr.isThinSurface() && gScene.materials.isBasicMaterial(matID))
        {
            BasicMaterialData md = gScene.materials.getBasicMaterialData(matID);
            if (float(md.specularTransmission) > 0.05f)
            {
                trans *= float(md.specularTransmission) * max(float3(0.05f), float3(md.transmission));
                ray = Ray(ray.origin + dir * (hitT + 5e-4f), dir, 1e-4f, max(1e-4f, ray.tMax - hitT - 5e-4f));
                if (any(trans > 1e-3f)) continue;
            }
        }
        return 0.f;
    }
    return 0.f;
}

float misWeightBalance(float pdfA, float pdfB)
{
    float sum = pdfA + pdfB;
    return sum > 1e-12f ? (pdfA / sum) : 0.f;
}

// Fast analytic BSDF target weight for RIS candidate resampling (avoids M virtual IMaterialInstance calls per pixel!)
float evalFastTargetLum(const ShadingData sd, const BSDFProperties props, float3 wi, float3 LiOverPdf)
{
    float NoL = dot(props.guideNormal, wi);
    if (NoL <= 0.f)
    {
        if (!props.isTransmissive) return 0.f;
        return luminance(props.diffuseTransmissionAlbedo * kGiInvPi * abs(NoL) * LiOverPdf);
    }
    float3 brdf = props.diffuseReflectionAlbedo * kGiInvPi;
    if (any(props.specularReflectionAlbedo > 1e-3f))
    {
        float3 H = normalize(sd.V + wi);
        float NoH = saturate(dot(props.guideNormal, H));
        float a2 = max(0.0064f, props.roughness * props.roughness);
        a2 = a2 * a2;
        float denom = NoH * NoH * (a2 - 1.f) + 1.f;
        float D = a2 / max(kGiPi * denom * denom, 1e-5f);
        brdf += props.specularReflectionAlbedo * min(D * 0.25f, 8.f);
    }
    return luminance(brdf * NoL * LiOverPdf);
}

float3 evalDirectPointRIS(uint2 px, HitInfo hit, float3 viewDir, bool isReflBranch, inout TinyUniformSampleGenerator sg)
{
    if (!hit.isValid() || hit.getType() != HitType::Triangle) return 0.f;
    TriangleHit triHit = hit.getTriangleHit();
    VertexData v = gScene.getVertexData(triHit);
    uint matID = gScene.getMaterialID(triHit.instanceID);
    ShadingData sd = gScene.materials.prepareShadingData(v, matID, viewDir);
    let mi = gScene.materials.getMaterialInstance(sd, ExplicitLodTextureSampler(0.f), (uint)MaterialInstanceHints::AdjustShadingNormal);
    let props = mi.getProperties(sd);

    float3 directSum = float3(0.f);
    float3 shadowOrigin = sd.computeRayOrigin(true);

    // A. Deterministic Directional Lights (crisp sun shadows!)
#if USE_ANALYTIC_LIGHTS
    [loop] for (uint d = 0u; d < gDirAnalyticCount; ++d)
    {
        LightData dirLight = gScene.getLight(gDirAnalyticIds[d]);
        AnalyticLightSample ls = {};
        if (sampleDirectionalLight(sd.posW, dirLight, ls))
        {
            float3 fCos = mi.eval(sd, ls.dir, sg);
            if (any(fCos > 1e-6f))
            {
                float3 vis = traceDirectShadow(shadowOrigin, ls.dir, 1e5f);
                directSum += vis * fCos * ls.Li;
            }
        }
    }
#endif

    bool isGlossySurf = (props.roughness < 0.24f) && (luminance(props.specularReflectionAlbedo) > 0.06f || props.roughness < 0.10f);
    bool doBsdfMis = (USE_EMISSIVE_LIGHTS || USE_ENV_LIGHT) && isGlossySurf;

    // B. Weighted RIS over Local Analytic + Emissive Mesh + EnvMap Lights (M fast candidates -> 1 exact BSDF + 1 shadow ray!)
    float pAna = gLocalAnalyticCount > 0u ? gFrame.probAnalytic : 0.f;
    float pEmi = USE_EMISSIVE_LIGHTS ? gFrame.probEmissive : 0.f;
    float pEnv = USE_ENV_LIGHT ? gFrame.probEnv : 0.f;
    float pTotal = pAna + pEmi + pEnv;
    if (pTotal > 1e-6f)
    {
        pAna /= pTotal;
        pEmi /= pTotal;
        pEnv /= pTotal;

        float3 resLiOverPdf = 0.f;
        float  resSourcePdf = 0.f;
        float3 resDir       = float3(0, 1, 0);
        float  resDist      = 0.f;
        float  resTargetPdf = 0.f;
        float  resWSum      = 0.f;
        bool   resIsDelta   = false;

        uint M = isReflBranch ? 2u : max(1u, gFrame.risCandidates + ((USE_EMISSIVE_LIGHTS && gLocalAnalyticCount == 0u && gDirAnalyticCount == 0u) ? 4u : 0u));
        [loop] for (uint m = 0u; m < M; ++m)
        {
            float uSrc = sampleNext1D(sg);
            float3 candDir = 0.f;
            float  candDist = 0.f;
            float3 candLiOverPdf = 0.f;
            float  candSrcPdf = 0.f;
            bool   candDelta = false;
            bool   candValid = false;

            if (uSrc < pAna && gLocalAnalyticCount > 0u)
            {
#if USE_ANALYTIC_LIGHTS
                uint pick = min(uint(sampleNext1D(sg) * float(gLocalAnalyticCount)), gLocalAnalyticCount - 1u);
                LightData ld = gScene.getLight(gLocalAnalyticIds[pick]);
                AnalyticLightSample ls = {};
                if (sampleLight(sd.posW, ld, sg, ls))
                {
                    float pickProb = pAna / float(gLocalAnalyticCount);
                    candDir = ls.dir;
                    candDist = ls.distance;
                    candLiOverPdf = ls.Li / pickProb;
                    candSrcPdf = ls.pdf * pickProb;
                    candDelta = (ls.pdf <= 0.f);
                    candValid = all(isfinite(candLiOverPdf));
                }
#endif
            }
            else if (uSrc < pAna + pEmi)
            {
#if USE_EMISSIVE_LIGHTS
                TriangleLightSample tls = {};
                if (gEmissiveSampler.sampleLight(sd.posW, sd.getOrientedFaceNormal(), false, sg, tls) && tls.pdf > 1e-9f)
                {
                    float lightPdf = tls.pdf * pEmi;
                    candDir = tls.dir;
                    candDist = tls.distance;
                    candLiOverPdf = tls.Le / lightPdf;
                    candSrcPdf = lightPdf;
                    candValid = all(isfinite(candLiOverPdf));
                }
#endif
            }
            else
            {
#if USE_ENV_LIGHT
                EnvMapSample els = {};
                if (gEnvMapSampler.sample(sampleNext2D(sg), els) && els.pdf > 1e-9f)
                {
                    float lightPdf = els.pdf * pEnv;
                    candDir = els.dir;
                    candDist = 1e5f;
                    candLiOverPdf = els.Le / lightPdf;
                    candSrcPdf = lightPdf;
                    candValid = all(isfinite(candLiOverPdf));
                }
#endif
            }

            if (candValid)
            {
                float targetP = evalFastTargetLum(sd, props, candDir, candLiOverPdf);
                if (targetP > 1e-8f && isfinite(targetP))
                {
                    float wi = targetP / float(M);
                    resWSum += wi;
                    if (sampleNext1D(sg) * resWSum < wi)
                    {
                        resLiOverPdf = candLiOverPdf;
                        resSourcePdf = candSrcPdf;
                        resTargetPdf = targetP;
                        resDir       = candDir;
                        resDist      = candDist;
                        resIsDelta   = candDelta;
                    }
                }
            }
        }

        if (resTargetPdf > 1e-8f && resWSum > 0.f)
        {
            float3 fCos = mi.eval(sd, resDir, sg);
            if (any(fCos > 1e-6f))
            {
                float3 rayOrg = sd.computeRayOrigin(dot(resDir, sd.faceN) >= 0.f);
                float3 vis = traceDirectShadow(rayOrg, resDir, resDist);
                if (any(vis > 0.f))
                {
                    float mis = (doBsdfMis && !resIsDelta && resSourcePdf > 0.f)
                                ? misWeightBalance(resSourcePdf, mi.evalPdf(sd, resDir))
                                : 1.f;
                    float ucW = resWSum / resTargetPdf;
                    directSum += vis * fCos * resLiOverPdf * (mis * ucW);
                }
            }
        }
    }

    // C. MIS BSDF Sample for Smooth Glossy / Metallic Direct Reflections of Area Lights & EnvMap!
#if USE_EMISSIVE_LIGHTS || USE_ENV_LIGHT
    if (doBsdfMis)
    {
        bool runChecker = (gFrame.singleFrameMode != 0u) || (props.roughness < 0.06f) || (((px.x ^ px.y ^ gFrame.frameIndex) & 1u) == 0u);
        float checkerWeight = (gFrame.singleFrameMode == 0u && props.roughness >= 0.06f) ? 2.f : 1.f;
        if (runChecker)
        {
            BSDFSample bs = {};
            if (mi.sample(sd, sg, bs, true) && bs.pdf > 1e-6f && !bs.isLobe(LobeType::Delta))
            {
                Ray bRay = Ray(sd.computeRayOrigin(!bs.isLobe(LobeType::Transmission)), bs.wo, 1e-4f, 1e5f);
                float bHitT = 0.f;
                HitInfo bHit = traceSceneRay<1>(bRay, bHitT, RAY_FLAG_NONE, 0xffu, false);
                if (!bHit.isValid())
                {
#if USE_ENV_LIGHT
                    float3 Le = gScene.envMap.eval(bs.wo);
                    if (any(Le > 1e-6f))
                    {
                        float lightPdf = gEnvMapSampler.evalPdf(bs.wo) * pEnv;
                        float mis = misWeightBalance(bs.pdf, lightPdf);
                        directSum += bs.weight * Le * (mis * checkerWeight);
                    }
#endif
                }
                else if (bHit.getType() == HitType::Triangle)
                {
#if USE_EMISSIVE_LIGHTS
                    TriangleHit bTri = bHit.getTriangleHit();
                    uint triIdx = gScene.lightCollection.getTriangleIndex(bTri.instanceID, bTri.primitiveIndex);
                    if (triIdx != LightCollection::kInvalidIndex)
                    {
                        VertexData bv = gScene.getVertexData(bTri);
                        uint bMat = gScene.getMaterialID(bTri.instanceID);
                        float3 Le = gScene.materials.evalEmissive(bMat, bv.texC);
                        if (any(Le > 1e-6f) && dot(bv.faceNormalW, -bs.wo) > 0.f)
                        {
                            TriangleLightHit tlh;
                            tlh.triangleIndex = triIdx;
                            tlh.posW = bv.posW;
                            tlh.normalW = bv.faceNormalW;
                            float lightPdf = gEmissiveSampler.evalPdf(sd.posW, sd.getOrientedFaceNormal(), false, tlh) * pEmi;
                            float mis = misWeightBalance(bs.pdf, lightPdf);
                            directSum += bs.weight * Le * (mis * checkerWeight);
                        }
                    }
#endif
                }
            }
        }
    }
#endif

    float lum = luminance(directSum);
    if (lum > 120.f) directSum *= (120.f + log(1.f + lum - 120.f)) / lum;
    return all(isfinite(directSum)) ? max(0.f, directSum) : 0.f;
}

float computeScreenGTAO(uint2 px, float3 posW, float3 shadingNorm, float viewZ)
{
    if (gFrame.gtaoStrength <= 1e-4f) return 1.f;
    float radiusWorld = min(0.42f, max(0.06f, gFrame.indirectWorldRadius * 0.55f));
    float radiusPx = clamp(radiusWorld / max(viewZ * gFrame.pixelWorldScale, 1e-4f), 3.f, 20.f);

    float ign = frac(52.9829189f * frac(0.06711056f * float(px.x) + 0.00583715f * float(px.y)));
    float rot = (ign + float(gFrame.frameIndex & 3u) * 0.25f) * kGiPi;
    float occSum = 0.f;
    [unroll] for (uint d = 0u; d < 2u; ++d)
    {
        float ang = rot + float(d) * (0.5f * kGiTwoPi);
        float2 dir2 = float2(cos(ang), sin(ang));
        float maxHorizon = 0.f;
        [unroll] for (uint s = 1u; s <= 2u; ++s)
        {
            float stepPx = radiusPx * ((float(s) - 0.35f * ign) * 0.5f);
            int2 q = int2(round(float2(px) + dir2 * stepPx));
            if (any(q < 0) || any(q >= int2(gFrame.screenDim))) continue;
            float4 qPos = gTermPosW[q];
            if (qPos.w <= 0.5f) continue;
            float3 delta = qPos.xyz - posW;
            float dist = sqrt(max(dot(delta, delta), 1e-8f));
            if (dist > radiusWorld * 1.35f) continue;
            float falloff = saturate(1.f - dist / (radiusWorld * 1.35f));
            float sinH = saturate(dot(delta / dist, shadingNorm) - 0.08f);
            maxHorizon = max(maxHorizon, sinH * falloff);
        }
        occSum += maxHorizon;
    }
    float rawAo = saturate(1.f - 0.5f * occSum * gFrame.gtaoStrength);
    return max(0.24f, rawAo);
}

[numthreads(8, 8, 1)]
void csDirectLightingGTAO(uint3 dtid : SV_DispatchThreadID)
{
    uint2 px = dtid.xy;
    if (any(px >= gFrame.screenDim)) return;

    TinyUniformSampleGenerator sg = TinyUniformSampleGenerator(px, gFrame.frameIndex * 104729u + gFrame.randomSeed + 17u);

    float4 tPos = gTermPosW[px];
    float3 directRad = 0.f;
    float ao = 1.f;
    if (tPos.w > 0.5f)
    {
        float4 vDirZ = gTermViewDir[px];
        HitInfo tHit = HitInfo(gTermHit[px]);
        directRad = evalDirectPointRIS(px, tHit, vDirZ.xyz, false, sg);
        if (tPos.w < 1.5f)
        {
            ao = computeScreenGTAO(px, tPos.xyz, gTermNormRough[px].xyz, max(0.05f, vDirZ.w));
        }
    }
    gDirectOut[px] = float4(directRad, ao);

    float3 reflDirect = 0.f;
    if (gReflPosW[px].w > 0.5f)
    {
        HitInfo rHit = HitInfo(gReflHit[px]);
        reflDirect = evalDirectPointRIS(px, rHit, gReflViewDir[px].xyz, true, sg);
    }
    gReflDirectOut[px] = float4(reflDirect, 1.f);
}
#endif // GAME_GI_NEED_SCENE
