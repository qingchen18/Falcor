#include "VBufferPM.h"
#include <algorithm>
#include <cstring>
#include <cmath>
#include "Scene/Animation/AnimationController.h"
#include <vector>

using namespace Falcor;

namespace hrender
{
VBufferPM::VBufferPM(ref<Device> device) : RenderPass("VBufferPM"), mpDevice(std::move(device))
{
    if (!mpDevice) FALCOR_THROW("VBufferPM requires a device");
}

bool VBufferPM::initialize(RenderContext* context, const ResourceManager::SharedPtr& resources)
{
    if (!RenderPass::initialize(context, resources)) return false;
    // All legacy channels are explicit; no dependency on a preceding raster pass.
    for (const char* name : {"gViewWorld", "gThp", "gEmissive", "gPosW", "gNormalWRoughnessMaterialID",
                             "gDiffuseRadianceHitDist", "SVGF_NormalW", "gDiffuseDepth", "gPathInfo"})
        resources->requestTextureResource(name, ResourceFormat::RGBA32Float);
    resources->requestTextureResource("gVBuffer", ResourceFormat::RGBA32Uint);
    resources->requestTextureResource("gLinDepth", ResourceFormat::R32Float);
    resources->requestTextureResource("gMVec", ResourceFormat::RG32Float);
    resources->requestTextureResource("SVGF_NormalFwidth", ResourceFormat::RG32Float);
    resources->requestTextureResource("sspmReceiverPosition", ResourceFormat::RGBA32Float);
    resources->requestTextureResource("sspmReceiverNormalArea", ResourceFormat::RGBA32Float);
    resources->requestTextureResource("sspmReceiverSurface", ResourceFormat::RG32Uint);
    resources->requestTextureResource("sspmTerminalNormal", ResourceFormat::RGBA32Float);
    resources->requestTextureResource("sspmTerminalSurface", ResourceFormat::RG32Uint);
    const int32_t reflExtent = mFresnelReflection ? -1 : 1;
    for (const char* name : {"sspmReflPosW", "sspmReflNormal", "sspmReflThroughput", "sspmReflCaustic"})
    {
        resources->requestTextureResource(name, ResourceFormat::RGBA32Float, ResourceManager::kDefaultFlags, reflExtent, reflExtent);
        resources->updateTextureSize(name, reflExtent, reflExtent);
    }
    resources->requestTextureResource("sspmReflSurface", ResourceFormat::RG32Uint, ResourceManager::kDefaultFlags, reflExtent, reflExtent);
    resources->updateTextureSize("sspmReflSurface", reflExtent, reflExtent);
    if (mEnhancedReceiverCoverage)
    {
        for (const char* name : {"sspmV6TerminalTriangle0", "sspmV6TerminalTriangle1", "sspmV6TerminalTriangle2"})
            resources->requestTextureResource(name, ResourceFormat::RGBA32Float);
        resources->requestTextureResource("sspmV6TerminalPrimitive", ResourceFormat::R32Uint);
    }
    resources->initializeResources();
    mpStatistics = mpDevice->createStructuredBuffer(sizeof(uint32_t), 8);
    context->clearUAV(mpStatistics->getUAV().get(), uint4(0));
    return true;
}

void VBufferPM::setScene(const ref<Scene>& scene)
{
    RenderPass::setScene(scene);
    mpProgram = nullptr;
    mpVars = nullptr;
    mReceiverAtlasDirty = true;
    mJitterFrameIndex = 0;
    mStaticJitterCount = 0;
    mPrevCamValid = false;
}

void VBufferPM::setSamplingMode(uint32_t mode)
{
    if (mode > 2) FALCOR_THROW("VBufferPM sampling mode must be 0, 1 or 2");
    if (mSamplingMode != mode) { mSamplingMode = mode; refresh(); }
}

void VBufferPM::setAdaptiveSSPM(bool enabled)
{
    if (mAdaptiveSSPM != enabled) { mAdaptiveSSPM = enabled; mReceiverAtlasDirty = true; refresh(); }
}

void VBufferPM::setTransmissionPolicy(uint32_t policy)
{
    if (policy > 3u) FALCOR_THROW("Camera transmission policy must be 0..3.");
    if (mTransmissionPolicy == policy) return;
    mTransmissionPolicy = policy;
    mpProgram = nullptr;
    mpVars = nullptr;
    refresh();
}

void VBufferPM::setCutawayCamera(bool enabled)
{
    if(mCutawayCamera==enabled) return;
    mCutawayCamera=enabled;
    mpProgram=nullptr;mpVars=nullptr;
    refresh();
}

void VBufferPM::setConsistentTransport(bool enabled)
{
    if (mConsistentTransport == enabled) return;
    mConsistentTransport = enabled;
    mpProgram = nullptr;
    mpVars = nullptr;
    refresh();
}

void VBufferPM::setEnhancedReceiverCoverage(bool enabled)
{
    if (mEnhancedReceiverCoverage == enabled) return;
    mEnhancedReceiverCoverage = enabled;
    mpProgram = nullptr;
    mpVars = nullptr;
    mReceiverAtlasDirty = true;
    refresh();
}

void VBufferPM::setMaxPathLength(uint32_t value)
{
    if (!value || value > 64) FALCOR_THROW("VBufferPM path length must be in [1,64]");
    mMaxPathLength = value;
    refresh();
}

void VBufferPM::setGameReceiverMetadata(bool enabled)
{
    if (mGameReceiverMetadata == enabled) return;
    mGameReceiverMetadata = enabled;
    mpProgram = nullptr;
    mpVars = nullptr;
    refresh();
}

void VBufferPM::setMinimalVBuffer(bool enabled)
{
    if (mMinimalVBuffer == enabled) return;
    mMinimalVBuffer = enabled;
    mUnusedChannelsCleared = false;
    mpProgram = nullptr;
    mpVars = nullptr;
    refresh();
}

void VBufferPM::setFresnelReflection(bool enabled)
{
    if (mFresnelReflection == enabled) return;
    mFresnelReflection = enabled;
    if (mpResources)
    {
        const int32_t reflExtent = mFresnelReflection ? -1 : 1;
        for (const char* name : {"sspmReflPosW", "sspmReflNormal", "sspmReflThroughput", "sspmReflCaustic", "sspmReflSurface"})
            mpResources->updateTextureSize(name, reflExtent, reflExtent);
        mpResources->initializeResources();
    }
    mpProgram = nullptr;
    mpVars = nullptr;
    refresh();
}

void VBufferPM::setWriteHitInfo(bool enabled)
{
    if (mWriteHitInfo == enabled) return;
    mWriteHitInfo = enabled;
    mpProgram = nullptr;
    mpVars = nullptr;
    refresh();
}

void VBufferPM::setGeneralPbr(bool enabled)
{
    if (mGeneralPbr == enabled) return;
    mGeneralPbr = enabled;
    mpProgram = nullptr;
    mpVars = nullptr;
    refresh();
}

void VBufferPM::setTemporalJitter(bool enabled)
{
    if (mTemporalJitter == enabled) return;
    mTemporalJitter = enabled;
    mJitterFrameIndex = 0;
    mStaticJitterCount = 0;
    mPrevCamValid = false;
    refresh();
}

void VBufferPM::createProgram()
{
    if (!mpScene) return;
    if (mpScene->hasGeometryType(Scene::GeometryType::Custom))
        FALCOR_THROW("VBufferPM currently supports triangle research scenes only");
    ProgramDesc desc;
    desc.addShaderModules(mpScene->getShaderModules());
    desc.addShaderLibrary(mEnhancedReceiverCoverage ? "HRender/Shaders/VBufferPMV6/VBufferPM.rt.slang"
                                                   : "HRender/Shaders/VBufferPM/VBufferPM.rt.slang");
    desc.addTypeConformances(mpScene->getTypeConformances());
    desc.setMaxPayloadSize(mGeneralPbr ? 96u : 80u);
    desc.setMaxAttributeSize(mpScene->getRaytracingMaxAttributeSize());
    desc.setMaxTraceRecursionDepth(1); // The path loop is in ray generation.
    auto table = RtBindingTable::create(2, 2, mpScene->getGeometryCount());
    table->setRayGen(desc.addRayGen("rayGen"));
    table->setMiss(0, desc.addMiss("primaryMiss"));
    table->setMiss(1, desc.addMiss("depthMiss"));
    auto primary = desc.addHitGroup("primaryClosestHit", "primaryAnyHit");
    auto depth = desc.addHitGroup("depthClosestHit", "depthAnyHit");
    table->setHitGroup(0, mpScene->getGeometryIDs(Scene::GeometryType::TriangleMesh), primary);
    table->setHitGroup(1, mpScene->getGeometryIDs(Scene::GeometryType::TriangleMesh), depth);
    auto defines = mpScene->getSceneDefines();
    defines.add("PAD_RANDOM_NUMBERS", "0");
    defines.add("HRENDER_WEIGHTED_TRANSMISSION", std::to_string(mTransmissionPolicy));
    defines.add("HRENDER_CONSISTENT_TRANSPORT", mConsistentTransport ? "1" : "0");
    defines.add("HRENDER_GAME_RECEIVERS", mGameReceiverMetadata ? "1" : "0");
    defines.add("HRENDER_CAMERA_CUTAWAY", mCutawayCamera ? "1" : "0");
    defines.add("HRENDER_MINIMAL_VBUFFER", (!mEnhancedReceiverCoverage && !mAdaptiveSSPM && mMinimalVBuffer && mGameReceiverMetadata) ? "1" : "0");
    defines.add("HRENDER_FRESNEL_REFLECTION", (!mEnhancedReceiverCoverage && mFresnelReflection) ? "1" : "0");
    defines.add("HRENDER_WRITE_VBUFFER_HIT", mWriteHitInfo ? "1" : "0");
    defines.add("HRENDER_GENERAL_PBR", mGeneralPbr ? "1" : "0");
    const bool hasEnvBg = (mpScene->useEnvBackground() || mpScene->useEnvLight()) && mpScene->getEnvMap() != nullptr;
    defines.add("USE_ENV_LIGHT", (mpScene->useEnvLight() && mpScene->getEnvMap() != nullptr) ? "1" : "0");
    defines.add("USE_ENV_BACKGROUND", hasEnvBg ? "1" : "0");
    mCutawayEnclosureCount=0;
    if(mCutawayCamera)
    {
        const auto& bounds=mpScene->getSceneBounds();
        const auto extent=bounds.extent();
        mCutawayInterior=bounds.center();
        const auto& matrices=mpScene->getAnimationController()->getGlobalMatrices();
        std::vector<uint32_t> enclosures(std::max(1u,mpScene->getGeometryInstanceCount()),0u);
        // 仅对场景边界附近的大型静态平面定义剖视内侧，不按材质名字识别墙壁。
        for(uint32_t i=0;i<mpScene->getGeometryInstanceCount();++i)
        {
            const auto& instance=mpScene->getGeometryInstance(i);
            if(instance.getType()!=GeometryType::TriangleMesh || instance.isDynamic()) continue;
            const auto box=mpScene->getMeshBounds(instance.geometryID).transform(matrices.at(instance.globalMatrixID));
            const auto size=box.extent();
            for(uint32_t axis=0;axis<3u;++axis)
            {
                const uint32_t a=(axis+1u)%3u,b=(axis+2u)%3u;
                const float tolerance=std::max(1e-5f,extent[axis]*.02f);
                if(size[axis]<=std::max(1e-5f,extent[axis]*1e-5f) &&
                   size[a]>=extent[a]*.5f && size[b]>=extent[b]*.5f &&
                   (std::abs(box.center()[axis]-bounds.minPoint[axis])<=tolerance ||
                    std::abs(box.center()[axis]-bounds.maxPoint[axis])<=tolerance))
                    enclosures[i]=1u;
            }
            mCutawayEnclosureCount+=enclosures[i];
        }
        mpCutawayEnclosures=mpDevice->createStructuredBuffer(sizeof(uint32_t),uint32_t(enclosures.size()),
            ResourceBindFlags::ShaderResource,MemoryType::DeviceLocal,enclosures.data());
    }
    mpProgram = Program::create(mpDevice, desc, defines);
    mpVars = RtProgramVars::create(mpDevice, mpProgram, table);
}

void VBufferPM::execute(RenderContext* context)
{
    if (!mpScene) return;
    const auto atlasUpdates = IScene::UpdateFlags::GeometryMoved | IScene::UpdateFlags::CameraSwitched |
        IScene::UpdateFlags::SceneGraphChanged | IScene::UpdateFlags::MaterialsChanged | IScene::UpdateFlags::GeometryChanged |
        IScene::UpdateFlags::MeshesChanged | IScene::UpdateFlags::DisplacementChanged | IScene::UpdateFlags::RecompileNeeded;
    const auto& frame = mpResources->getFrameState();
    const auto screenSize = mpResources->getScreenSize();
    const bool updateAtlas = mAdaptiveSSPM && (mReceiverAtlasDirty || !frame.historyValid ||
        screenSize.x != mReceiverAtlasSize.x || screenSize.y != mReceiverAtlasSize.y ||
        std::memcmp(&frame.viewProjection, &mReceiverAtlasViewProjection, sizeof(float4x4)) != 0 ||
        is_set(mpScene->getUpdates(), atlasUpdates));
    if (!mpProgram || is_set(mpScene->getUpdates(), IScene::UpdateFlags::RecompileNeeded | IScene::UpdateFlags::EnvMapChanged | IScene::UpdateFlags::RenderSettingsChanged)) createProgram();
    auto var = mpVars->getRootVar();
    mpScene->bindShaderData(var["gScene"]);
    const bool fastMinimal = !mEnhancedReceiverCoverage && !mAdaptiveSSPM && mMinimalVBuffer && mGameReceiverMetadata;
    const bool needUnusedClear = !fastMinimal || !mUnusedChannelsCleared ||
        screenSize.x != mReceiverAtlasSize.x || screenSize.y != mReceiverAtlasSize.y;
    for (const char* name : {"gThp", "gEmissive", "gPosW", "gDiffuseRadianceHitDist", "gLinDepth", "gPathInfo"})
    {
        auto texture = mpResources->getTexture(name);
        mpResources->clearTexture(context, texture, float4(0.f));
        var[name] = texture;
    }
    for (const char* name : {"gVBuffer", "gViewWorld", "gNormalWRoughnessMaterialID", "SVGF_NormalW", "SVGF_NormalFwidth", "gMVec"})
    {
        auto texture = mpResources->getTexture(name);
        if (needUnusedClear) mpResources->clearTexture(context, texture, float4(0.f));
        var[name] = texture;
    }
    auto depth = mpResources->getTexture("gDiffuseDepth");
    if (!mAdaptiveSSPM || updateAtlas) mpResources->clearTexture(context, depth, float4(0.f, 0.f, 0.f, 1.f));
    var["gDiffuseDepth"] = depth;
    {
        auto recPos = mpResources->getTexture("sspmReceiverPosition");
        if (updateAtlas || (!fastMinimal && mGameReceiverMetadata) || needUnusedClear)
            mpResources->clearTexture(context, recPos, float4(0.f));
        var["sspmReceiverPosition"] = recPos;
    }
    for (const char* name : {"sspmReceiverNormalArea", "sspmReceiverSurface"})
    {
        auto texture = mpResources->getTexture(name);
        if (updateAtlas || mGameReceiverMetadata) mpResources->clearTexture(context, texture, float4(0.f));
        var[name] = texture;
    }
    for (const char* name : {"sspmTerminalNormal", "sspmTerminalSurface"})
    {
        auto texture = mpResources->getTexture(name);
        if (mAdaptiveSSPM || mGameReceiverMetadata) mpResources->clearTexture(context, texture, float4(0.f));
        var[name] = texture;
    }
    if (!mEnhancedReceiverCoverage && mFresnelReflection)
    {
        auto reflPos = mpResources->getTexture("sspmReflPosW");
        mpResources->clearTexture(context, reflPos, float4(0.f));
        var["sspmReflPosW"] = reflPos;
        var["sspmReflNormal"] = mpResources->getTexture("sspmReflNormal");
        var["sspmReflSurface"] = mpResources->getTexture("sspmReflSurface");
        var["sspmReflThroughput"] = mpResources->getTexture("sspmReflThroughput");
    }
    if (fastMinimal && needUnusedClear)
    {
        mUnusedChannelsCleared = true;
        mReceiverAtlasSize = screenSize;
    }
    if (mEnhancedReceiverCoverage)
        for (const char* name : {"sspmV6TerminalTriangle0", "sspmV6TerminalTriangle1", "sspmV6TerminalTriangle2",
                                 "sspmV6TerminalPrimitive"})
        {
            auto texture = mpResources->getTexture(name);
            mpResources->clearTexture(context, texture, float4(0.f));
            var[name] = texture;
        }
    context->clearUAV(mpStatistics->getUAV().get(), uint4(0));
    var["gStatistics"] = mpStatistics;
    auto cb = var["PerFrame"];
    // The preserved v5 path keeps its native policy. V6 can explicitly
    // reproduce the original camera choices without changing photon transport.
    cb["gSamplingMode"] = mAdaptiveSSPM && !mEnhancedReceiverCoverage ? 0u : mSamplingMode;
    cb["gMaxPathLength"] = mGeneralPbr ? std::max(mMaxPathLength, 32u) : mMaxPathLength;
    cb["gRoughnessCutoff"] = 0.5f;
    const bool mvecHistoryValid = mGeneralPbr
        ? (mPrevCamValid && !is_set(mpScene->getUpdates(), IScene::UpdateFlags::CameraSwitched | IScene::UpdateFlags::RecompileNeeded))
        : mpResources->getFrameState().historyValid;
    cb["gHistoryValid"] = mvecHistoryValid ? 1u : 0u;
    cb["gAdaptiveSSPM"] = mAdaptiveSSPM ? 1u : 0u;
    cb["gUpdateReceiverAtlas"] = updateAtlas ? 1u : 0u;
    if(mCutawayCamera)
    {
        cb["gCutawayInterior"]=mCutawayInterior;
        var["gCutawayEnclosures"]=mpCutawayEnclosures;
    }
    if (mGameReceiverMetadata)
    {
        const auto p = mpScene->getCamera()->getProjMatrix();
        cb["gGamePixelScale"] = float2(2.f/(std::abs(p[0][0])*screenSize.x), 2.f/(std::abs(p[1][1])*screenSize.y));
    }
    {
        const auto& camData = mpScene->getCamera()->getData();
        const float lenU = std::sqrt(camData.cameraU.x * camData.cameraU.x + camData.cameraU.y * camData.cameraU.y + camData.cameraU.z * camData.cameraU.z);
        const float lenW = std::max(1e-6f, std::sqrt(camData.cameraW.x * camData.cameraW.x + camData.cameraW.y * camData.cameraW.y + camData.cameraW.z * camData.cameraW.z));
        const float pixelSpreadTan = (2.f * lenU) / (lenW * float(std::max(1u, screenSize.x)));
        cb["gPixelSpreadTan"] = mGeneralPbr ? pixelSpreadTan : 0.f;

        float2 jitterPx = float2(0.f, 0.f);
        uint32_t motionJitterActive = 0u;
        if (mGeneralPbr && mTemporalJitter)
        {
            const float4x4 curVp = camData.viewProjMatNoJitter;
            bool camMoved = false;
            if (mPrevCamValid)
            {
                for (uint32_t r = 0u; r < 4u && !camMoved; ++r)
                    for (uint32_t c = 0u; c < 4u; ++c)
                        if (std::abs(curVp[r][c] - mPrevCamVpNoJitter[r][c]) > 1e-6f)
                            camMoved = true;
            }
            mPrevCamVpNoJitter = curVp;
            mPrevCamValid = true;
            const bool dyn = is_set(mpScene->getUpdates(), atlasUpdates | IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightIntensityChanged);
            auto halton = [](uint32_t index, uint32_t base) -> float
            {
                float f = 1.f, res = 0.f;
                while (index > 0u)
                {
                    f /= float(base);
                    res += f * float(index % base);
                    index /= base;
                }
                return res;
            };
            const bool hasManyOrEnv = (mpScene->useEnvLight() && mpScene->getEnvMap() != nullptr) ||
                mpScene->useEmissiveLights() || (mpScene->useAnalyticLights() && mpScene->getLightCount() > 4u);

            if (camMoved)
            {
                mStaticJitterCount = 0u;
                if (hasManyOrEnv)
                {
                    const uint32_t phase = (mJitterFrameIndex % 16u) + 1u;
                    jitterPx = (float2(halton(phase, 2u), halton(phase, 3u)) - 0.5f) * 0.88f;
                    motionJitterActive = 1u;
                }
            }
            else
            {
                if (dyn)
                    mStaticJitterCount = (mStaticJitterCount % 256u) + 1u;
                else if (mStaticJitterCount < 256u)
                    ++mStaticJitterCount;

                // Stationary camera: index 1 is exact pixel center (0, 0) for clean N=1 single-frame captures;
                // indices 2..256 sweep 256-sample Halton(2,3) supersampling and freeze at 256 on static scenes for 0.000000 steady RMS.
                if (mStaticJitterCount > 1u)
                {
                    const uint32_t idx = std::min(mStaticJitterCount - 1u, 255u);
                    jitterPx = float2(halton(idx, 2u), halton(idx, 3u)) - 0.5f;
                }
            }
            ++mJitterFrameIndex;
        }
        cb["gCameraJitter"] = jitterPx;
        cb["gMotionJitterActive"] = motionJitterActive;
    }
    mpScene->raytrace(context, mpProgram.get(), mpVars, uint3(mpResources->getScreenSize(), 1));
    if (updateAtlas)
    {
        mReceiverAtlasDirty = false;
        mReceiverAtlasSize = screenSize;
        mReceiverAtlasViewProjection = frame.viewProjection;
    }
    acknowledgeRefresh();
}

VBufferPM::Statistics VBufferPM::readStats(RenderContext* context) const
{
    Statistics result;
    if (!mpStatistics) return result;
    const auto bytes = context->readBuffer<uint32_t>(mpStatistics.get());
    static_assert(sizeof(Statistics) == 8 * sizeof(uint32_t));
    if (bytes.size() != 8) FALCOR_THROW("VBufferPM statistics layout mismatch");
    std::memcpy(&result, bytes.data(), sizeof(result));
    return result;
}
} // namespace hrender
