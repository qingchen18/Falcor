#include "VBufferPM.h"
#include <algorithm>
#include <cstring>
#include <cmath>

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
    if (policy > 2u) FALCOR_THROW("Camera transmission policy must be 0, 1 or 2.");
    if (mTransmissionPolicy == policy) return;
    mTransmissionPolicy = policy;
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
    desc.setMaxPayloadSize(80);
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
    defines.add("HRENDER_GAME_RECEIVERS", mGameReceiverMetadata ? "1" : "0");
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
    if (!mpProgram || is_set(mpScene->getUpdates(), IScene::UpdateFlags::RecompileNeeded)) createProgram();
    auto var = mpVars->getRootVar();
    mpScene->bindShaderData(var["gScene"]);
    for (const char* name : {"gVBuffer", "gViewWorld", "gThp", "gEmissive", "gPosW", "gNormalWRoughnessMaterialID",
                             "gDiffuseRadianceHitDist", "SVGF_NormalW", "SVGF_NormalFwidth", "gLinDepth", "gMVec", "gPathInfo"})
    {
        auto texture = mpResources->getTexture(name);
        mpResources->clearTexture(context, texture, float4(0.f));
        var[name] = texture;
    }
    auto depth = mpResources->getTexture("gDiffuseDepth");
    if (!mAdaptiveSSPM || updateAtlas) mpResources->clearTexture(context, depth, float4(0.f, 0.f, 0.f, 1.f));
    var["gDiffuseDepth"] = depth;
    for (const char* name : {"sspmReceiverPosition", "sspmReceiverNormalArea", "sspmReceiverSurface"})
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
    cb["gMaxPathLength"] = mMaxPathLength;
    cb["gRoughnessCutoff"] = 0.5f;
    cb["gHistoryValid"] = mpResources->getFrameState().historyValid ? 1u : 0u;
    cb["gAdaptiveSSPM"] = mAdaptiveSSPM ? 1u : 0u;
    cb["gUpdateReceiverAtlas"] = updateAtlas ? 1u : 0u;
    if (mGameReceiverMetadata)
    {
        const auto p = mpScene->getCamera()->getProjMatrix();
        cb["gGamePixelScale"] = float2(2.f/(std::abs(p[0][0])*screenSize.x), 2.f/(std::abs(p[1][1])*screenSize.y));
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
