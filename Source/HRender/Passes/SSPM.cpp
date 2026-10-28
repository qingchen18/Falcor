#include "SSPM.h"
#include "Scene/Lights/LightCollection.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

using namespace Falcor;
namespace hrender
{
namespace
{
constexpr uint32_t kDispatchHeight = 512;
constexpr uint32_t kLightBlockSize = 16;
constexpr uint32_t kCounterCount = 8;
constexpr char kShaderRoot[] = "HRender/Shaders/SSPM/";
}

SSPM::SSPM() : SSPM(Settings{}) {}
SSPM::SSPM(const Settings& settings) : RenderPass("SSPM") { setSettings(settings); }

void SSPM::setSettings(const Settings& settings)
{
    if (settings.photonCount == 0 || settings.photonCount > 16000000u || settings.maxBounces == 0 || settings.maxBounces > 64u || settings.samplingMode > 2u)
        throw std::invalid_argument("SSPM requires 1..16M photons, 1..64 bounces and sampling mode 0..2.");
    if (!(settings.rejectionProbability > 0.f && settings.rejectionProbability <= 1.f) ||
        !(settings.globalRadius > 0.f) || !(settings.causticRadius > 0.f) || !(settings.depthTolerance > 0.f) ||
        !(settings.emissiveScale >= 0.f) || !(settings.roughnessCutoff >= 0.f && settings.roughnessCutoff <= 1.f) ||
        !(settings.bilateralSigma > 0.f) || !(settings.bilateralRangeSigma > 0.f))
        throw std::invalid_argument("SSPM scalar settings are outside their valid ranges.");
    for (float value : {settings.rejectionProbability, settings.roughnessCutoff, settings.depthTolerance, settings.emissiveScale,
                       settings.globalRadius, settings.causticRadius, settings.bilateralSigma, settings.bilateralRangeSigma})
        if (!std::isfinite(value)) throw std::invalid_argument("SSPM settings must be finite.");
    mSettings = settings;
    if (mSettings.gameMode)
    {
        mSettings.regenerateEveryFrame = true;
        mSettings.useBilateralFilter = false;
    }
    mLightsDirty = true;
    refresh();
}

bool SSPM::initialize(RenderContext* context, const ResourceManager::SharedPtr& resources)
{
    if (!RenderPass::initialize(context, resources)) return false;
    mpSampleGenerator = SampleGenerator::create(resources->getDevice(), SAMPLE_GENERATOR_UNIFORM);
    mpCounters = resources->createStructuredBuffer(sizeof(uint32_t), kCounterCount);
    context->clearUAV(mpCounters->getUAV().get(), uint4(0));
    Sampler::Desc sampler;
    sampler.setFilterMode(TextureFilteringMode::Linear, TextureFilteringMode::Linear, TextureFilteringMode::Point);
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = TextureAddressingMode::Clamp;
    mpSampler = resources->getDevice()->createSampler(sampler);
    mpResolve = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "ResolveFlux.cs.slang");
    mpSplat = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "Splat.cs.slang");
    mpPost = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "PostProcess.cs.slang");
    mpBilateral = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "Bilateral.cs.slang");
    if (mSettings.gameMode)
        mpGameCompose = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "GameCompose.cs.slang");
    createScreenBuffer();
    return true;
}

void SSPM::setScene(const ref<Scene>& scene)
{
    RenderPass::setScene(scene);
    mProgramsDirty = true;
    mLightsDirty = true;
    mpGenerateProgram.reset();
    mpGenerateVars.reset();
    const auto generatedFrames = mStatistics.generatedFrames;
    mStatistics = {};
    mStatistics.generatedFrames = generatedFrames;
}

void SSPM::refresh()
{
    RenderPass::refresh();
    mGeneratePending = true;
    mStatistics.frameSinceReset = 0;
}

void SSPM::resize(uint32_t width, uint32_t height)
{
    if (width && height && mpResources) createScreenBuffer();
    refresh();
}

void SSPM::createScreenBuffer()
{
    const auto size = mpResources->getScreenSize();
    if (size.x == 0 || size.y == 0) return;
    const size_t bytes = size_t(size.x) * size.y * 3u * sizeof(uint32_t);
    if (bytes > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("SSPM screen accumulation exceeds byte-addressable range.");
    mpFluxBits = mpResources->createBuffer(bytes);
    mpFluxBits->setName("SSPM.ScreenFloatCAS");
}

void SSPM::createPrograms()
{
    ProgramDesc desc;
    desc.addShaderModules(mpScene->getShaderModules());
    desc.addShaderLibrary(std::string(kShaderRoot) + "Generate.rt.slang");
    desc.addTypeConformances(mpScene->getTypeConformances());
    desc.setMaxPayloadSize(96);
    desc.setMaxAttributeSize(mpScene->getRaytracingMaxAttributeSize());
    desc.setMaxTraceRecursionDepth(1);
    auto sbt = RtBindingTable::create(1, 1, mpScene->getGeometryCount());
    sbt->setRayGen(desc.addRayGen("rayGen"));
    sbt->setMiss(0, desc.addMiss("miss"));
    if (mpScene->hasGeometryType(Scene::GeometryType::TriangleMesh))
        sbt->setHitGroup(0, mpScene->getGeometryIDs(Scene::GeometryType::TriangleMesh), desc.addHitGroup("closestHit", "anyHit"));
    auto defines = mpScene->getSceneDefines();
    defines.add(mpSampleGenerator->getDefines());
    mpGenerateProgram = Program::create(mpResources->getDevice(), desc, defines);
    mpGenerateVars = RtProgramVars::create(mpResources->getDevice(), mpGenerateProgram, sbt);
    mpSampleGenerator->bindShaderData(mpGenerateVars->getRootVar());
    mProgramsDirty = false;
}

void SSPM::createLightSamples(RenderContext* context)
{
    const auto& allActive = mpScene->getActiveAnalyticLights();
    std::vector<uint32_t> analyticIds;
    if (mpScene->useAnalyticLights())
        for (uint32_t i = 0; i < allActive.size(); ++i)
            if (allActive[i]->getType() == LightType::Point && allActive[i]->getPower() > 0.f) analyticIds.push_back(i);

    const auto lightCollection = mpScene->getLightCollection(context);
    const auto& triangles = lightCollection->getMeshLightTriangles(context);
    std::vector<uint32_t> triangleIds;
    std::set<uint32_t> meshIds;
    double totalFlux = 0.0;
    if (mpScene->useEmissiveLights())
        for (uint32_t i = 0; i < triangles.size(); ++i)
            if (triangles[i].flux > 0.f && std::isfinite(triangles[i].flux))
            {
                triangleIds.push_back(i);
                meshIds.insert(triangles[i].lightIdx);
                totalFlux += triangles[i].flux;
            }

    uint32_t analyticCount = 0;
    const auto sourceCount = analyticIds.size() + meshIds.size();
    if (!analyticIds.empty())
    {
        const auto provisional = static_cast<uint32_t>(double(mSettings.photonCount) * analyticIds.size() / sourceCount);
        const auto lightCount = static_cast<uint32_t>(analyticIds.size());
        analyticCount = std::max(lightCount, ((provisional + lightCount - 1) / lightCount) * lightCount);
    }
    const uint32_t emissiveBudget = triangleIds.empty() ? 0u : (mSettings.photonCount > analyticCount ? mSettings.photonCount - analyticCount : 0u);
    std::vector<uint32_t> photonsPerTriangle(std::max<size_t>(1, triangles.size()), 0);
    uint32_t emissiveCount = 0;
    if (totalFlux > 0.0 && emissiveBudget)
        for (const auto id : triangleIds)
        {
            const auto count = std::max(1u, static_cast<uint32_t>(std::ceil(double(emissiveBudget) * triangles[id].flux / totalFlux)));
            photonsPerTriangle[id] = count;
            emissiveCount += count;
        }
    const uint32_t allocated = analyticCount + emissiveCount;
    uint32_t height = kDispatchHeight;
    const auto dispatchWidth = [allocated](uint32_t rows)
    {
        const uint32_t base = std::max(16u, allocated / rows + 1u);
        return ((base + kLightBlockSize - 1u) / kLightBlockSize + 1u) * kLightBlockSize;
    };
    while (dispatchWidth(height) > 16384u && height < 16384u) height *= 2u;
    const uint32_t width = dispatchWidth(height);
    if (width > 16384u) throw std::invalid_argument("SSPM light dispatch exceeds 2D texture limits.");
    mDispatch = {width, height};
    std::vector<int32_t> samples(size_t(width) * height, 0);
    const auto writeSample = [&](uint32_t logicalIndex, int32_t value)
    {
        const uint32_t block = logicalIndex / 256u;
        const uint32_t within = logicalIndex % 256u;
        const uint32_t x = (block * 16u) % width + within % 16u;
        const uint32_t y = (block * 16u / width) * 16u + within / 16u;
        if (y >= height) throw std::out_of_range("SSPM light dispatch allocation overflow.");
        samples[size_t(y) * width + x] = value;
    };
    const auto perAnalytic = analyticIds.empty() ? 0u : analyticCount / static_cast<uint32_t>(analyticIds.size());
    uint32_t cursor = 0;
    for (const auto id : analyticIds)
        for (uint32_t i = 0; i < perAnalytic; ++i) writeSample(cursor++, -static_cast<int32_t>(id + 1u));
    if (analyticCount && emissiveCount) cursor = ((cursor + 255u) / 256u) * 256u;
    for (const auto id : triangleIds)
        for (uint32_t i = 0; i < photonsPerTriangle[id]; ++i) writeSample(cursor++, static_cast<int32_t>(id + 1u));
    mpLightSamples = mpResources->getDevice()->createTexture2D(width, height, ResourceFormat::R32Int, 1, 1, samples.data());
    mpPhotonsPerTriangle = mpResources->createStructuredBuffer(sizeof(uint32_t), static_cast<uint32_t>(photonsPerTriangle.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, photonsPerTriangle.data());
    // Match the legacy padded-dispatch normalization for analytic emitters.
    mAnalyticInversePdf = analyticCount ? float(allocated) * float(analyticIds.size()) / float(analyticCount) : 0.f;
    mStatistics.allocatedPhotons = allocated;
    mStatistics.dispatchedPhotons = width * height;
    mStatistics.analyticPhotons = analyticCount;
    mStatistics.emissivePhotons = emissiveCount;
    mStatistics.activeAnalyticLights = static_cast<uint32_t>(analyticIds.size());
    mStatistics.activeEmissiveTriangles = static_cast<uint32_t>(triangleIds.size());
    mLightsDirty = false;
}

void SSPM::generatePhotons(RenderContext* context)
{
    context->clearUAV(mpFluxBits->getUAV().get(), uint4(0));
    context->clearUAV(mpCounters->getUAV().get(), uint4(0));
    auto var = mpGenerateVars->getRootVar();
    auto cb = var["PerFrame"];
    cb["screenDim"] = mpResources->getScreenSize();
    cb["viewProjMat"] = mpResources->getFrameState().viewProjection;
    cb["gFrameCount"] = uint32_t(mStatistics.frameSinceReset);
    cb["gRandomSeed"] = mSettings.randomSeed;
    cb["gMaxRecursion"] = mSettings.maxBounces;
    cb["gSamplingMode"] = mSettings.samplingMode;
    cb["gGlobalRejection"] = mSettings.rejectionProbability;
    cb["gEmissiveScale"] = mSettings.emissiveScale;
    cb["gSpecRoughCutoff"] = mSettings.roughnessCutoff;
    cb["gAnalyticInvPdf"] = mAnalyticInversePdf;
    cb["gDepthTolerance"] = mSettings.depthTolerance;
    cb["gEnableGlobal"] = mSettings.enableGlobal;
    cb["gEnableCaustic"] = mSettings.enableCaustic;
    var["gLightSample"] = mpLightSamples;
    var["gNumPhotonsPerEmissive"] = mpPhotonsPerTriangle;
    var["gFluxBits"] = mpFluxBits;
    var["gCounters"] = mpCounters;
    var["gDiffuseDepth"] = mpResources->getTexture("gDiffuseDepth");
    if (mStatistics.allocatedPhotons) mpScene->raytrace(context, mpGenerateProgram.get(), mpGenerateVars, uint3(mDispatch, 1));
    context->uavBarrier(mpFluxBits.get());
    context->uavBarrier(mpCounters.get());
    resolveFlux(context);
    ++mStatistics.generatedFrames;
    mStatistics.gpuCountersRead = false;
    mGeneratePending = false;
}

void SSPM::resolveFlux(RenderContext* context)
{
    auto var = mpResolve->getRootVar();
    var["PerFrame"]["screenDim"] = mpResources->getScreenSize();
    var["gFluxBits"] = mpFluxBits;
    var["gPhotonRadiance"] = mpResources->getTexture("gPhotonRadiance");
    mpResolve->execute(context, uint3(mpResources->getScreenSize(), 1));
    context->uavBarrier(mpResources->getTexture("gPhotonRadiance").get());
}

void SSPM::splatPhotons(RenderContext* context)
{
    auto var = mpSplat->getRootVar();
    var["PerFrame"]["screenDim"] = mpResources->getScreenSize();
    var["gPosW"] = mpResources->getTexture("gPosW");
    var["gPhotonRadiance"] = mpResources->getTexture("gPhotonRadiance");
    var["gPhotonRadianceFinal"] = mpResources->getTexture("gPhotonRadianceFinal");
    mpSplat->execute(context, uint3(mpResources->getScreenSize(), 1));
    context->uavBarrier(mpResources->getTexture("gPhotonRadianceFinal").get());
}

void SSPM::postProcess(RenderContext* context)
{
    auto var = mpPost->getRootVar();
    var["PerFrame"]["screenDim"] = mpResources->getScreenSize();
    var["PerFrame"]["viewProjMat"] = mpResources->getFrameState().viewProjection;
    var["PerFrame"]["wGlobal"] = 1.f / (3.14159265358979323846f * mSettings.globalRadius * mSettings.globalRadius);
    var["gPosW"] = mpResources->getTexture("gPosW");
    var["gThp"] = mpResources->getTexture("gThp");
    var["gDiffuseRadianceHitDist"] = mpResources->getTexture("gDiffuseRadianceHitDist");
    var["gEmissive"] = mpResources->getTexture("gEmissive");
    var["gPhotonRadianceFinal"] = mpResources->getTexture("gPhotonRadianceFinal");
    var["gSpecularRadianceHitDist"] = mpResources->getTexture("gSpecularRadianceHitDist");
    var["gPhotonImage"] = mpResources->getTexture("gPhotonImage");
    var["gSampler"] = mpSampler;
    mpPost->execute(context, uint3(mpResources->getScreenSize(), 1));
    context->uavBarrier(mpResources->getTexture("gSpecularRadianceHitDist").get());
    context->uavBarrier(mpResources->getTexture("gPhotonImage").get());
    if (mSettings.useBilateralFilter)
    {
        auto filter = mpBilateral->getRootVar();
        filter["PerFrame"]["screenDim"] = mpResources->getScreenSize();
        filter["PerFrame"]["sigma"] = mSettings.bilateralSigma;
        filter["PerFrame"]["rangeSigma"] = mSettings.bilateralRangeSigma;
        filter["gInput"] = mpResources->getTexture("gPhotonImage");
        filter["gFilteredImage"] = mpResources->getTexture("gFilteredImage");
        mpBilateral->execute(context, uint3(mpResources->getScreenSize(), 1));
        context->uavBarrier(mpResources->getTexture("gFilteredImage").get());
    }
}

void SSPM::notifySceneUpdates(IScene::UpdateFlags updates)
{
    if (!mSettings.gameMode) return;
    const auto lightUpdates = IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightIntensityChanged | IScene::UpdateFlags::LightPropertiesChanged |
        IScene::UpdateFlags::LightCollectionChanged | IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::EmissiveMaterialsChanged | IScene::UpdateFlags::RenderSettingsChanged;
    if (is_set(updates, lightUpdates)) { mLightsDirty = true; refresh(); }
}

void SSPM::execute(RenderContext* context)
{
    if (!mpScene || !mpResources->getWidth() || !mpResources->getHeight()) return;
    const auto updates = mpScene->getUpdates();
    if (is_set(updates, IScene::UpdateFlags::RecompileNeeded)) mProgramsDirty = true;
    const auto lightUpdates = IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightIntensityChanged | IScene::UpdateFlags::LightPropertiesChanged |
        IScene::UpdateFlags::LightCollectionChanged | IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::EmissiveMaterialsChanged | IScene::UpdateFlags::RenderSettingsChanged;
    if (is_set(updates, lightUpdates)) { mLightsDirty = true; refresh(); }
    const auto imageUpdates = IScene::UpdateFlags::CameraMoved | IScene::UpdateFlags::CameraSwitched |
        IScene::UpdateFlags::MaterialsChanged | IScene::UpdateFlags::GeometryMoved | IScene::UpdateFlags::MeshesChanged;
    if (is_set(updates, imageUpdates) || !mpResources->getFrameState().historyValid) refresh();
    if (mProgramsDirty) { createPrograms(); refresh(); }
    if (mLightsDirty) createLightSamples(context);
    if (mGeneratePending || mSettings.regenerateEveryFrame) generatePhotons(context);
    splatPhotons(context);
    postProcess(context);
    if (mpGameCompose)
    {
        auto var = mpGameCompose->getRootVar();
        var["PerFrame"]["weightedCamera"] = uint32_t(mSettings.weightedCamera);
        for (const char* name : {"gSpecularRadianceHitDist", "gDiffuseRadianceHitDist", "gPosW", "gLinDepth", "gThp", "gEmissive", "finalOutput"})
            var[name] = mpResources->getTexture(name);
        mpGameCompose->execute(context, uint3(mpResources->getScreenSize(), 1));
        context->uavBarrier(mpResources->getTexture("finalOutput").get());
    }
    ++mStatistics.frameSinceReset;
    acknowledgeRefresh();
}

void SSPM::readbackStats(RenderContext* context)
{
    if (!mpCounters) return;
    const auto values = context->readBuffer<uint32_t>(mpCounters.get());
    if (values.size() != kCounterCount) throw std::runtime_error("Invalid SSPM statistics buffer.");
    mStatistics.launchedPhotons = values[0];
    mStatistics.eligiblePhotons = values[1];
    mStatistics.causticHits = values[2];
    mStatistics.globalHits = values[3];
    mStatistics.screenDeposits = values[4];
    mStatistics.invalidProjection = values[5];
    mStatistics.invalidSample = values[6];
    mStatistics.depthRejected = values[7];
    mStatistics.gpuCountersRead = true;
}

void SSPM::renderUI(Gui::Widgets& widget)
{
    auto settings = mSettings;
    bool changed = widget.checkbox("Global photons", settings.enableGlobal);
    changed |= widget.checkbox("Caustic photons", settings.enableCaustic);
    changed |= widget.var("Photon count", settings.photonCount, 1u, 16000000u, 10000u);
    changed |= widget.var("Max bounces", settings.maxBounces, 1u, 64u);
    if (!settings.gameMode)
    {
        changed |= widget.checkbox("Regenerate every frame", settings.regenerateEveryFrame);
        changed |= widget.checkbox("Bilateral filter", settings.useBilateralFilter);
    }
    else widget.text("Fresh photons every frame; no image denoising");
    if (changed) setSettings(settings);
    if (widget.button("Regenerate photons")) refresh();
}
} // namespace hrender
