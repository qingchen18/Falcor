#include "AdaptiveSSPM.h"
#include "Scene/Lights/LightCollection.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

using namespace Falcor;
namespace hrender
{
namespace
{
constexpr uint32_t kCounterCount = 10;
constexpr char kShaderRoot[] = "HRender/Shaders/SSPMAdaptive/";

struct Emitter
{
    int32_t source;
    double power;
    uint32_t quota = 1;
    double remainder = 0.;
};
}

AdaptiveSSPM::AdaptiveSSPM() : AdaptiveSSPM(Settings{}) {}
AdaptiveSSPM::AdaptiveSSPM(const Settings& settings) : RenderPass("AdaptiveSSPM") { setSettings(settings); }

void AdaptiveSSPM::setSettings(const Settings& settings)
{
    if (!settings.photonCount || settings.photonCount > 16000000 || !settings.maxBounces || settings.maxBounces > 64 ||
        settings.maxRadius > 7 || settings.minRadius > settings.maxRadius || !settings.targetPhotons ||
        !std::isfinite(settings.normalThreshold) || settings.normalThreshold < -1.f || settings.normalThreshold > 1.f ||
        !std::isfinite(settings.planeTolerance) || settings.planeTolerance <= 0.f ||
        !std::isfinite(settings.emissiveScale) || settings.emissiveScale < 0.f ||
        !std::isfinite(settings.roughnessCutoff) || settings.roughnessCutoff < 0.f || settings.roughnessCutoff > 1.f)
        throw std::invalid_argument("AdaptiveSSPM settings are outside their finite valid ranges.");
    mSettings = settings;
    mLightsDirty = true;
    refresh();
}

bool AdaptiveSSPM::initialize(RenderContext* context, const ResourceManager::SharedPtr& resources)
{
    if (!RenderPass::initialize(context, resources)) return false;
    for (const char* name : {"sspmCausticFlux", "sspmGlobalFlux", "sspmIrradiance", "finalOutput"})
        resources->requestTextureResource(name, ResourceFormat::RGBA32Float);
    resources->initializeResources();
    mpSampleGenerator = SampleGenerator::create(resources->getDevice(), SAMPLE_GENERATOR_UNIFORM);
    mpCounters = resources->createStructuredBuffer(sizeof(uint32_t), kCounterCount);
    context->clearUAV(mpCounters->getUAV().get(), uint4(0));
    mpResolve = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "Resolve.cs.slang");
    mpSurface = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "SurfaceEstimate.cs.slang");
    mpCompose = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "Compose.cs.slang");
    for (auto& timer : mTimers) timer = GpuTimer::create(resources->getDevice());
    createScreenBuffers();
    return true;
}

void AdaptiveSSPM::createScreenBuffers()
{
    const auto size = mpResources->getScreenSize();
    if (!size.x || !size.y) return;
    const size_t bytes = size_t(size.x) * size.y * 16u;
    if (bytes > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("AdaptiveSSPM screen byte-address range exceeded.");
    mpCausticBits = mpResources->createBuffer(bytes);
    mpGlobalBits = mpResources->createBuffer(bytes);
    mpCausticBits->setName("AdaptiveSSPM.CausticPowerCount");
    mpGlobalBits->setName("AdaptiveSSPM.GlobalPowerCount");
}

void AdaptiveSSPM::setScene(const ref<Scene>& scene)
{
    RenderPass::setScene(scene);
    mProgramsDirty = true;
    mLightsDirty = true;
    mpGenerateProgram.reset();
    mpGenerateVars.reset();
    const auto generations = mStatistics.generatedFrames;
    const auto kernels = mStatistics.kernelExecutions;
    mStatistics = {};
    mStatistics.generatedFrames = generations;
    mStatistics.kernelExecutions = kernels;
}

void AdaptiveSSPM::refresh()
{
    RenderPass::refresh();
    mGeneratePending = true;
    mStatistics.frameSinceReset = 0;
    mStatistics.cachedKernel = false;
}

void AdaptiveSSPM::resize(uint32_t width, uint32_t height)
{
    if (width && height && mpResources) createScreenBuffers();
    refresh();
}

void AdaptiveSSPM::createPrograms()
{
    ProgramDesc desc;
    desc.addShaderModules(mpScene->getShaderModules());
    desc.addShaderLibrary(std::string(kShaderRoot) + "Generate.rt.slang");
    desc.addTypeConformances(mpScene->getTypeConformances());
    desc.setMaxPayloadSize(96);
    desc.setMaxAttributeSize(mpScene->getRaytracingMaxAttributeSize());
    desc.setMaxTraceRecursionDepth(1);
    auto table = RtBindingTable::create(1, 1, mpScene->getGeometryCount());
    table->setRayGen(desc.addRayGen("rayGen"));
    table->setMiss(0, desc.addMiss("miss"));
    if (mpScene->hasGeometryType(Scene::GeometryType::TriangleMesh))
        table->setHitGroup(0, mpScene->getGeometryIDs(Scene::GeometryType::TriangleMesh), desc.addHitGroup("closestHit", "anyHit"));
    auto defines = mpScene->getSceneDefines();
    defines.add(mpSampleGenerator->getDefines());
    mpGenerateProgram = Program::create(mpResources->getDevice(), desc, defines);
    mpGenerateVars = RtProgramVars::create(mpResources->getDevice(), mpGenerateProgram, table);
    mpSampleGenerator->bindShaderData(mpGenerateVars->getRootVar());
    mProgramsDirty = false;
}

void AdaptiveSSPM::createLightSamples(RenderContext* context)
{
    std::vector<Emitter> emitters;
    const auto& lights = mpScene->getActiveAnalyticLights();
    std::vector<uint32_t> analyticQuotas(std::max<size_t>(1, lights.size()), 0u);
    uint32_t analyticSources = 0;
    if (mpScene->useAnalyticLights())
        for (uint32_t i = 0; i < lights.size(); ++i)
            if (lights[i]->getType() == LightType::Point && std::isfinite(lights[i]->getPower()) && lights[i]->getPower() > 0.f)
            {
                emitters.push_back({-int32_t(i + 1), double(lights[i]->getPower())});
                ++analyticSources;
            }
    const auto collection = mpScene->getLightCollection(context);
    const auto& triangles = collection->getMeshLightTriangles(context);
    std::vector<uint32_t> emissiveQuotas(std::max<size_t>(1, triangles.size()), 0u);
    if (mpScene->useEmissiveLights() && mSettings.emissiveScale > 0.f)
        for (uint32_t i = 0; i < triangles.size(); ++i)
            if (std::isfinite(triangles[i].flux) && triangles[i].flux > 0.f)
                emitters.push_back({int32_t(i + 1), double(triangles[i].flux) * mSettings.emissiveScale});

    // Deterministic stratified allocation: every active source gets at least one
    // sample, then largest remainders divide the remaining budget exactly.
    // If a tiny user budget is below the source count, the reported actual quota
    // is raised to that count rather than silently dropping an emitter.
    const uint32_t allocated = emitters.empty() ? 0u : std::max(mSettings.photonCount, uint32_t(emitters.size()));
    if (allocated > 16000000u) throw std::invalid_argument("AdaptiveSSPM has more than 16M active emitters.");
    const uint32_t remainderBudget = allocated - uint32_t(emitters.size());
    double totalPower = 0.;
    for (const auto& emitter : emitters) totalPower += emitter.power;
    uint32_t assigned = uint32_t(emitters.size());
    for (auto& emitter : emitters)
    {
        const double exact = remainderBudget * (emitter.power / totalPower);
        const uint32_t integer = uint32_t(std::floor(exact));
        emitter.quota += integer;
        emitter.remainder = exact - integer;
        assigned += integer;
    }
    std::vector<size_t> order(emitters.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return emitters[a].remainder > emitters[b].remainder; });
    for (uint32_t i = 0; assigned < allocated; ++i, ++assigned) ++emitters[order[i % order.size()]].quota;

    const uint32_t width = std::min(4096u, std::max(1u, allocated));
    const uint32_t height = std::max(1u, (allocated + width - 1u) / width);
    mDispatch = {width, height};
    std::vector<int32_t> samples(size_t(width) * height, 0);
    uint32_t cursor = 0, analyticCount = 0;
    for (const auto& emitter : emitters)
    {
        std::fill_n(samples.begin() + cursor, emitter.quota, emitter.source);
        cursor += emitter.quota;
        if (emitter.source < 0)
        {
            analyticQuotas[size_t(-emitter.source - 1)] = emitter.quota;
            analyticCount += emitter.quota;
        }
        else emissiveQuotas[size_t(emitter.source - 1)] = emitter.quota;
    }
    mpLightSamples = mpResources->getDevice()->createTexture2D(width, height, ResourceFormat::R32Int, 1, 1, samples.data());
    mpAnalyticQuotas = mpResources->createStructuredBuffer(sizeof(uint32_t), uint32_t(analyticQuotas.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, analyticQuotas.data());
    mpEmissiveQuotas = mpResources->createStructuredBuffer(sizeof(uint32_t), uint32_t(emissiveQuotas.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, emissiveQuotas.data());
    mStatistics.allocatedPhotons = allocated;
    mStatistics.dispatchedPhotons = width * height;
    mStatistics.analyticPhotons = analyticCount;
    mStatistics.emissivePhotons = allocated - analyticCount;
    mStatistics.activeAnalyticLights = analyticSources;
    mStatistics.activeEmissiveTriangles = uint32_t(emitters.size()) - analyticSources;
    mLightsDirty = false;
}

void AdaptiveSSPM::generate(RenderContext* context)
{
    mTimers[0]->begin();
    context->clearUAV(mpCausticBits->getUAV().get(), uint4(0));
    context->clearUAV(mpGlobalBits->getUAV().get(), uint4(0));
    context->clearUAV(mpCounters->getUAV().get(), uint4(0));
    auto var = mpGenerateVars->getRootVar();
    auto cb = var["GenerateCB"];
    cb["screenDim"] = mpResources->getScreenSize();
    cb["viewProjMat"] = mpResources->getFrameState().viewProjection;
    cb["gFrameCount"] = mSettings.regenerateEveryFrame ? uint32_t(mStatistics.generatedFrames) : 0u;
    cb["gRandomSeed"] = mSettings.randomSeed;
    cb["gMaxBounces"] = mSettings.maxBounces;
    cb["gNormalThreshold"] = mSettings.normalThreshold;
    cb["gPlaneTolerance"] = mSettings.planeTolerance;
    cb["gEmissiveScale"] = mSettings.emissiveScale;
    cb["gEnableGlobal"] = mSettings.enableGlobal;
    cb["gEnableCaustic"] = mSettings.enableCaustic;
    var["gLightSample"] = mpLightSamples;
    var["gAnalyticQuotas"] = mpAnalyticQuotas;
    var["gEmissiveQuotas"] = mpEmissiveQuotas;
    var["gCausticBits"] = mpCausticBits;
    var["gGlobalBits"] = mpGlobalBits;
    var["gCounters"] = mpCounters;
    var["gReceiverPosition"] = mpResources->getTexture("sspmReceiverPosition");
    var["gReceiverNormalArea"] = mpResources->getTexture("sspmReceiverNormalArea");
    var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    if (mStatistics.allocatedPhotons) mpScene->raytrace(context, mpGenerateProgram.get(), mpGenerateVars, uint3(mDispatch, 1));
    context->uavBarrier(mpCausticBits.get());
    context->uavBarrier(mpGlobalBits.get());
    context->uavBarrier(mpCounters.get());
    mTimers[0]->end();
    mTimers[0]->resolve();
    mTimerPending[0] = true;
    ++mStatistics.generatedFrames;
    mStatistics.gpuCountersRead = false;
}

void AdaptiveSSPM::resolve(RenderContext* context)
{
    mTimers[1]->begin();
    auto var = mpResolve->getRootVar();
    var["ResolveCB"]["screenDim"] = mpResources->getScreenSize();
    var["gCausticBits"] = mpCausticBits;
    var["gGlobalBits"] = mpGlobalBits;
    var["gCausticFlux"] = mpResources->getTexture("sspmCausticFlux");
    var["gGlobalFlux"] = mpResources->getTexture("sspmGlobalFlux");
    mpResolve->execute(context, uint3(mpResources->getScreenSize(), 1));
    context->uavBarrier(mpResources->getTexture("sspmCausticFlux").get());
    context->uavBarrier(mpResources->getTexture("sspmGlobalFlux").get());
    mTimers[1]->end();
    mTimers[1]->resolve();
    mTimerPending[1] = true;
}

void AdaptiveSSPM::reconstruct(RenderContext* context)
{
    mTimers[2]->begin();
    auto var = mpSurface->getRootVar();
    auto cb = var["SurfaceCB"];
    cb["screenDim"] = mpResources->getScreenSize();
    cb["minRadius"] = mSettings.minRadius;
    cb["maxRadius"] = mSettings.maxRadius;
    cb["targetPhotons"] = mSettings.targetPhotons;
    cb["normalThreshold"] = mSettings.normalThreshold;
    cb["planeTolerance"] = mSettings.planeTolerance;
    var["gReceiverPosition"] = mpResources->getTexture("sspmReceiverPosition");
    var["gReceiverNormalArea"] = mpResources->getTexture("sspmReceiverNormalArea");
    var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    var["gCausticFlux"] = mpResources->getTexture("sspmCausticFlux");
    var["gGlobalFlux"] = mpResources->getTexture("sspmGlobalFlux");
    var["gIrradiance"] = mpResources->getTexture("sspmIrradiance");
    mpSurface->execute(context, uint3(mpResources->getScreenSize(), 1));
    context->uavBarrier(mpResources->getTexture("sspmIrradiance").get());
    mTimers[2]->end();
    mTimers[2]->resolve();
    mTimerPending[2] = true;
    ++mStatistics.kernelExecutions;
}

void AdaptiveSSPM::compose(RenderContext* context)
{
    mTimers[3]->begin();
    auto var = mpCompose->getRootVar();
    auto cb = var["ComposeCB"];
    cb["screenDim"] = mpResources->getScreenSize();
    cb["viewProjMat"] = mpResources->getFrameState().viewProjection;
    cb["normalThreshold"] = mSettings.normalThreshold;
    cb["planeTolerance"] = mSettings.planeTolerance;
    for (const char* name : {"gPosW", "gThp", "gEmissive", "gDiffuseRadianceHitDist", "gPathInfo", "sspmTerminalSurface", "sspmTerminalNormal"})
        var[name] = mpResources->getTexture(name);
    var["gReceiverPosition"] = mpResources->getTexture("sspmReceiverPosition");
    var["gReceiverNormalArea"] = mpResources->getTexture("sspmReceiverNormalArea");
    var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    var["gIrradiance"] = mpResources->getTexture("sspmIrradiance");
    var["gOutput"] = mpResources->getTexture("finalOutput");
    mpCompose->execute(context, uint3(mpResources->getScreenSize(), 1));
    context->uavBarrier(mpResources->getTexture("finalOutput").get());
    mTimers[3]->end();
    mTimers[3]->resolve();
    mTimerPending[3] = true;
}

void AdaptiveSSPM::execute(RenderContext* context)
{
    if (!mpScene || !mpResources->getWidth() || !mpResources->getHeight()) return;
    const auto updates = mpScene->getUpdates();
    if (is_set(updates, IScene::UpdateFlags::RecompileNeeded)) mProgramsDirty = true;
    const auto lightUpdates = IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightIntensityChanged |
        IScene::UpdateFlags::LightPropertiesChanged | IScene::UpdateFlags::LightCollectionChanged |
        IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::EmissiveMaterialsChanged | IScene::UpdateFlags::RenderSettingsChanged;
    if (is_set(updates, lightUpdates)) { mLightsDirty = true; refresh(); }
    const auto imageUpdates = IScene::UpdateFlags::CameraMoved | IScene::UpdateFlags::CameraSwitched |
        IScene::UpdateFlags::MaterialsChanged |
        IScene::UpdateFlags::GeometryMoved | IScene::UpdateFlags::MeshesChanged |
        IScene::UpdateFlags::GeometryChanged | IScene::UpdateFlags::SceneGraphChanged | IScene::UpdateFlags::DisplacementChanged;
    if (is_set(updates, imageUpdates) || !mpResources->getFrameState().historyValid) refresh();
    if (mProgramsDirty) { createPrograms(); refresh(); }
    if (mLightsDirty) createLightSamples(context);
    mStatistics.cachedKernel = !mGeneratePending && !mSettings.regenerateEveryFrame;
    if (!mStatistics.cachedKernel)
    {
        generate(context);
        resolve(context);
        reconstruct(context);
        mGeneratePending = false;
    }
    compose(context);
    ++mStatistics.frameSinceReset;
    acknowledgeRefresh();
}

void AdaptiveSSPM::readbackStats(RenderContext* context)
{
    if (!mpCounters) return;
    context->submit(true);
    const auto values = context->readBuffer<uint32_t>(mpCounters.get());
    if (values.size() != kCounterCount) throw std::runtime_error("Invalid AdaptiveSSPM statistics buffer.");
    mStatistics.launchedPhotons = values[0];
    mStatistics.eligiblePhotons = values[1];
    mStatistics.causticHits = values[2];
    mStatistics.globalHits = values[3];
    mStatistics.screenDeposits = values[4];
    mStatistics.invalidProjection = values[5];
    mStatistics.invalidSample = values[6];
    mStatistics.geometryRejected = values[7];
    mStatistics.zeroPowerPhotons = values[8];
    mStatistics.depositsBeforeTermination = values[9];
    mStatistics.gpuCountersRead = true;
    std::array<double*, 4> outputs = {&mStatistics.generationMs, &mStatistics.resolveMs, &mStatistics.kernelMs, &mStatistics.composeMs};
    for (size_t i = 0; i < mTimers.size(); ++i)
        if (mTimerPending[i]) { *outputs[i] = mTimers[i]->getElapsedTime(); mTimerPending[i] = false; }
    mStatistics.timingsValid = true;
}

void AdaptiveSSPM::renderUI(Gui::Widgets& widget)
{
    auto settings = mSettings;
    bool changed = widget.checkbox("Global photons", settings.enableGlobal);
    changed |= widget.checkbox("Caustic photons", settings.enableCaustic);
    changed |= widget.var("Photon count", settings.photonCount, 1u, 16000000u, 10000u);
    changed |= widget.var("Max bounces", settings.maxBounces, 1u, 64u);
    changed |= widget.var("Minimum kernel radius", settings.minRadius, 0u, settings.maxRadius);
    changed |= widget.var("Maximum kernel radius", settings.maxRadius, settings.minRadius, 7u);
    changed |= widget.var("Target photon count", settings.targetPhotons, 1u, 4096u);
    changed |= widget.var("Normal threshold", settings.normalThreshold, 0.f, 1.f, .01f);
    changed |= widget.var("Plane tolerance / pixel", settings.planeTolerance, .001f, 2.f, .01f);
    changed |= widget.checkbox("Regenerate every frame", settings.regenerateEveryFrame);
    if (changed) setSettings(settings);
    if (widget.button("Regenerate photons")) refresh();
    widget.text(mStatistics.cachedKernel ? "Static irradiance kernel cached" : "Irradiance kernel rebuilt");
}
}
