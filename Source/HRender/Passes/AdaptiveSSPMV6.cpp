#include "AdaptiveSSPMV6.h"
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
constexpr char kShaderRoot[] = "HRender/Shaders/SSPMAdaptiveV6/";

struct Emitter
{
    int32_t source;
    double power;
    uint32_t quota = 2;
    double remainder = 0.;
};
}

AdaptiveSSPMV6::AdaptiveSSPMV6() : AdaptiveSSPMV6(Settings{}) {}
AdaptiveSSPMV6::AdaptiveSSPMV6(const Settings& settings) : RenderPass("AdaptiveSSPMV6") { setSettings(settings); }

void AdaptiveSSPMV6::setSettings(const Settings& settings)
{
    if (!settings.photonCount || settings.photonCount > 16000000 || !settings.maxBounces || settings.maxBounces > 64 ||
        settings.maxRadius > 7 || settings.minRadius > settings.maxRadius || !settings.targetPhotons ||
        !settings.activeBinCapacity || settings.activeBinCapacity > ReceiverPatches::kMaxBins ||
        !std::isfinite(settings.normalThreshold) || settings.normalThreshold < -1.f || settings.normalThreshold > 1.f ||
        !std::isfinite(settings.planeTolerance) || settings.planeTolerance <= 0.f ||
        !std::isfinite(settings.emissiveScale) || settings.emissiveScale < 0.f ||
        !std::isfinite(settings.roughnessCutoff) || settings.roughnessCutoff < 0.f || settings.roughnessCutoff > 1.f)
        throw std::invalid_argument("AdaptiveSSPMV6 settings are outside their finite valid ranges.");
    mSettings = settings;
    mLightsDirty = true;
    refresh();
}

bool AdaptiveSSPMV6::initialize(RenderContext* context, const ResourceManager::SharedPtr& resources)
{
    if (!RenderPass::initialize(context, resources)) return false;
    for (const char* name : {"sspmCausticFlux", "sspmGlobalFlux", "sspmCausticFluxFold0", "sspmCausticFluxFold1",
                             "sspmGlobalFluxFold0", "sspmGlobalFluxFold1", "sspmIrradiance", "finalOutput"})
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
    if (!mReceiverPatches.initialize(context, resources)) return false;
    return true;
}

void AdaptiveSSPMV6::createScreenBuffers()
{
    const auto size = mpResources->getScreenSize();
    if (!size.x || !size.y) return;
    // Each class stores two independent power/count folds, 16 bytes each.
    const size_t bytes = size_t(size.x) * size.y * 32u;
    if (bytes > std::numeric_limits<uint32_t>::max()) throw std::invalid_argument("AdaptiveSSPMV6 screen byte-address range exceeded.");
    mpCausticBits = mpResources->createBuffer(bytes);
    mpGlobalBits = mpResources->createBuffer(bytes);
    mpCausticBits->setName("AdaptiveSSPMV6.CausticPowerCountFolds");
    mpGlobalBits->setName("AdaptiveSSPMV6.GlobalPowerCountFolds");
}

void AdaptiveSSPMV6::setScene(const ref<Scene>& scene)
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

void AdaptiveSSPMV6::refresh()
{
    RenderPass::refresh();
    mGeneratePending = true;
    mStatistics.frameSinceReset = 0;
    mStatistics.cachedKernel = false;
}

void AdaptiveSSPMV6::resize(uint32_t width, uint32_t height)
{
    if (width && height && mpResources) createScreenBuffers();
    refresh();
}

void AdaptiveSSPMV6::createPrograms()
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

void AdaptiveSSPMV6::createLightSamples(RenderContext* context)
{
    std::vector<Emitter> emitters;
    const auto& lights = mpScene->getActiveAnalyticLights();
    std::vector<uint2> analyticQuotas(std::max<size_t>(1, lights.size()), uint2(0u));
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
    std::vector<uint2> emissiveQuotas(std::max<size_t>(1, triangles.size()), uint2(0u));
    if (mpScene->useEmissiveLights() && mSettings.emissiveScale > 0.f)
        for (uint32_t i = 0; i < triangles.size(); ++i)
            if (std::isfinite(triangles[i].flux) && triangles[i].flux > 0.f)
                emitters.push_back({int32_t(i + 1), double(triangles[i].flux) * mSettings.emissiveScale});

    // Every source must have a sample in BOTH independent folds. Largest
    // remainders divide the remaining fixed budget; no stochastic source is
    // dropped. Only a user budget below 2 * sources is raised and reported.
    if (emitters.size() > 8000000u) throw std::invalid_argument("AdaptiveSSPMV6 has more than 8M active emitters.");
    const uint32_t minimumBudget = 2u * uint32_t(emitters.size());
    const uint32_t allocated = emitters.empty() ? 0u : std::max(mSettings.photonCount, minimumBudget);
    if (allocated > 16000000u) throw std::invalid_argument("AdaptiveSSPMV6 has more than 16M active emitters.");
    const uint32_t remainderBudget = allocated - minimumBudget;
    double totalPower = 0.;
    for (const auto& emitter : emitters) totalPower += emitter.power;
    uint32_t assigned = minimumBudget;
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
    uint32_t cursor = 0;
    uint2 analyticCount(0u), emissiveCount(0u);
    mSourceAllocations.clear();
    for (const auto& emitter : emitters)
    {
        const uint2 quotas((emitter.quota + 1u) / 2u, emitter.quota / 2u);
        mSourceAllocations.push_back({emitter.source, quotas.x, quotas.y});
        // The sign identifies the emitter family, magnitude packs source +
        // fold. Padding stays zero; no per-photon auxiliary texture is needed.
        const int32_t encodedSource = std::abs(emitter.source) * 2;
        for (uint32_t fold = 0; fold < 2u; ++fold)
        {
            const int32_t encoded = emitter.source < 0 ? -(encodedSource + int32_t(fold)) : encodedSource + int32_t(fold);
            std::fill_n(samples.begin() + cursor, quotas[fold], encoded);
            cursor += quotas[fold];
        }
        if (emitter.source < 0)
        {
            analyticQuotas[size_t(-emitter.source - 1)] = quotas;
            analyticCount += quotas;
        }
        else
        {
            emissiveQuotas[size_t(emitter.source - 1)] = quotas;
            emissiveCount += quotas;
        }
    }
    mpLightSamples = mpResources->getDevice()->createTexture2D(width, height, ResourceFormat::R32Int, 1, 1, samples.data());
    mpAnalyticQuotas = mpResources->createStructuredBuffer(sizeof(uint2), uint32_t(analyticQuotas.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, analyticQuotas.data());
    mpEmissiveQuotas = mpResources->createStructuredBuffer(sizeof(uint2), uint32_t(emissiveQuotas.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, emissiveQuotas.data());
    mStatistics.allocatedPhotons = allocated;
    mStatistics.dispatchedPhotons = width * height;
    mStatistics.analyticPhotons = analyticCount.x + analyticCount.y;
    mStatistics.emissivePhotons = emissiveCount.x + emissiveCount.y;
    mStatistics.analyticPhotonsFold0 = analyticCount.x;
    mStatistics.analyticPhotonsFold1 = analyticCount.y;
    mStatistics.emissivePhotonsFold0 = emissiveCount.x;
    mStatistics.emissivePhotonsFold1 = emissiveCount.y;
    mStatistics.activeAnalyticLights = analyticSources;
    mStatistics.activeEmissiveTriangles = uint32_t(emitters.size()) - analyticSources;
    mLightsDirty = false;
}

void AdaptiveSSPMV6::generate(RenderContext* context)
{
    mTimers[0]->begin();
    mReceiverPatches.prepare(context, mSettings.maxRadius, mSettings.normalThreshold, mSettings.planeTolerance,
                             mSettings.coverageEnabled, mSettings.auxiliaryCellAggregation, mSettings.activeBinCapacity);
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
    cb["gOpaqueFastPath"] = mSettings.opaqueFastPath;
    cb["gAuxCellAggregation"] = mSettings.auxiliaryCellAggregation && mSettings.coverageEnabled;
    var["gLightSample"] = mpLightSamples;
    var["gAnalyticQuotas"] = mpAnalyticQuotas;
    var["gEmissiveQuotas"] = mpEmissiveQuotas;
    var["gCausticBits"] = mpCausticBits;
    var["gGlobalBits"] = mpGlobalBits;
    var["gCounters"] = mpCounters;
    var["gReceiverPosition"] = mpResources->getTexture("sspmReceiverPosition");
    var["gReceiverNormalArea"] = mpResources->getTexture("sspmReceiverNormalArea");
    var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    mReceiverPatches.bindGenerate(var);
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

void AdaptiveSSPMV6::resolve(RenderContext* context)
{
    mTimers[1]->begin();
    auto var = mpResolve->getRootVar();
    var["ResolveCB"]["screenDim"] = mpResources->getScreenSize();
    var["gCausticBits"] = mpCausticBits;
    var["gGlobalBits"] = mpGlobalBits;
    var["gCausticFlux"] = mpResources->getTexture("sspmCausticFlux");
    var["gGlobalFlux"] = mpResources->getTexture("sspmGlobalFlux");
    for (const char* name : {"sspmCausticFluxFold0", "sspmCausticFluxFold1", "sspmGlobalFluxFold0", "sspmGlobalFluxFold1"})
        var[name] = mpResources->getTexture(name);
    mpResolve->execute(context, uint3(mpResources->getScreenSize(), 1));
    context->uavBarrier(mpResources->getTexture("sspmCausticFlux").get());
    context->uavBarrier(mpResources->getTexture("sspmGlobalFlux").get());
    for (const char* name : {"sspmCausticFluxFold0", "sspmCausticFluxFold1", "sspmGlobalFluxFold0", "sspmGlobalFluxFold1"})
        context->uavBarrier(mpResources->getTexture(name).get());
    mReceiverPatches.resolve(context);
    mTimers[1]->end();
    mTimers[1]->resolve();
    mTimerPending[1] = true;
}

void AdaptiveSSPMV6::reconstruct(RenderContext* context)
{
    mTimers[2]->begin();
    auto var = mpSurface->getRootVar();
    auto cb = var["SurfaceCB"];
    cb["screenDim"] = mpResources->getScreenSize();
    cb["minRadius"] = mSettings.minRadius;
    cb["maxRadius"] = mSettings.maxRadius;
    cb["targetPhotons"] = mSettings.targetPhotons;
    cb["crossfitBandwidth"] = mSettings.crossfitBandwidth;
    cb["normalThreshold"] = mSettings.normalThreshold;
    cb["planeTolerance"] = mSettings.planeTolerance;
    var["gReceiverPosition"] = mpResources->getTexture("sspmReceiverPosition");
    var["gReceiverNormalArea"] = mpResources->getTexture("sspmReceiverNormalArea");
    var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    for (const char* name : {"sspmCausticFluxFold0", "sspmCausticFluxFold1", "sspmGlobalFluxFold0", "sspmGlobalFluxFold1"})
        var[name] = mpResources->getTexture(name);
    var["gIrradiance"] = mpResources->getTexture("sspmIrradiance");
    mpSurface->execute(context, uint3(mpResources->getScreenSize(), 1));
    context->uavBarrier(mpResources->getTexture("sspmIrradiance").get());
    mTimers[2]->end();
    mTimers[2]->resolve();
    mTimerPending[2] = true;
    ++mStatistics.kernelExecutions;
}

void AdaptiveSSPMV6::compose(RenderContext* context)
{
    mTimers[3]->begin();
    auto var = mpCompose->getRootVar();
    auto cb = var["ComposeCB"];
    cb["screenDim"] = mpResources->getScreenSize();
    cb["viewProjMat"] = mpResources->getFrameState().viewProjection;
    cb["normalThreshold"] = mSettings.normalThreshold;
    cb["planeTolerance"] = mSettings.planeTolerance;
    cb["minRadius"] = mSettings.minRadius;
    cb["maxRadius"] = mSettings.maxRadius;
    cb["targetPhotons"] = mSettings.targetPhotons;
    cb["enableCoverage"] = mSettings.coverageEnabled;
    cb["crossfitBandwidth"] = mSettings.crossfitBandwidth;
    for (const char* name : {"gPosW", "gThp", "gEmissive", "gDiffuseRadianceHitDist", "gPathInfo", "sspmTerminalSurface", "sspmTerminalNormal"})
        var[name] = mpResources->getTexture(name);
    var["gReceiverPosition"] = mpResources->getTexture("sspmReceiverPosition");
    var["gReceiverNormalArea"] = mpResources->getTexture("sspmReceiverNormalArea");
    var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    var["gIrradiance"] = mpResources->getTexture("sspmIrradiance");
    for (const char* name : {"sspmCausticFluxFold0", "sspmCausticFluxFold1", "sspmGlobalFluxFold0", "sspmGlobalFluxFold1"})
        var[name] = mpResources->getTexture(name);
    var["gAuxInfo"] = mpResources->getTexture("sspmV6AuxInfo");
    var["gAuxCausticFlux"] = mpResources->getTexture("sspmV6AuxCausticFlux");
    var["gAuxGlobalFlux"] = mpResources->getTexture("sspmV6AuxGlobalFlux");
    var["gQueryInfo"] = mpResources->getTexture("sspmV6QueryInfo");
    var["gQueryCoordinates"] = mpResources->getTexture("sspmV6QueryCoordinates");
    var["gOutput"] = mpResources->getTexture("finalOutput");
    mpCompose->execute(context, uint3(mpResources->getScreenSize(), 1));
    context->uavBarrier(mpResources->getTexture("finalOutput").get());
    context->uavBarrier(mpResources->getTexture("sspmV6QueryInfo").get());
    context->uavBarrier(mpResources->getTexture("sspmV6QueryCoordinates").get());
    mTimers[3]->end();
    mTimers[3]->resolve();
    mTimerPending[3] = true;
}

void AdaptiveSSPMV6::execute(RenderContext* context)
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

void AdaptiveSSPMV6::readbackStats(RenderContext* context)
{
    if (!mpCounters) return;
    context->submit(true);
    const auto values = context->readBuffer<uint32_t>(mpCounters.get());
    if (values.size() != kCounterCount) throw std::runtime_error("Invalid AdaptiveSSPMV6 statistics buffer.");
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
    const auto auxiliary = mReceiverPatches.readbackStats(context);
    mStatistics.auxActivePatches = auxiliary.activePatches;
    mStatistics.auxNodes = auxiliary.nodes;
    mStatistics.auxPatchOverflow = auxiliary.patchOverflow;
    mStatistics.auxNodeOverflow = auxiliary.nodeOverflow;
    mStatistics.auxDeposits = auxiliary.auxDeposits;
    mStatistics.auxInvalidPatches = auxiliary.invalidPatches;
    mStatistics.auxPhysicalDeposits = auxiliary.physicalDeposits;
    mStatistics.auxAllPassEvents = auxiliary.allPassEvents;
    mStatistics.auxMixedEvents = auxiliary.mixedEvents;
    mStatistics.auxUniqueBins = auxiliary.uniqueBins;
    mStatistics.auxFallbackCells = auxiliary.fallbackCells;
    mStatistics.auxFallbackPhotonEvents = auxiliary.fallbackPhotonEvents;
    mStatistics.auxBinReservations = auxiliary.binReservations;
    mStatistics.auxBinOverflow = auxiliary.binOverflow;
    mStatistics.auxAllFailEvents = auxiliary.allFailEvents;
    mStatistics.gpuCountersRead = true;
    std::array<double*, 4> outputs = {&mStatistics.generationMs, &mStatistics.resolveMs, &mStatistics.kernelMs, &mStatistics.composeMs};
    for (size_t i = 0; i < mTimers.size(); ++i)
        if (mTimerPending[i]) { *outputs[i] = mTimers[i]->getElapsedTime(); mTimerPending[i] = false; }
    mStatistics.timingsValid = true;
}

void AdaptiveSSPMV6::renderUI(Gui::Widgets& widget)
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
    changed |= widget.checkbox("Opaque tracing fast path", settings.opaqueFastPath);
    changed |= widget.checkbox("Independent bandwidth estimation", settings.crossfitBandwidth);
    changed |= widget.checkbox("Surface coverage reconstruction", settings.coverageEnabled);
    changed |= widget.checkbox("Share matching photon deposits", settings.auxiliaryCellAggregation);
    if (changed) setSettings(settings);
    if (widget.button("Regenerate photons")) refresh();
    widget.text(mStatistics.cachedKernel ? "Static irradiance kernel cached" : "Irradiance kernel rebuilt");
    widget.text(mSettings.crossfitBandwidth ? "Independent two-fold bandwidth selection (half target per fold)" :
                                            "Same-sample bandwidth selection control");
}
}
