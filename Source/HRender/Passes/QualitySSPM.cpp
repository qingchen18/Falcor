#include "QualitySSPM.h"
#include "Scene/Lights/LightCollection.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

using namespace Falcor;
namespace hrender
{
namespace { constexpr char kRoot[] = "HRender/Shaders/SSPMQuality/"; }
QualitySSPM::QualitySSPM(const Settings& settings) : RenderPass("QualitySSPM"), mSettings(settings)
{
    if (!settings.photonCount || settings.photonCount > 3000000 || settings.stage < 1 || settings.stage > 6 ||
        !(settings.causticRadius > 0.f) || !(settings.globalRadius > 0.f) ||
        !std::isfinite(settings.causticRadius) || !std::isfinite(settings.globalRadius))
        throw std::invalid_argument("QualitySSPM budget/stage/radii are invalid");
}
bool QualitySSPM::initialize(RenderContext* context, const ResourceManager::SharedPtr& resources)
{
    if (!RenderPass::initialize(context, resources)) return false;
    for (const char* name : {"finalOutput", "qualityRaw", "qualityCaustic", "qualityGlobal", "qualityDiagnostic",
                             "qualityBatchCaustic", "qualityBatchGlobal"})
        resources->requestTextureResource(name, ResourceFormat::RGBA32Float);
    resources->initializeResources();
    mpSamples = SampleGenerator::create(resources->getDevice(), SAMPLE_GENERATOR_UNIFORM);
    mpCounters = resources->createStructuredBuffer(4, kCounterCount);
    mpFailure = resources->createStructuredBuffer(4, 1);
    context->clearUAV(mpFailure->getUAV().get(), uint4(0));
    for (auto& timer : mTimers) timer = GpuTimer::create(resources->getDevice());
    allocate();
    return true;
}
void QualitySSPM::allocate()
{
    const auto d = mpResources->getScreenSize();
    if (!d.x || !d.y) return;
    auto device = mpResources->getDevice();
    mCapacity = uint32_t(std::min<uint64_t>(16000000, uint64_t(mSettings.photonCount) * mSettings.maxBounces));
    mpFastKeys.reset(); mpFastHeads.reset(); mpFastStats.reset();
    mpPilotKeys.reset(); mpPilotHeads.reset();
    mpPhotons = mpResources->createStructuredBuffer(80, mCapacity);
    mpTerminals = mpResources->createStructuredBuffer(128, d.x * d.y * 2);
    mpPreviousTerminals = mpResources->createStructuredBuffer(48, d.x * d.y * 2);
    mpQueryStatus = mpResources->createStructuredBuffer(4, d.x * d.y * 2);
    mpFineList = mpResources->createStructuredBuffer(4, d.x * d.y * 2);
    mpFineCount = mpResources->createStructuredBuffer(4, 1);
    mpFineArgs = mpResources->createStructuredBuffer(4, 3,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess | ResourceBindFlags::IndirectArg);
    mpScreenHeads = mpResources->createStructuredBuffer(4, std::max(kHashSize, ((d.x + 3) / 4) * ((d.y + 3) / 4)));
    mpWorldHeads = mpResources->createStructuredBuffer(4, kHashSize);
    if (mSettings.stage >= 6 && mSettings.fastQueries)
    {
        mpFastKeys = mpResources->createStructuredBuffer(8, kFastSize);
        mpFastHeads = mpResources->createStructuredBuffer(4, kFastSize);
        mpPilotKeys = mpResources->createStructuredBuffer(8, kHashSize);
        mpPilotHeads = mpResources->createStructuredBuffer(4, kHashSize);
        mpFastStats = mpResources->createStructuredBuffer(48, kHashSize * 8);
    }
    for (auto* fields : {&mCaustic, &mGlobal})
        for (auto& texture : *fields)
            texture = device->createTexture2D(d.x, d.y, ResourceFormat::RGBA32Float, 2, 1, nullptr, ResourceBindFlags::AllColorViews);
    for (auto* fields : {&mHistoryCaustic, &mHistoryGlobal})
        for (auto& texture : *fields)
            texture = device->createTexture2D(d.x, d.y, ResourceFormat::RGBA32Float, 2, 1, nullptr, ResourceBindFlags::AllColorViews);
    mpFilmCaustic = device->createTexture2D(d.x, d.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, ResourceBindFlags::AllColorViews);
    mpFilmGlobal = device->createTexture2D(d.x, d.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, ResourceBindFlags::AllColorViews);
    mReset = true;
}
void QualitySSPM::setScene(const ref<Scene>& scene)
{
    RenderPass::setScene(scene);
    mProgramsDirty = mLightsDirty = mReset = true;
    mPendingUpdates = IScene::UpdateFlags::None;
}
void QualitySSPM::resize(uint32_t width, uint32_t height)
{
    if (width && height && mpResources) allocate();
    refresh();
}
void QualitySSPM::refresh() { RenderPass::refresh(); mReset = true; }
void QualitySSPM::programs()
{
    auto device = mpResources->getDevice();
    auto defines = mpScene->getSceneDefines();
    defines.add(mpSamples->getDefines());
    defines.add("PAD_RANDOM_NUMBERS", "0");
    defines.add("QUALITY_ENV", mpScene->useEnvLight() ? "1" : "0");
    defines.add("QUALITY_NATIVE_RECEIVERS", mSettings.nativeReceivers ? "1" : "0");
    defines.add("QUALITY_ENABLE_REUSE", mSettings.previewReuse ? "1" : "0");
    const bool fast = mSettings.stage >= 6 && mSettings.fastQueries;
    defines.add("QUALITY_FAST_BINS", fast ? "1" : "0");
    auto makeRay = [&](const char* file, ref<Program>& program, ref<RtProgramVars>& vars)
    {
        ProgramDesc desc;
        desc.addShaderModules(mpScene->getShaderModules());
        desc.addShaderLibrary(std::string(kRoot) + file);
        desc.addTypeConformances(mpScene->getTypeConformances());
        desc.setShaderModel(ShaderModel::SM6_6);
        desc.setMaxPayloadSize(96).setMaxAttributeSize(mpScene->getRaytracingMaxAttributeSize()).setMaxTraceRecursionDepth(1);
        auto table = RtBindingTable::create(1, 1, mpScene->getGeometryCount());
        table->setRayGen(desc.addRayGen("rayGen"));
        table->setMiss(0, desc.addMiss("miss"));
        table->setHitGroup(0, mpScene->getGeometryIDs(Scene::GeometryType::TriangleMesh), desc.addHitGroup("closestHit", "anyHit"));
        program = Program::create(device, desc, defines);
        vars = RtProgramVars::create(device, program, table);
        mpSamples->bindShaderData(vars->getRootVar());
    };
    makeRay("Camera.rt.slang", mpCameraProgram, mpCameraVars);
    makeRay("Generate.rt.slang", mpPhotonProgram, mpPhotonVars);
    ProgramDesc gather;
    gather.addShaderModules(mpScene->getShaderModules());
    gather.addShaderLibrary(std::string(kRoot) + (fast ? "GatherFast.cs.slang" : "Gather.cs.slang")).csEntry("main");
    gather.addTypeConformances(mpScene->getTypeConformances());
    mpGather = ComputePass::create(device, gather, defines);
    mpSamples->bindShaderData(mpGather->getRootVar());
    mpBuildFast = fast ? ComputePass::create(device, std::string(kRoot) + "BuildFast.cs.slang") : nullptr;
    mpFilter = ComputePass::create(device, std::string(kRoot) + "Filter.cs.slang");
    mpReuse = mSettings.previewReuse ? ComputePass::create(device, std::string(kRoot) + "Filter.cs.slang", "reuse") : nullptr;
    mpReuseSetup = mSettings.previewReuse ? ComputePass::create(device, std::string(kRoot) + "Filter.cs.slang", "initializeQueries") : nullptr;
    mpReuseArgs = mSettings.previewReuse ? ComputePass::create(device, std::string(kRoot) + "Filter.cs.slang", "createQueryArgs") : nullptr;
    mpCompose = ComputePass::create(device, std::string(kRoot) + "Compose.cs.slang");
    mProgramsDirty = false;
}
void QualitySSPM::lights(RenderContext* context)
{
    struct Source { int32_t id; double power; uint32_t quota = 2; double remainder = 0; };
    std::vector<Source> sources;
    const auto& analytical = mpScene->getActiveAnalyticLights();
    const auto collection = mpScene->getLightCollection(context);
    const auto& triangles = collection->getMeshLightTriangles(context);
    if (mpScene->useAnalyticLights())
        for (uint32_t i = 0; i < analytical.size(); ++i)
            if (analytical[i]->getType() == LightType::Point && std::isfinite(analytical[i]->getPower()) && analytical[i]->getPower() > 0)
                sources.push_back({-int32_t(i + 1), double(analytical[i]->getPower())});
    if (mpScene->useEmissiveLights())
        for (uint32_t i = 0; i < triangles.size(); ++i)
            if (std::isfinite(triangles[i].flux) && triangles[i].flux > 0)
                sources.push_back({int32_t(i + 1), double(triangles[i].flux)});
    if (sources.size() * 2 > 3000000) FALCOR_THROW("QualitySSPM has too many emitters");
    mUsesEmissiveSources = std::any_of(sources.begin(), sources.end(), [](const Source& source) { return source.id > 0; });
    mAllocated = sources.empty() ? 0u : std::max(mRequestedBudget, 2u * uint32_t(sources.size()));
    double sum = 0.;
    for (const auto& s : sources) sum += s.power;
    uint32_t assigned = 2u * uint32_t(sources.size());
    for (auto& s : sources)
    {
        const double exact = (mAllocated - 2u * sources.size()) * s.power / sum;
        const uint32_t extra = uint32_t(std::floor(exact));
        s.quota += extra; s.remainder = exact - extra; assigned += extra;
    }
    std::vector<size_t> order(sources.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return sources[a].remainder > sources[b].remainder; });
    for (uint32_t i = 0; assigned < mAllocated; ++i, ++assigned) ++sources[order[i % order.size()]].quota;
    mDispatch = {std::min(4096u, std::max(1u, mAllocated)), 1};
    mDispatch.y = std::max(1u, (mAllocated + mDispatch.x - 1) / mDispatch.x);
    std::vector<int32_t> samples(size_t(mDispatch.x) * mDispatch.y, 0);
    std::vector<uint2> aq(std::max<size_t>(1, analytical.size()), uint2(0));
    std::vector<uint2> eq(std::max<size_t>(1, triangles.size()), uint2(0));
    uint32_t cursor = 0;
    mSources = nlohmann::ordered_json::array();
    for (const auto& s : sources)
    {
        uint2 q((s.quota + 1u) / 2u, s.quota / 2u);
        for (uint32_t f = 0; f < 2; ++f)
        {
            int32_t encoded = (std::abs(s.id) * 2 + int32_t(f)) * (s.id < 0 ? -1 : 1);
            std::fill_n(samples.begin() + cursor, q[f], encoded); cursor += q[f];
        }
        if (s.id < 0) aq[-s.id - 1] = q; else eq[s.id - 1] = q;
        mSources.push_back({{"source", s.id}, {"fold0", q.x}, {"fold1", q.y}});
    }
    mpLightSamples = mpResources->getDevice()->createTexture2D(mDispatch.x, mDispatch.y, ResourceFormat::R32Int, 1, 1, samples.data());
    mpAnalyticQuotas = mpResources->createStructuredBuffer(8, uint32_t(aq.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, aq.data());
    mpEmissiveQuotas = mpResources->createStructuredBuffer(8, uint32_t(eq.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, eq.data());
    mLightsDirty = false;
    ++mSourceRebuilds;
}
void QualitySSPM::bindCommon(const ShaderVar& var)
{
    if (var.hasMember("gScene")) mpScene->bindShaderData(var["gScene"]);
    auto cb = var["QualityCB"];
    cb["screenDim"] = mpResources->getScreenSize();
    cb["viewProj"] = mpResources->getFrameState().viewProjection;
    cb["prevViewProj"] = mpResources->getFrameState().previousViewProjection;
    cb["epoch"] = mEpoch;
    cb["historySamples"] = mHistorySamples;
    cb["historyEpoch"] = mHistoryEpoch;
    cb["seed"] = mSettings.seed;
    cb["capacity"] = mCapacity;
    cb["maxBounces"] = mSettings.maxBounces;
    cb["stage"] = mSettings.stage;
    cb["queryMode"] = mQueryMode;
    float scale = mSettings.progressive && mSettings.stage >= 3 && !mCameraMoved ? std::pow(float(mHistorySamples + 1), -1.f / 6.f) : 1.f;
    cb["radiusC"] = mSettings.causticRadius * scale;
    cb["radiusG"] = mSettings.globalRadius * scale;
    cb["cellSize"] = mSettings.globalRadius;
    cb["fastCellSize"] = std::clamp(mSettings.causticRadius * scale * .5f, .0075f, .0125f);
    cb["pilotCellSize"] = std::max(.015f, mSettings.causticRadius);
    cb["splitCamera"] = mSettings.splitCamera;
    cb["jitterCamera"] = mSettings.jitter;
    cb["worldFallback"] = mSettings.worldFallback && mSettings.stage >= 5;
    cb["anisotropic"] = mSettings.anisotropic && mSettings.stage >= 3;
    cb["nativeReceivers"] = mSettings.nativeReceivers;
    cb["enableCaustic"] = mSettings.caustic;
    cb["enableGlobal"] = mSettings.global;
    cb["sceneChanged"] = mSceneChanged;
    cb["cameraMoved"] = mCameraMoved;
    cb["accumulate"] = mSettings.accumulate;
    cb["temporal"] = mSettings.temporal && mSettings.stage >= 4;
    cb["spatial"] = mSettings.spatial && mSettings.stage >= 4;
    cb["historyAvailable"] = mReconstructedLastFrame;
}
void QualitySSPM::execute(RenderContext* context)
{
    if (!mpScene) return;
    const auto updates = mpScene->getUpdates() | mPendingUpdates;
    mPendingUpdates = IScene::UpdateFlags::None;
    if (is_set(updates, IScene::UpdateFlags::RecompileNeeded)) mProgramsDirty = true;
    const auto changed = IScene::UpdateFlags::MaterialsChanged | IScene::UpdateFlags::EmissiveMaterialsChanged |
        IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightIntensityChanged | IScene::UpdateFlags::LightPropertiesChanged |
        IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::LightCollectionChanged | IScene::UpdateFlags::GeometryMoved |
        IScene::UpdateFlags::GeometryChanged | IScene::UpdateFlags::MeshesChanged | IScene::UpdateFlags::DisplacementChanged |
        IScene::UpdateFlags::RenderSettingsChanged;
    mSceneChanged = mReset || is_set(updates, changed);
    const auto view = mpResources->getFrameState().viewProjection;
    mCameraMoved = std::memcmp(&view, &mLastView, sizeof(view)) != 0;
    const uint32_t budget = mSettings.stage >= 6 && mSettings.adaptiveBudget && (mCameraMoved || mSceneChanged) ?
        std::min(100000u, mSettings.photonCount) : mSettings.photonCount;
    if (budget != mRequestedBudget) { mRequestedBudget = budget; mLightsDirty = true; }
    if (mSceneChanged || mCameraMoved) { mHistorySamples = 0; ++mHistoryEpoch; }
    const auto lightChanges = IScene::UpdateFlags::MaterialsChanged | IScene::UpdateFlags::EmissiveMaterialsChanged |
        IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightIntensityChanged | IScene::UpdateFlags::LightPropertiesChanged |
        IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::LightCollectionChanged | IScene::UpdateFlags::RenderSettingsChanged;
    const auto geometryChanges = IScene::UpdateFlags::GeometryMoved | IScene::UpdateFlags::GeometryChanged |
        IScene::UpdateFlags::MeshesChanged | IScene::UpdateFlags::DisplacementChanged;
    if (is_set(updates, lightChanges) || (mUsesEmissiveSources && is_set(updates, geometryChanges))) mLightsDirty = true;
    if (mProgramsDirty) programs();
    if (mLightsDirty) lights(context);
    context->clearUAV(mpCounters->getUAV().get(), uint4(0));
    mpResources->clearTexture(context, mpResources->getTexture("qualityDiagnostic"), float4(0));
    if (mSceneChanged || mEpoch == 0)
    {
        for (auto* fields : {&mHistoryCaustic, &mHistoryGlobal})
            for (auto& texture : *fields) context->clearUAV(texture->getUAV().get(), float4(0));
        context->clearUAV(mpFilmCaustic->getUAV().get(), float4(0));
        context->clearUAV(mpFilmGlobal->getUAV().get(), float4(0));
        context->clearUAV(mpPreviousTerminals->getUAV().get(), uint4(0));
    }
    mTimers[0]->begin();
    auto camera = mpCameraVars->getRootVar(); bindCommon(camera);
    camera["gTerminals"] = mpTerminals; camera["gCounters"] = mpCounters;
    camera["gFailure"] = mpFailure;
    mpScene->raytrace(context, mpCameraProgram.get(), mpCameraVars, uint3(mpResources->getScreenSize(), 1));
    mTimers[0]->end();

    mTimers[1]->begin();
    // Stage 1 keeps the illumination batch fixed to isolate camera sampling.
    const bool generate = mSettings.stage >= 2 || !mEpoch || mSceneChanged || mCameraMoved;
    if (generate)
    {
        context->clearUAV(mpScreenHeads->getUAV().get(), uint4(0xffffffffu));
        context->clearUAV(mpWorldHeads->getUAV().get(), uint4(0xffffffffu));
        if (mpFastKeys)
        {
            context->clearUAV(mpFastKeys->getUAV().get(), uint4(0));
            context->clearUAV(mpFastHeads->getUAV().get(), uint4(0xffffffffu));
            context->clearUAV(mpPilotKeys->getUAV().get(), uint4(0));
            context->clearUAV(mpPilotHeads->getUAV().get(), uint4(0xffffffffu));
        }
        auto photon = mpPhotonVars->getRootVar(); bindCommon(photon);
        photon["QualityCB"]["epoch"] = mSettings.stage == 1 ? 0u : mPhotonEpoch;
        photon["gLightSample"] = mpLightSamples;
        photon["gAnalyticQuotas"] = mpAnalyticQuotas; photon["gEmissiveQuotas"] = mpEmissiveQuotas;
        photon["gPhotons"] = mpPhotons; photon["gScreenHeads"] = mpScreenHeads;
        photon["gWorldHeads"] = mpWorldHeads; photon["gCounters"] = mpCounters;
        photon["gFailure"] = mpFailure;
        if (mpFastKeys)
        {
            photon["gFastKeys"] = mpFastKeys; photon["gFastHeads"] = mpFastHeads;
            photon["gPilotKeys"] = mpPilotKeys; photon["gPilotHeads"] = mpPilotHeads;
        }
        if (mAllocated) mpScene->raytrace(context, mpPhotonProgram.get(), mpPhotonVars, uint3(mDispatch, 1));
        if (mpBuildFast)
        {
            auto bins = mpBuildFast->getRootVar(); bindCommon(bins);
            bins["gPilotKeys"] = mpPilotKeys; bins["gPilotHeads"] = mpPilotHeads;
            bins["gPhotons"] = mpPhotons; bins["gFastStats"] = mpFastStats; bins["gCounters"] = mpCounters;
            mpBuildFast->execute(context, kHashSize, 1);
        }
        mTotalEmitted += mAllocated;
        ++mPhotonEpoch;
    }
    mTimers[1]->end();
    mTimers[2]->begin();
    // Full-quality film accumulation always queries every terminal. Preview
    // interpolation is an explicit approximation with its own quality tests.
    mPreviewExecuted = mSettings.previewReuse && mSettings.stage >= 6 && !mSettings.accumulate && !mSettings.nativeReceivers;
    mQueryMode = mPreviewExecuted ? 1u : 0u;
    if (mPreviewExecuted)
    {
        context->clearUAV(mpFineCount->getUAV().get(),uint4(0));
        auto setup=mpReuseSetup->getRootVar();bindCommon(setup);
        setup["gTerminals"]=mpTerminals;setup["gQueryStatus"]=mpQueryStatus;
        setup["gReuseCaustic"]=mCaustic[0];setup["gReuseGlobal"]=mGlobal[0];
        mpReuseSetup->execute(context,uint3(mpResources->getScreenSize(),2));
        context->uavBarrier(mpQueryStatus.get());context->uavBarrier(mCaustic[0].get());context->uavBarrier(mGlobal[0].get());
    }
    auto gather = mpGather->getRootVar(); bindCommon(gather);
    gather["gTerminals"] = mpTerminals; gather["gPhotons"] = mpPhotons;
    gather["gScreenHeads"] = mpScreenHeads; gather["gWorldHeads"] = mpWorldHeads;
    gather["gCounters"] = mpCounters;
    gather["gQueryStatus"] = mpQueryStatus;
    gather["gFailure"] = mpFailure;
    if (mSettings.previewReuse) { gather["gFineList"]=mpFineList;gather["gFineCount"]=mpFineCount; }
    if (mpFastKeys)
    {
        gather["gFastKeys"] = mpFastKeys; gather["gFastHeads"] = mpFastHeads; gather["gFastStats"] = mpFastStats;
        gather["gPilotKeys"] = mpPilotKeys; gather["gPilotHeads"] = mpPilotHeads;
    }
    gather["gCaustic"] = mCaustic[0]; gather["gGlobal"] = mGlobal[0];
    gather["gDiagnostic"] = mpResources->getTexture("qualityDiagnostic");
    const auto queryDimensions=mPreviewExecuted?(mpResources->getScreenSize()+uint2(1))/2u:mpResources->getScreenSize();
    mpGather->execute(context, uint3(queryDimensions, 2));
    if (mPreviewExecuted)
    {
        context->uavBarrier(mCaustic[0].get());context->uavBarrier(mGlobal[0].get());
        context->uavBarrier(mpTerminals.get());context->uavBarrier(mpQueryStatus.get());
        auto reuse=mpReuse->getRootVar();bindCommon(reuse);
        reuse["gTerminals"]=mpTerminals;reuse["gQueryStatus"]=mpQueryStatus;reuse["gCounters"]=mpCounters;
        if (reuse.hasMember("gFailure")) reuse["gFailure"]=mpFailure;
        reuse["gReuseCaustic"]=mCaustic[0];reuse["gReuseGlobal"]=mGlobal[0];
        reuse["gFineList"]=mpFineList;reuse["gFineCount"]=mpFineCount;
        mpReuse->execute(context,uint3(mpResources->getScreenSize(),2));
        context->uavBarrier(mCaustic[0].get());context->uavBarrier(mGlobal[0].get());context->uavBarrier(mpQueryStatus.get());
        context->uavBarrier(mpFineCount.get());context->uavBarrier(mpFineList.get());
        auto args=mpReuseArgs->getRootVar();args["gFineCount"]=mpFineCount;args["gFineArgs"]=mpFineArgs;
        mpReuseArgs->execute(context,1,1);
        context->uavBarrier(mpFineArgs.get());
        mQueryMode=2u;gather["QualityCB"]["queryMode"]=mQueryMode;
        mpGather->executeIndirect(context,mpFineArgs.get());
    }
    mQueryMode=0u;
    const bool reconstruct = mSettings.stage >= 4 && (mSettings.spatial || mSettings.temporal) &&
        !(mSettings.accumulate && !mCameraMoved);
    auto bindCompose = [&](uint32_t active, uint32_t raw)
    {
        auto var = mpCompose->getRootVar(); bindCommon(var);
        var["ComposeCB"]["sampleOnly"] = raw != 0u;
        var["ComposeCB"]["rawAndFinal"] = !reconstruct;
        var["gTerminals"] = mpTerminals;
        var["gQueryStatus"] = mpQueryStatus;
        var["gDiagnostic"] = mpResources->getTexture("qualityDiagnostic");
        var["gPreviousGuides"] = mpPreviousTerminals;
        var["gCaustic"] = mCaustic[active]; var["gGlobal"] = mGlobal[active];
        var["gBatchCaustic"] = mpResources->getTexture("qualityBatchCaustic");
        var["gBatchGlobal"] = mpResources->getTexture("qualityBatchGlobal");
        var["gFilmCaustic"] = mpFilmCaustic; var["gFilmGlobal"] = mpFilmGlobal;
        var["gRaw"] = mpResources->getTexture("qualityRaw");
        var["gOutput"] = mpResources->getTexture("finalOutput");
        var["gOutputCaustic"] = mpResources->getTexture("qualityCaustic");
        var["gOutputGlobal"] = mpResources->getTexture("qualityGlobal");
    };
    if (reconstruct)
    {
        bindCompose(0,1);
        mpCompose->execute(context, uint3(mpResources->getScreenSize(),1));
    }
    mTimers[2]->end();
    mTimers[3]->begin();
    uint32_t active = 0;
    const uint32_t filterPasses = mSettings.spatial && mSettings.stage >= 4 ? 2u : 1u;
    for (uint32_t pass = 0; reconstruct && pass < filterPasses; ++pass)
    {
        auto filter = mpFilter->getRootVar(); bindCommon(filter);
        filter["gCounters"] = mpCounters;
        filter["gQueryStatus"] = mpQueryStatus;
        if (filter.hasMember("gFailure")) filter["gFailure"] = mpFailure;
        filter["FilterCB"]["stepWidth"] = 1u << pass;
        filter["FilterCB"]["lastPass"] = pass + 1 == filterPasses;
        filter["gTerminals"] = mpTerminals; filter["gPreviousGuides"] = mpPreviousTerminals;
        filter["gCausticIn"] = mCaustic[active]; filter["gGlobalIn"] = mGlobal[active];
        filter["gCausticOut"] = mCaustic[1 - active]; filter["gGlobalOut"] = mGlobal[1 - active];
        const uint32_t previous = mEpoch & 1u;
        filter["gHistoryCaustic"] = mHistoryCaustic[previous]; filter["gHistoryGlobal"] = mHistoryGlobal[previous];
        filter["gHistoryCausticOut"] = mHistoryCaustic[1u-previous];
        filter["gHistoryGlobalOut"] = mHistoryGlobal[1u-previous];
        mpFilter->execute(context, uint3(mpResources->getScreenSize(), 2));
        active = 1 - active;
    }
    mTimers[3]->end();
    mTimers[4]->begin();
    bindCompose(active,0);
    mpCompose->execute(context, uint3(mpResources->getScreenSize(), 1));
    mTimers[4]->end();
    for (auto& timer : mTimers) timer->resolve();
    ++mEpoch; ++mHistorySamples;
    mReconstructedLastFrame = reconstruct;
    mReset = false; mLastView = view;
    acknowledgeRefresh();
}
void QualitySSPM::recordTimings()
{
    nlohmann::ordered_json timing = {{"frame", mEpoch}, {"cameraMs", mTimers[0]->getElapsedTime()},
        {"generationMs", mTimers[1]->getElapsedTime()}, {"gatherMs", mTimers[2]->getElapsedTime()},
        {"reconstructionMs", mTimers[3]->getElapsedTime()}, {"composeMs", mTimers[4]->getElapsedTime()}};
    if (mTimings.size() < 10000) mTimings.push_back(timing);
}
nlohmann::ordered_json QualitySSPM::readReport(RenderContext* context)
{
    if (mKernelProbe.is_null())
    {
        auto probe=ComputePass::create(mpResources->getDevice(), std::string(kRoot)+"KernelProbe.cs.slang");
        auto results=mpResources->createStructuredBuffer(16,8);
        auto var=probe->getRootVar();bindCommon(var);var["gProbeResults"]=results;
        probe->execute(context,8,1);
        auto data=mpResources->readBuffer(context,results);
        std::array<float4,8> actual;
        std::memcpy(actual.data(),data.data(),sizeof(actual));
        const std::array<float,6> expected={1.f,.5f,5.f/24.f,.5f,.28515625f,0.f};
        bool passed=true;
        auto cases=nlohmann::ordered_json::array();
        for (uint32_t i=0;i<actual.size();++i)
        {
            bool finite=std::isfinite(actual[i].x);
            bool valid=finite && (i>=expected.size() || std::abs(actual[i].x-expected[i])<=2e-8f+2e-4f*std::abs(expected[i]));
            passed=passed&&valid;
            cases.push_back({{"case",i},{"gpuArea",actual[i].x},{"hx",actual[i].y},{"hy",actual[i].z},{"closedFormPassed",valid}});
        }
        mKernelProbe={{"passed",passed},{"cases",cases},{"scope","Actual GPU tent integral; six closed forms; two additional cases require independent numerical quadrature"}};
    }
    auto bytes = mpResources->readBuffer(context, mpCounters);
    std::array<uint32_t, kCounterCount> counters = {};
    std::memcpy(counters.data(), bytes.data(), sizeof(counters));
    auto failureBytes = mpResources->readBuffer(context, mpFailure);
    uint32_t failures = 0; std::memcpy(&failures, failureBytes.data(), sizeof(failures));
    static const std::array<const char*, kCounterCount> names = {"emitted", "stored", "recordOverflow", "causticHits", "globalHits",
        "screenInserted", "candidateVisits", "worldQueries", "emptyQueries", "cameraMiss", "cameraMaxDepth", "invalidSamples",
        "photonRoulette", "splitInterfaces", "nativeCameraEvents", "environmentMiss", "queryOverflow", "screenQueries",
        "validTerminals", "coverageMissing", "nonfinite", "surfaceRejected", "acceptedCaustic", "acceptedGlobal",
        "binFallbackPhotons", "fastQueries", "aggregateCells", "boundaryVisits", "pilotBinFailures", "fineBinFailures", "fastIncomplete",
        "temporalAccepted", "temporalRejected", "interpolatedQueries", "detailFallbackQueries", "completeQueries", "reserved36",
        "acceptedCausticHigh", "acceptedGlobalHigh", "candidateVisitsHigh"};
    auto counts = nlohmann::ordered_json::object();
    for (uint32_t i = 0; i < kCounterCount; ++i) counts[names[i]] = counters[i];
    counts["candidateVisits"] = uint64_t(counters[6]) + (uint64_t(counters[39]) << 32);
    counts["acceptedCaustic"] = uint64_t(counters[22]) + (uint64_t(counters[37]) << 32);
    counts["acceptedGlobal"] = uint64_t(counters[23]) + (uint64_t(counters[38]) << 32);
    uint32_t queued=0;
    if (mPreviewExecuted)
    {
        auto queuedBytes=mpResources->readBuffer(context,mpFineCount);
        std::memcpy(&queued,queuedBytes.data(),sizeof(queued));
    }
    const bool queryAccounting = uint64_t(counters[35]) + counters[33] == counters[18] &&
        (!mPreviewExecuted || queued==counters[34]);
    const auto d = mpResources->getScreenSize();
    const uint64_t owned = uint64_t(mCapacity) * 80 + uint64_t(d.x) * d.y * ((128 + 48 + 4 + 4) * 2 + 16 * 25) +
        uint64_t(std::max(kHashSize, ((d.x+3)/4) * ((d.y+3)/4)) + kHashSize) * 4 +
        (mpFastKeys ? uint64_t(kFastSize) * 12 + uint64_t(kHashSize) * (12 + 48 * 8) : 0);
    return {{"version", 7}, {"stage", mSettings.stage}, {"cameraEpoch", mEpoch}, {"photonEpoch", mPhotonEpoch},
        {"historyEpoch", mHistoryEpoch}, {"historySamples", mHistorySamples}, {"cumulativeEmitted", mTotalEmitted},
        {"filmSampling", mSettings.stage == 1 ? "varying camera samples over one fixed photon batch" : "varying camera samples and independent photon batches"},
        {"allocatedPhotons", mAllocated}, {"capacity", mCapacity}, {"sourceAllocations", mSources},
        {"sourceAllocationBuilds", mSourceRebuilds},
        {"sourceCacheContract", "cache only emitter/fold quotas and launch indices; trace fresh photons each batch; invalidate on emitter, budget or relevant geometry changes"},
        {"radiusC", mSettings.causticRadius}, {"radiusG", mSettings.globalRadius}, {"splitCamera", mSettings.splitCamera},
        {"jitter", mSettings.jitter}, {"progressive", mSettings.progressive}, {"accumulate", mSettings.accumulate},
        {"spatial", mSettings.spatial}, {"temporal", mSettings.temporal}, {"anisotropic", mSettings.anisotropic},
        {"historyAgeContract", "per-terminal reprojection age capped at 16; independent of static film sample count; diagnostic alpha reports maximum branch age"},
        {"previewReuseRequested",mSettings.previewReuse},{"previewReuseExecuted",mPreviewExecuted},
        {"querySlotAccountingComplete",queryAccounting},
        {"queuedDetailQueries",queued},
        {"previewContract","explicit geometry-guided 2x query interpolation with per-terminal detail fallback; approximate; never used in full-quality accumulation"},
        {"worldFallback", mSettings.worldFallback}, {"nativeReceivers", mSettings.nativeReceivers},
        {"fastQueries", bool(mpFastKeys)}, {"fastQueryContract", "exact cell moments for pilot interiors; original photons for boundaries and numerator; complete reference fallback on hash overflow"},
        {"adaptiveBudget", mSettings.adaptiveBudget}, {"budgetPolicy", "uniform source-normalized quotas; optional 100k motion/change exploration floor up to configured maximum; no current-fold feedback"},
        {"stickyFailureBits", failures},
        {"diagnosticMaskBits", {{"environmentMiss",1},{"bsdfTermination",2},{"totalInternalReflectionZeroBranch",4},
            {"screenCoverageMissing",8},{"zeroPhotonEstimate",16},{"cameraDepthLimit",32},{"nonfinite",64},{"queryOverflow",128},{"adaptiveInterpolation",256}}},
        {"estimator", "independent source-normalized batches; continuous primitive-clipped tent; cross-fitted shape"},
        {"progressiveContract", "average independently normalized shrinking-bandwidth estimates; not the circular PPM tau recurrence"},
        {"kernelAreaProbe",mKernelProbe},
        {"nrdExecuted", false}, {"declaredOwnedBytesEstimate", owned}, {"counters", counts}, {"stageGpuTimingFrames", mTimings},
        {"valid", queryAccounting && failures == 0 && counters[2] == 0 && counters[16] == 0 && counters[20] == 0 && mKernelProbe["passed"].get<bool>()}};
}
void QualitySSPM::renderUI(Gui::Widgets& widget)
{
    widget.text(fmt::format("Quality SSPM Q{} | {} photons | {} independent batches", mSettings.stage, mAllocated, mEpoch));
    widget.text("NRD independent | v6 retained in renderer selector");
    if (widget.checkbox("Static quality accumulation", mSettings.accumulate)) refresh();
    if (widget.checkbox("Progressive detail", mSettings.progressive)) refresh();
    if (widget.checkbox("Motion photon budget", mSettings.adaptiveBudget)) refresh();
    if (widget.checkbox("Adaptive preview queries",mSettings.previewReuse))
    {
        if (mSettings.previewReuse) mSettings.accumulate=false;
        mProgramsDirty=true;refresh();
    }
    if (widget.checkbox("Full material response", mSettings.nativeReceivers)) { mProgramsDirty = true; refresh(); }
}
}
