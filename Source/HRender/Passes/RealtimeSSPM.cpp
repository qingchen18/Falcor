#include "RealtimeSSPM.h"
#include "Scene/Lights/LightCollection.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

using namespace Falcor;
namespace hrender
{
namespace
{
constexpr char kRoot[] = "HRender/Shaders/SSPMRealtime/";
}
RealtimeSSPM::RealtimeSSPM(const Settings& settings) : RenderPass("RealtimeSSPM"), mSettings(settings)
{
    // This renderer never reads radiance from another frame or runs an image denoiser.
    mSettings.accumulate = mSettings.progressive = mSettings.spatial = mSettings.temporal = false;
    mSettings.adaptiveBudget = mSettings.previewReuse = false;
    mSettings.stage = 6;
    if (mSettings.densityInputsOnly || mSettings.density.mode)
        mSettings.fastQueries = mSettings.worldFallback = false;
    mSettings.density.compactRecords = mSettings.density.index != 0 && !mSettings.densityInputsOnly;
    if (settings.cameraPolicy > 4) throw std::invalid_argument("Realtime camera policy must be in [0,4]");
    if (settings.mode > 2 || !(settings.footprintScale > 0.f) || !std::isfinite(settings.footprintScale) ||
        !(settings.footprintMaxRadius > 0.f) || !std::isfinite(settings.footprintMaxRadius))
        throw std::invalid_argument("Invalid realtime footprint settings");
    if (!settings.photonCount || settings.photonCount > 3000000 || settings.stage < 1 || settings.stage > 6 ||
        !(settings.causticRadius > 0.f) || !(settings.globalRadius > 0.f) ||
        !std::isfinite(settings.causticRadius) || !std::isfinite(settings.globalRadius))
        throw std::invalid_argument("RealtimeSSPM budget/stage/radii are invalid");
}
bool RealtimeSSPM::initialize(RenderContext* context, const ResourceManager::SharedPtr& resources)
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
    if (mSettings.density.mode) mpFixedBudget = std::make_unique<FixedBudgetDensity>(resources, mSettings.density);
    for (auto& timer : mTimers) timer = GpuTimer::create(resources->getDevice());
    allocate();
    return true;
}
void RealtimeSSPM::allocate()
{
    const auto d = mpResources->getScreenSize();
    if (!d.x || !d.y) return;
    auto device = mpResources->getDevice();
    mCapacity = uint32_t(std::min<uint64_t>(16000000, uint64_t(mSettings.photonCount) * mSettings.maxBounces));
    mpFastKeys.reset(); mpFastHeads.reset(); mpFastStats.reset();
    mpPilotKeys.reset(); mpPilotHeads.reset();
    mpPhotons = mpResources->createStructuredBuffer(mSettings.density.compactRecords ? 48 : 80, mCapacity);
    mpTerminals = mpResources->createStructuredBuffer(128, d.x * d.y * 2);
    mpQueryStatus = mpResources->createStructuredBuffer(4, d.x * d.y * 2);
    if (mpFixedBudget) mpFixedBudget->allocate(mCapacity);
    else
    {
        mpFootprints = mpResources->createStructuredBuffer(48, mCapacity);
        mpFootprintHeads = mpResources->createStructuredBuffer(4, kHashSize);
        mpScreenHeads = mpResources->createStructuredBuffer(4, std::max(kHashSize, ((d.x + 3) / 4) * ((d.y + 3) / 4)));
        mpWorldHeads = mpResources->createStructuredBuffer(4, kHashSize);
    }
    if (mSettings.stage >= 6 && mSettings.fastQueries)
    {
        mpFastKeys = mpResources->createStructuredBuffer(8, kFastSize);
        mpFastHeads = mpResources->createStructuredBuffer(4, kFastSize);
        mpPilotKeys = mpResources->createStructuredBuffer(8, kHashSize);
        mpPilotHeads = mpResources->createStructuredBuffer(4, kHashSize);
        mpFastStats = mpResources->createStructuredBuffer(48, kHashSize * 8);
    }
    mCaustic[0] = device->createTexture2D(d.x, d.y, ResourceFormat::RGBA32Float, 2, 1, nullptr, ResourceBindFlags::AllColorViews);
    mGlobal[0] = device->createTexture2D(d.x, d.y, ResourceFormat::RGBA32Float, 2, 1, nullptr, ResourceBindFlags::AllColorViews);
    mReset = true;
}
void RealtimeSSPM::setScene(const ref<Scene>& scene)
{
    RenderPass::setScene(scene);
    mDensityRadiusScale = scene && mpFixedBudget ?
        mpFixedBudget->sceneRadiusScale(scene->getSceneBounds().extent(), mSettings.causticRadius, mSettings.globalRadius) : 1.f;
    mProgramsDirty = mLightsDirty = mReset = true;
    mPendingUpdates = IScene::UpdateFlags::None;
}
void RealtimeSSPM::resize(uint32_t width, uint32_t height)
{
    if (width && height && mpResources) allocate();
    refresh();
}
void RealtimeSSPM::refresh() { RenderPass::refresh(); mReset = true; }
void RealtimeSSPM::programs()
{
    auto device = mpResources->getDevice();
    auto defines = mpScene->getSceneDefines();
    defines.add(mpSamples->getDefines());
    defines.add("PAD_RANDOM_NUMBERS", "0");
    defines.add("QUALITY_ENV", mpScene->useEnvLight() ? "1" : "0");
    defines.add("QUALITY_NATIVE_RECEIVERS", mSettings.nativeReceivers ? "1" : "0");
    defines.add("QUALITY_ENABLE_REUSE", "0");
    defines.add("REALTIME_MODE", std::to_string(mSettings.mode));
    defines.add("REALTIME_CAMERA_POLICY", std::to_string(mSettings.cameraPolicy));
    defines.add("REALTIME_DENSITY_RECORDS", mpFixedBudget ? "1" : "0");
    defines.add("REALTIME_COMPACT_RECORDS", mSettings.density.compactRecords ? "1" : "0");
    defines.add("REALTIME_DENSITY_EARLY_ROULETTE", mSettings.density.earlyRoulette ? "1" : "0");
    const bool fast = mSettings.stage >= 6 && mSettings.fastQueries;
    defines.add("QUALITY_FAST_BINS", fast ? "1" : "0");
    auto makeRay = [&](const char* file, ref<Program>& program, ref<RtProgramVars>& vars, bool probePass=false)
    {
        ProgramDesc desc;
        desc.addShaderModules(mpScene->getShaderModules());
        desc.addShaderLibrary(std::string(kRoot) + file);
        desc.addTypeConformances(mpScene->getTypeConformances());
        desc.setShaderModel(ShaderModel::SM6_6);
        desc.setMaxPayloadSize(160).setMaxAttributeSize(mpScene->getRaytracingMaxAttributeSize()).setMaxTraceRecursionDepth(1);
        auto table = RtBindingTable::create(1, 1, mpScene->getGeometryCount());
        table->setRayGen(desc.addRayGen("rayGen"));
        table->setMiss(0, desc.addMiss("miss"));
        table->setHitGroup(0, mpScene->getGeometryIDs(Scene::GeometryType::TriangleMesh), desc.addHitGroup("closestHit", "anyHit"));
        auto rayDefines=defines;
        rayDefines.add("REALTIME_PROBE_PASS",probePass?"1":"0");
        program = Program::create(device, desc, rayDefines);
        vars = RtProgramVars::create(device, program, table);
        mpSamples->bindShaderData(vars->getRootVar());
    };
    makeRay("Camera.rt.slang", mpCameraProgram, mpCameraVars);
    makeRay("Generate.rt.slang", mpPhotonProgram, mpPhotonVars);
    mpProbeProgram.reset();mpProbeVars.reset();mpBuildFootprints.reset();
    if (mSettings.mode==2)
    {
        makeRay("Probe.rt.slang",mpProbeProgram,mpProbeVars,true);
        mpBuildFootprints=ComputePass::create(device,std::string(kRoot)+"BuildFootprints.cs.slang");
    }
    if (!mpFixedBudget)
    {
        ProgramDesc gather;
        gather.addShaderModules(mpScene->getShaderModules());
        gather.addShaderLibrary(std::string(kRoot) + (fast ? "GatherFast.cs.slang" : "Gather.cs.slang")).csEntry("main");
        gather.addTypeConformances(mpScene->getTypeConformances());
        mpGather = ComputePass::create(device, gather, defines);
        mpSamples->bindShaderData(mpGather->getRootVar());
    }
    mpBuildFast = fast ? ComputePass::create(device, std::string(kRoot) + "BuildFast.cs.slang") : nullptr;
    mpCompose = ComputePass::create(device, std::string(kRoot) + "Compose.cs.slang");
    mProgramsDirty = false;
}
void RealtimeSSPM::lights(RenderContext* context)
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
    if (sources.size() * 2 > 3000000) FALCOR_THROW("RealtimeSSPM has too many emitters");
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
    std::vector<uint32_t> ordinals(samples.size(), 0u);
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
            std::fill_n(samples.begin() + cursor, q[f], encoded);
            std::iota(ordinals.begin() + cursor, ordinals.begin() + cursor + q[f], 0u);
            cursor += q[f];
        }
        if (s.id < 0) aq[-s.id - 1] = q; else eq[s.id - 1] = q;
        mSources.push_back({{"source", s.id}, {"fold0", q.x}, {"fold1", q.y}});
    }
    if (!mpFixedBudget)
    {
        mpFirstReceivers=mpResources->createStructuredBuffer(8,uint32_t(samples.size()));
        mpProbeHits=mpResources->createStructuredBuffer(48,uint32_t(samples.size())*2);
    }
    mpEmissionOrdinals = mpResources->getDevice()->createTexture2D(mDispatch.x, mDispatch.y, ResourceFormat::R32Uint, 1, 1, ordinals.data());
    mpLightSamples = mpResources->getDevice()->createTexture2D(mDispatch.x, mDispatch.y, ResourceFormat::R32Int, 1, 1, samples.data());
    mpAnalyticQuotas = mpResources->createStructuredBuffer(8, uint32_t(aq.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, aq.data());
    mpEmissiveQuotas = mpResources->createStructuredBuffer(8, uint32_t(eq.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, eq.data());
    mLightsDirty = false;
    ++mSourceRebuilds;
}
void RealtimeSSPM::bindCommon(const ShaderVar& var)
{
    if (var.hasMember("gScene")) mpScene->bindShaderData(var["gScene"]);
    auto cb = var["QualityCB"];
    cb["screenDim"] = mpResources->getScreenSize();
    cb["viewProj"] = mpResources->getFrameState().viewProjection;
    cb["prevViewProj"] = mpResources->getFrameState().previousViewProjection;
    cb["epoch"] = mEpoch + mSettings.sampleOffset;
    cb["historySamples"] = 0u;
    cb["historyEpoch"] = mHistoryEpoch;
    cb["seed"] = mSettings.seed;
    cb["capacity"] = mCapacity;
    cb["maxBounces"] = mSettings.maxBounces;
    cb["stage"] = mSettings.stage;
    cb["queryMode"] = mQueryMode;
    float scale = mSettings.progressive && mSettings.stage >= 3 && !mCameraMoved ? std::pow(float(mHistorySamples + 1), -1.f / 6.f) : 1.f;
    cb["radiusC"] = mSettings.causticRadius * scale * mDensityRadiusScale;
    cb["radiusG"] = mSettings.globalRadius * scale * mDensityRadiusScale;
    cb["cellSize"] = mSettings.globalRadius;
    cb["fastCellSize"] = std::clamp(mSettings.causticRadius * scale * .5f, .0075f, .0125f);
    cb["pilotCellSize"] = std::max(.015f, mSettings.causticRadius);
    cb["splitCamera"] = mSettings.cameraPolicy == 0 && mSettings.splitCamera;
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
    cb["historyAvailable"] = false;
    cb["footprintScale"] = mSettings.footprintScale;
    cb["footprintMaxRadius"] = mSettings.footprintMaxRadius;
    cb["emissionCount"] = mAllocated;
}
void RealtimeSSPM::execute(RenderContext* context)
{
    if (!mpScene) return;
    mHistorySamples = 0;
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
        if (!mpFixedBudget)
        {
            context->clearUAV(mpFootprintHeads->getUAV().get(), uint4(0xffffffffu));
            context->clearUAV(mpScreenHeads->getUAV().get(), uint4(0xffffffffu));
            context->clearUAV(mpWorldHeads->getUAV().get(), uint4(0xffffffffu));
        }
        if (mpFastKeys)
        {
            context->clearUAV(mpFastKeys->getUAV().get(), uint4(0));
            context->clearUAV(mpFastHeads->getUAV().get(), uint4(0xffffffffu));
            context->clearUAV(mpPilotKeys->getUAV().get(), uint4(0));
            context->clearUAV(mpPilotHeads->getUAV().get(), uint4(0xffffffffu));
        }
        auto bindPhoton=[&](const ShaderVar& photon)
        {
            bindCommon(photon);
            photon["QualityCB"]["epoch"]=mPhotonEpoch+mSettings.sampleOffset;
            auto bind=[&](const char* name,const auto& resource) { if (photon.hasMember(name)) photon[name]=resource; };
            bind("gLightSample",mpLightSamples);bind("gEmissionOrdinals",mpEmissionOrdinals);
            bind("gAnalyticQuotas",mpAnalyticQuotas);bind("gEmissiveQuotas",mpEmissiveQuotas);
            bind("gPhotons",mpPhotons);bind("gFootprints",mpFootprints);
            bind("gFirstReceivers",mpFirstReceivers);bind("gProbeHits",mpProbeHits);
            bind("gScreenHeads",mpScreenHeads);bind("gWorldHeads",mpWorldHeads);
            bind("gCounters",mpCounters);bind("gFailure",mpFailure);
            bind("gFastKeys",mpFastKeys);bind("gFastHeads",mpFastHeads);
            bind("gPilotKeys",mpPilotKeys);bind("gPilotHeads",mpPilotHeads);
        };
        bindPhoton(mpPhotonVars->getRootVar());
        if (mAllocated) mpScene->raytrace(context,mpPhotonProgram.get(),mpPhotonVars,uint3(mDispatch,1));
        if (mpProbeVars && mAllocated)
        {
            context->uavBarrier(mpFirstReceivers.get());
            bindPhoton(mpProbeVars->getRootVar());
            mpScene->raytrace(context,mpProbeProgram.get(),mpProbeVars,uint3(mDispatch,2));
            context->uavBarrier(mpProbeHits.get());
            auto fp=mpBuildFootprints->getRootVar();bindCommon(fp);
            fp["gPhotons"]=mpPhotons;fp["gFirstReceivers"]=mpFirstReceivers;fp["gProbeHits"]=mpProbeHits;
            fp["gFootprints"]=mpFootprints;fp["gFootprintHeads"]=mpFootprintHeads;
            fp["gCounters"]=mpCounters;
            if (fp.hasMember("gFailure")) fp["gFailure"]=mpFailure;
            mpBuildFootprints->execute(context,mAllocated,1);
        }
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
    if (mSettings.densityInputsOnly && !mpFixedBudget)
    {
        mpResources->clearTexture(context, mpResources->getTexture("finalOutput"), float4(0));
        ++mEpoch;
        return;
    }
    if (mpFixedBudget)
        mpFixedBudget->build(context, mpPhotons, mpTerminals, mpCounters, mpFailure,
            mSettings.causticRadius * mDensityRadiusScale, mSettings.globalRadius * mDensityRadiusScale);
    mTimers[2]->begin();
    if (mpFixedBudget)
        mpFixedBudget->gather(context, mSettings.seed, mEpoch + mSettings.sampleOffset, mpQueryStatus, mCaustic[0], mGlobal[0]);
    else
    {
        mQueryMode = 0u;
        auto gather = mpGather->getRootVar(); bindCommon(gather);
        gather["gTerminals"] = mpTerminals; gather["gPhotons"] = mpPhotons;
        if (gather.hasMember("gFootprints")) gather["gFootprints"] = mpFootprints;
        if (gather.hasMember("gFootprintHeads")) gather["gFootprintHeads"] = mpFootprintHeads;
        gather["gScreenHeads"] = mpScreenHeads; gather["gWorldHeads"] = mpWorldHeads;
        gather["gCounters"] = mpCounters;
        gather["gQueryStatus"] = mpQueryStatus;
        gather["gFailure"] = mpFailure;
        if (mpFastKeys)
        {
            gather["gFastKeys"] = mpFastKeys; gather["gFastHeads"] = mpFastHeads; gather["gFastStats"] = mpFastStats;
            gather["gPilotKeys"] = mpPilotKeys; gather["gPilotHeads"] = mpPilotHeads;
        }
        gather["gCaustic"] = mCaustic[0]; gather["gGlobal"] = mGlobal[0];
        gather["gDiagnostic"] = mpResources->getTexture("qualityDiagnostic");
        mpGather->execute(context, uint3(mpResources->getScreenSize(), 2));
    }
    mTimers[2]->end();
    // Deliberately no reconstruction dispatch or radiance history resources.
    mTimers[3]->begin();mTimers[3]->end();
    mTimers[4]->begin();
    if (mSettings.density.roi.z)
        mpResources->clearTexture(context, mpResources->getTexture("finalOutput"), float4(0));
    else
    {
        auto var = mpCompose->getRootVar(); bindCommon(var);
        var["gTerminals"] = mpTerminals;
        var["gQueryStatus"] = mpQueryStatus;
        var["gDiagnostic"] = mpResources->getTexture("qualityDiagnostic");
        var["gCaustic"] = mCaustic[0];var["gGlobal"] = mGlobal[0];
        var["gBatchCaustic"] = mpResources->getTexture("qualityBatchCaustic");
        var["gBatchGlobal"] = mpResources->getTexture("qualityBatchGlobal");
        var["gRaw"] = mpResources->getTexture("qualityRaw");
        var["gOutput"] = mpResources->getTexture("finalOutput");
        var["gOutputCaustic"] = mpResources->getTexture("qualityCaustic");
        var["gOutputGlobal"] = mpResources->getTexture("qualityGlobal");
        mpCompose->execute(context, uint3(mpResources->getScreenSize(), 1));
    }
    mTimers[4]->end();
    for (auto& timer : mTimers) timer->resolve();
    ++mEpoch;
    mReconstructedLastFrame = false;
    mReset = false; mLastView = view;
    acknowledgeRefresh();
}
nlohmann::ordered_json RealtimeSSPM::writeDensityInputs(RenderContext* context, const std::filesystem::path& directory) const
{
    const auto counters = context->readBuffer<uint32_t>(mpCounters.get());
    const auto failures = context->readBuffer<uint32_t>(mpFailure.get());
    const uint32_t stored = counters[1];
    const bool valid = mEpoch == 1 && counters[0] == mSettings.photonCount && stored <= mCapacity &&
        counters[2] == 0 && counters[20] == 0 && failures[0] == 0;
    if (valid)
    {
        std::filesystem::create_directories(directory);
        const auto photons = directory / "photons.bin";
        const auto terminals = directory / "terminals.bin";
        if (std::filesystem::exists(photons) || std::filesystem::exists(terminals))
            FALCOR_THROW("Density input captures require new output files");
        auto writeRecords = [&](const ref<Buffer>& buffer, size_t count, const std::filesystem::path& path)
        {
            std::ofstream output(path, std::ios::binary);
            constexpr size_t kChunkBytes = 16 * 1024 * 1024;
            const size_t size = count * buffer->getStructSize();
            for (size_t offset = 0; offset < size; offset += kChunkBytes)
            {
                const auto bytes = mpResources->readBuffer(context, buffer, offset, std::min(kChunkBytes, size - offset));
                output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
                if (!output) FALCOR_THROW("Failed to write density input capture");
            }
            output.close();
            if (!output) FALCOR_THROW("Failed to close density input capture");
        };
        writeRecords(mpPhotons, stored, photons);
        writeRecords(mpTerminals, mpTerminals->getElementCount(), terminals);
    }
    return {{"valid", valid}, {"densityInputSchema", 1}, {"emitted", counters[0]}, {"stored", stored},
        {"causticRecords", counters[3]}, {"globalRecords", counters[4]}, {"recordOverflow", counters[2]},
        {"nonfinite", counters[20]}, {"stickyFailureBits", failures[0]}, {"validTerminalEvents", counters[18]},
        {"maxBounces", mSettings.maxBounces}, {"radiusC", mSettings.causticRadius * mDensityRadiusScale},
        {"radiusG", mSettings.globalRadius * mDensityRadiusScale},
        {"seed", mSettings.seed}, {"sampleOffset", mSettings.sampleOffset}, {"cameraPolicy", mSettings.cameraPolicy},
        {"photonStride", mpPhotons->getStructSize()}, {"terminalStride", mpTerminals->getStructSize()},
        {"terminalLayers", 2}, {"sourceAllocations", mSources}, {"imageDenoisingExecuted", false}, {"radianceHistoryRead", false}};
}
void RealtimeSSPM::recordTimings()
{
    nlohmann::ordered_json timing = {{"frame", mEpoch}, {"cameraMs", mTimers[0]->getElapsedTime()},
        {"generationMs", mTimers[1]->getElapsedTime()}, {"gatherMs", mTimers[2]->getElapsedTime()},
        {"reconstructionMs", mTimers[3]->getElapsedTime()}, {"composeMs", mTimers[4]->getElapsedTime()}};
    if (mpFixedBudget) mpFixedBudget->appendTimings(timing);
    if (mTimings.size() < 10000) mTimings.push_back(timing);
}
nlohmann::ordered_json RealtimeSSPM::readReport(RenderContext* context)
{
    if (mpFixedBudget)
    {
        const auto counters = context->readBuffer<uint32_t>(mpCounters.get());
        const uint32_t failure = context->readBuffer<uint32_t>(mpFailure.get()).front();
        auto report = mpFixedBudget->readReport(context);
        report["sceneRadiusScale"] = mDensityRadiusScale;
        report["valid"] = failure == 0 && counters[0] == mSettings.photonCount && report["indexedPhotons"] == counters[1];
        report["stickyFailureBits"] = failure;
        report["failureMask"] = {{"photonCapacity", 1}, {"nonfiniteTrace", 4}, {"binHashOrCoordinates", 8},
            {"unsupportedWaveSize", 16}, {"nonfiniteBin", 32}, {"choiceCapacity", 64}, {"groupCapacity", 128}, {"nonfiniteEstimate", 256},
            {"parentHash", 512}, {"localRangeCapacity", 1024}, {"cohortExtent", 2048}};
        report["recordOverflow"] = counters[2];
        report["emitted"] = counters[0];
        report["stored"] = counters[1];
        report["maxBounces"] = mSettings.maxBounces;
        report["cameraPolicy"] = mSettings.cameraPolicy;
        report["cameraTraceSegments"] = counters[47];
        report["photonRecordStride"] = mpPhotons->getStructSize();
        report["photonRecordAllocationBytes"] = mpPhotons->getSize();
        report["imageDenoisingExecuted"] = false;
        report["radianceHistoryRead"] = false;
        report["stageGpuTimingFrames"] = mTimings;
        return report;
    }
    if (mFootprintProbe.is_null())
    {
        auto probe=ComputePass::create(mpResources->getDevice(),std::string(kRoot)+"FootprintProbe.cs.slang");
        auto results=mpResources->createStructuredBuffer(16,4);
        probe->getRootVar()["gProbeResults"]=results;
        probe->execute(context,4,1);
        auto data=mpResources->readBuffer(context,results);
        std::array<float4,4> actual;
        std::memcpy(actual.data(),data.data(),sizeof(actual));
        bool passed=true;
        auto cases=nlohmann::ordered_json::array();
        for (uint32_t i=0;i<actual.size();++i)
        {
            const auto v=actual[i];
            bool valid=std::isfinite(v.x)&&std::isfinite(v.y)&&std::isfinite(v.z)&&std::isfinite(v.w);
            valid=valid && std::abs(v.x-(i==3?0.f:1.f))<.002f &&
                std::abs(v.y-(i==3?0.f:1.f))<1e-5f && std::abs(v.z-(i==3?0.f:.25f))<1e-4f && v.w==0.f;
            passed=passed&&valid;
            cases.push_back({{"case",i},{"integral",v.x},{"normalizedPeak",v.y},{"quarterWeight",v.z},{"outside",v.w},{"passed",valid}});
        }
        mFootprintProbe={{"passed",passed},{"cases",cases},{"scope","GPU kernel integrated on independent receiver-space grid; unit, rotated, skewed, degenerate footprints"}};
    }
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
        "temporalAccepted", "temporalRejected", "interpolatedQueries", "detailFallbackQueries", "completeQueries", "fixedCameraEvents",
        "acceptedCausticHigh", "acceptedGlobalHigh", "candidateVisitsHigh", "footprintsBuilt", "footprintsRejected",
        "probeRaySegments", "mainRaySegments", "footprintsClamped", "footprintContributions", "footprintVisits", "cameraRaySegments"};
    auto counts = nlohmann::ordered_json::object();
    for (uint32_t i = 0; i < kCounterCount; ++i) counts[names[i]] = counters[i];
    counts["candidateVisits"] = uint64_t(counters[6]) + (uint64_t(counters[39]) << 32);
    counts["acceptedCaustic"] = uint64_t(counters[22]) + (uint64_t(counters[37]) << 32);
    counts["acceptedGlobal"] = uint64_t(counters[23]) + (uint64_t(counters[38]) << 32);
    const uint32_t queued=0;
    const bool queryAccounting = uint64_t(counters[35]) == counters[18] && counters[33]==0u;
    const auto d = mpResources->getScreenSize();
    const uint64_t owned = uint64_t(mCapacity) * (80 + 48) + uint64_t(kHashSize) * 4 + uint64_t(mDispatch.x) * mDispatch.y * (4 + 8 + 48 * 2) + uint64_t(d.x) * d.y * ((128 + 4) * 2 + 16 * 11) +
        uint64_t(std::max(kHashSize, ((d.x+3)/4) * ((d.y+3)/4)) + kHashSize) * 4 +
        (mpFastKeys ? uint64_t(kFastSize) * 12 + uint64_t(kHashSize) * (12 + 48 * 8) : 0);
    return {{"realtimeMode",mSettings.mode},{"sampleOffset",mSettings.sampleOffset},
        {"cameraPolicy",mSettings.cameraPolicy},
        {"cameraPolicyName",mSettings.cameraPolicy==4 ? "preferred-transmission-fresnel-tail" : mSettings.cameraPolicy==3 ? "ideal-transmission-single" : mSettings.cameraPolicy==1 ? "legacy-bsdf-single" : mSettings.cameraPolicy==2 ? "native-bsdf-single" : "original-two-path"},
        {"cameraPathBudget",mSettings.cameraPolicy==0 || mSettings.cameraPolicy==4 ? 2 : 1},
        {"cameraApproximation",mSettings.cameraPolicy==3 ? "pure Standard non-thin delta dielectric: retain weighted transmission and TIR reflection; omit non-TIR camera reflection; all other materials native" : mSettings.cameraPolicy==1 ? "legacy fixed lobe choices and legacy throughput conventions" : "none added"},
        {"photonSamplingPolicy","native; unchanged by camera policy"},
        {"footprintScale",mSettings.footprintScale},{"footprintMaxRadius",mSettings.footprintMaxRadius},
        {"radianceHistoryRead",false},{"imageDenoisingExecuted",false},{"temporalAccumulationExecuted",false},
        {"realtimeContract","current-frame photon estimate only; mode 2 includes two finite-difference probe paths per eligible source sample; no radiance reuse"},
        {"version", 8}, {"stage", mSettings.stage}, {"cameraEpoch", mEpoch}, {"photonEpoch", mPhotonEpoch},
        {"historyEpoch", mHistoryEpoch}, {"historySamples", 0}, {"cumulativeEmitted", mTotalEmitted},
        {"filmSampling", "none; fresh camera and photon samples each frame"},
        {"allocatedPhotons", mAllocated}, {"capacity", mCapacity}, {"sourceAllocations", mSources},
        {"sourceAllocationBuilds", mSourceRebuilds},
        {"sourceCacheContract", "cache only emitter/fold quotas and launch indices; trace fresh photons each batch; invalidate on emitter, budget or relevant geometry changes"},
        {"radiusC", mSettings.causticRadius}, {"radiusG", mSettings.globalRadius}, {"splitCamera", mSettings.cameraPolicy == 0 && mSettings.splitCamera},
        {"jitter", mSettings.jitter}, {"progressive", mSettings.progressive}, {"accumulate", mSettings.accumulate},
        {"spatial", mSettings.spatial}, {"temporal", mSettings.temporal}, {"anisotropic", mSettings.anisotropic},
        {"historyAgeContract", "no history allocation or dispatch; diagnostic alpha is zero"},
        {"previewReuseRequested",mSettings.previewReuse},{"previewReuseExecuted",mPreviewExecuted},
        {"querySlotAccountingComplete",queryAccounting},
        {"queuedDetailQueries",queued},
        {"previewContract","no query interpolation in the realtime renderer"},
        {"worldFallback", mSettings.worldFallback}, {"nativeReceivers", mSettings.nativeReceivers},
        {"fastQueries", bool(mpFastKeys)}, {"fastQueryContract", "exact cell moments for pilot interiors; original photons for boundaries and numerator; complete reference fallback on hash overflow"},
        {"adaptiveBudget", false}, {"budgetPolicy", "fixed source-normalized primary photon quotas; mode 2 probe rays are additional and explicitly counted"},
        {"stickyFailureBits", failures},
        {"diagnosticMaskBits", {{"environmentMiss",1},{"bsdfTermination",2},{"totalInternalReflectionZeroBranch",4},
            {"screenCoverageMissing",8},{"zeroPhotonEstimate",16},{"cameraDepthLimit",32},{"nonfinite",64},{"queryOverflow",128},{"adaptiveInterpolation",256}}},
        {"estimator", mSettings.mode==2 ? "normalized first-receiver finite-difference footprints with cross-fitted surface-kernel fallback" : "continuous primitive-clipped tent; cross-fitted shape"},
        {"progressiveContract", "disabled; each output is one current-frame photon estimate"},
        {"footprintKernelProbe",mFootprintProbe},
        {"kernelAreaProbe",mKernelProbe},
        {"nrdExecuted", false}, {"declaredOwnedBytesEstimate", owned}, {"counters", counts}, {"stageGpuTimingFrames", mTimings},
        {"valid", queryAccounting && failures == 0 && counters[2] == 0 && counters[16] == 0 && counters[20] == 0 &&
            mKernelProbe["passed"].get<bool>() && mFootprintProbe["passed"].get<bool>()}};
}
void RealtimeSSPM::renderUI(Gui::Widgets& widget)
{
    widget.text(fmt::format("Realtime SSPM | mode {} | {} photons/frame",mSettings.mode,mAllocated));
    widget.text("Single frame | no NRD | no image filtering | no radiance history");
    if (mpFixedBudget)
        widget.text(mSettings.density.index ? "Fixed budget / local photon ranges" : "Fixed budget / S1");
    else
    {
        const Gui::DropdownList modes={{0,"RT1 / R20 raw control"},{1,"RT2 / stratified control"},{2,"RT2 / photon footprints"}};
        if (widget.dropdown("Estimator",modes,mSettings.mode)) { mProgramsDirty=true;refresh(); }
    }
    const Gui::DropdownList cameras={{0,"Original two-path control"},{1,"Legacy BSDF / single path"},{2,"Native BSDF / single path"},{3,"Ideal transmission / single path"},{4,"Transmission + weighted Fresnel path"}};
    if (widget.dropdown("Camera sampling",cameras,mSettings.cameraPolicy)) { mProgramsDirty=true;refresh(); }
    if (mSettings.cameraPolicy==1) widget.text("Legacy camera approximation; photon sampling remains native");
    if (mSettings.cameraPolicy==3) widget.text("Transparent camera approximation; transmission + TIR, other reflection omitted");
}
}
