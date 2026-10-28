#include "RTPM.h"
#include "Core/Program/RtBindingTable.h"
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
RTPM::RTPM() : RTPM(Config{}) {}
RTPM::RTPM(Config config) : RenderPass("RTPM"), mConfig(config) { validateConfig(config); }

void RTPM::validateConfig(const Config& c) const
{
    if (c.maxBounces == 0 || c.maxBounces > 64 || c.samplingMode > 2 ||
        !std::isfinite(c.causticRadius) || !std::isfinite(c.globalRadius) ||
        c.causticRadius <= 0.f || c.globalRadius <= 0.f ||
        !(c.globalRejection > 0.f && c.globalRejection <= 1.f) ||
        !std::isfinite(c.emissiveScale) || c.emissiveScale < 0.f ||
        !std::isfinite(c.roughnessCutoff) || c.roughnessCutoff < 0.f || c.roughnessCutoff > 1.f ||
        c.maxStoredPhotons < 1024 || uint64_t(c.photonCount) * c.maxBounces > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Invalid RTPM configuration or photon-counter overflow risk.");
    if (uint64_t(c.causticCapacity) + c.globalCapacity > c.maxStoredPhotons)
        throw std::invalid_argument("Explicit photon capacities exceed the RTPM storage budget.");
    const uint64_t initial = alignCapacity(c.causticCapacity ? c.causticCapacity : std::max(512u, c.photonCount / 4)) +
        uint64_t(alignCapacity(c.globalCapacity ? c.globalCapacity : std::max(512u, c.photonCount / 2)));
    if (initial > c.maxStoredPhotons) throw std::invalid_argument("Rounded photon capacities exceed the RTPM storage budget.");
}

uint32_t RTPM::alignCapacity(uint64_t count)
{
    const uint64_t aligned = std::max<uint64_t>(512, (count + 511) / 512 * 512);
    if (aligned > std::numeric_limits<uint32_t>::max()) throw std::out_of_range("Photon capacity is too large.");
    return static_cast<uint32_t>(aligned);
}

bool RTPM::initialize(RenderContext* context, const ResourceManager::SharedPtr& resources)
{
    if (!RenderPass::initialize(context, resources)) return false;
    mpPhotonAS = std::make_unique<PhotonAccelerationStructure>(resources->getDevice());
    mpSamples = SampleGenerator::create(resources->getDevice(), SAMPLE_GENERATOR_UNIFORM);
    mpCounters = resources->createStructuredBuffer(sizeof(uint32_t), 2);
    for (const char* name : {"gPhotonImage", "gSpecularRadianceHitDist"})
        if (resources->requestTextureResource(name) < 0) throw std::runtime_error("RTPM texture contract mismatch.");
    allocateScreenResources();
    return true;
}

void RTPM::setScene(const ref<Scene>& scene)
{
    RenderPass::setScene(scene);
    mpGenerateProgram.reset(); mpGenerateVars.reset(); mpCollectProgram.reset(); mpCollectVars.reset();
    mpPostProcess.reset(); mpLightSample.reset();
    mNeedGeneration = true; mFrameCount = 0; mStatistics.valid = false;
}

void RTPM::setConfig(Config config)
{
    validateConfig(config);
    mConfig = config;
    mNeedGeneration = true; mFrameCount = 0; mStatistics.valid = false;
    mpLightSample.reset();
    refresh();
}

void RTPM::resize(uint32_t width, uint32_t height)
{
    RenderPass::resize(width, height);
    mHaveScreenResources = false; mNeedGeneration = true; mFrameCount = 0;
}

void RTPM::allocateScreenResources()
{
    const auto dim = mpResources->getScreenSize();
    if (dim.x == 0 || dim.y == 0) return;
    mpRadianceHalf = mpResources->getDevice()->createTexture2D((dim.x + 1) / 2, (dim.y + 1) / 2,
        ResourceFormat::RGBA32Float, 1, 1, nullptr, ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    mpRadianceHalf->setName("RTPM.halfResolutionRadiance");
    // The pass owns this size and recreates it on resize; consumers see the actual contract.
    mpResources->manageTextureResource("gRadiance2x", mpRadianceHalf);
    mHaveScreenResources = true;
}

void RTPM::allocateMap(RenderContext* context, uint32_t slot, uint32_t capacity)
{
    auto& map = mMaps.at(slot);
    capacity = alignCapacity(capacity);
    if (map.capacity == capacity && map.aabbs) return;
    // Old AS instances and prior consumers can still refer to these resources.
    if (map.aabbs) context->submit(true);
    auto device = mpResources->getDevice();
    map.aabbs = device->createStructuredBuffer(PhotonAccelerationStructure::kAabbStride, capacity);
    map.flux = device->createTexture2D(capacity / 512, 512, ResourceFormat::RGBA32Float, 1, 1, nullptr,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    map.direction = device->createTexture2D(capacity / 512, 512, ResourceFormat::RGBA32Float, 1, 1, nullptr,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    map.capacity = capacity;
    map.aabbs->setName("RTPM.AABB." + std::to_string(slot));
    map.flux->setName("RTPM.flux." + std::to_string(slot));
    map.direction->setName("RTPM.direction." + std::to_string(slot));
    mStatistics.capacities[slot] = capacity;
}

void RTPM::createPrograms()
{
    const auto device = mpResources->getDevice();
    auto defines = mpScene->getSceneDefines();
    defines.add(mpSamples->getDefines());
    ProgramDesc gen;
    gen.addShaderModules(mpScene->getShaderModules());
    gen.addShaderLibrary("HRender/Shaders/RTPM/Generate.rt.slang");
    gen.setMaxPayloadSize(96).setMaxAttributeSize(8).setMaxTraceRecursionDepth(1);
    gen.addTypeConformances(mpScene->getTypeConformances());
    auto genSbt = RtBindingTable::create(1, 1, mpScene->getGeometryCount());
    genSbt->setRayGen(gen.addRayGen("rayGen"));
    genSbt->setMiss(0, gen.addMiss("miss"));
    genSbt->setHitGroup(0, mpScene->getGeometryIDs(Scene::GeometryType::TriangleMesh), gen.addHitGroup("closestHit", "anyHit"));
    mpGenerateProgram = Program::create(device, gen, defines);
    mpGenerateVars = RtProgramVars::create(device, mpGenerateProgram, genSbt);
    mpSamples->bindShaderData(mpGenerateVars->getRootVar());

    ProgramDesc gather;
    gather.addShaderModules(mpScene->getShaderModules());
    gather.addShaderLibrary("HRender/Shaders/RTPM/Collect.rt.slang");
    gather.setMaxPayloadSize(64).setMaxAttributeSize(8).setMaxTraceRecursionDepth(1);
    gather.addTypeConformances(mpScene->getTypeConformances());
    auto gatherSbt = RtBindingTable::create(1, 1, 1);
    gatherSbt->setRayGen(gather.addRayGen("rayGen"));
    gatherSbt->setMiss(0, gather.addMiss("miss"));
    gatherSbt->setHitGroup(0, 0, gather.addHitGroup("", "anyHit", "intersection"));
    mpCollectProgram = Program::create(device, gather, defines);
    mpCollectVars = RtProgramVars::create(device, mpCollectProgram, gatherSbt);
    mpSamples->bindShaderData(mpCollectVars->getRootVar());
    mpPostProcess = ComputePass::create(device, "HRender/Shaders/RTPM/PostProcess.cs.slang", "main");
}

bool RTPM::prepareLights(RenderContext* context)
{
    auto device = mpResources->getDevice();
    const auto& active = mpScene->getActiveAnalyticLights();
    std::vector<uint32_t> analytic;
    if (mpScene->useAnalyticLights())
        for (uint32_t i = 0; i < active.size(); ++i)
            if (active[i]->getType() == LightType::Point && active[i]->getPower() > 0.f) analytic.push_back(i);
    const auto& collection = mpScene->getLightCollection(context);
    const auto& triangles = collection->getMeshLightTriangles(context);
    std::vector<uint32_t> emitting;
    std::set<uint32_t> meshIds;
    double totalFlux = 0.;
    if (mConfig.emissiveScale > 0.f && mpScene->useEmissiveLights())
        for (uint32_t i = 0; i < triangles.size(); ++i)
            if (std::isfinite(triangles[i].flux) && triangles[i].flux > 0.f && triangles[i].area > 0.f)
            { emitting.push_back(i); meshIds.insert(triangles[i].lightIdx); totalFlux += triangles[i].flux; }

    mStatistics.noLights = analytic.empty() && emitting.empty();
    const uint32_t requested = mStatistics.noLights ? 0 : mConfig.photonCount;
    std::vector<uint32_t> analyticCounts(std::max<size_t>(1, active.size()), 0);
    std::vector<uint32_t> triangleCounts(std::max<size_t>(1, triangles.size()), 0);
    std::vector<int32_t> assignments;
    assignments.reserve(requested);
    // Retain the old analytic/mesh-light budget split, while preserving the real
    // compact analytic index and raw triangle index instead of conflating them.
    const uint32_t meshLights = static_cast<uint32_t>(meshIds.size());
    uint32_t analyticBudget = analytic.empty() ? 0 : emitting.empty() ? requested :
        static_cast<uint32_t>(uint64_t(requested) * analytic.size() / (analytic.size() + meshLights));
    for (uint32_t i = 0; i < analyticBudget; ++i)
    {
        const uint32_t light = analytic[i % analytic.size()];
        assignments.push_back(-static_cast<int32_t>(light + 1));
        ++analyticCounts[light];
    }
    const uint32_t emissiveBudget = requested - analyticBudget;
    uint32_t allocated = 0;
    if (!emitting.empty())
    {
        for (uint32_t triangle : emitting)
        {
            triangleCounts[triangle] = static_cast<uint32_t>(emissiveBudget * double(triangles[triangle].flux) / totalFlux);
            allocated += triangleCounts[triangle];
        }
        for (uint32_t i = 0; allocated < emissiveBudget; ++i, ++allocated)
            ++triangleCounts[emitting[i % emitting.size()]];
        for (uint32_t triangle : emitting)
            assignments.insert(assignments.end(), triangleCounts[triangle], static_cast<int32_t>(triangle + 1));
    }
    mStatistics.emittedPhotons = static_cast<uint32_t>(assignments.size());
    mDispatch = {std::max(1u, (mStatistics.emittedPhotons + 511) / 512), 512};
    assignments.resize(size_t(mDispatch.x) * mDispatch.y, 0);
    mpLightSample = device->createTexture2D(mDispatch.x, mDispatch.y, ResourceFormat::R32Int, 1, 1,
        assignments.data(), ResourceBindFlags::ShaderResource);
    mpPhotonsPerTriangle = device->createStructuredBuffer(sizeof(uint32_t), static_cast<uint32_t>(triangleCounts.size()),
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, triangleCounts.data());
    mpPhotonsPerLight = device->createStructuredBuffer(sizeof(uint32_t), static_cast<uint32_t>(analyticCounts.size()),
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, analyticCounts.data());
    return mStatistics.emittedPhotons != 0;
}

bool RTPM::generate(RenderContext* context)
{
    mStatistics.valid = false; mStatistics.overflow = false; mStatistics.dropped = {}; mStatistics.generationAttempts = 0;
    const bool lights = prepareLights(context);
    const bool retainCapacity = uint64_t(mMaps[0].capacity) + mMaps[1].capacity <= mConfig.maxStoredPhotons;
    allocateMap(context, 0, mConfig.causticCapacity ? mConfig.causticCapacity :
        std::max({512u, mConfig.photonCount / 4, retainCapacity ? mMaps[0].capacity : 0u}));
    allocateMap(context, 1, mConfig.globalCapacity ? mConfig.globalCapacity :
        std::max({512u, mConfig.photonCount / 2, retainCapacity ? mMaps[1].capacity : 0u}));
    const auto shoot = [&]()
    {
        ++mStatistics.generationAttempts;
        context->clearUAV(mpCounters->getUAV().get(), uint4(0));
        if (!lights) { mStatistics.counts = {}; return; }
        auto root = mpGenerateVars->getRootVar();
        auto cb = root["CB"];
        cb["gFrameCount"] = mFrameCount; cb["gSeed"] = mConfig.seed;
        cb["gMaxRecursion"] = mConfig.maxBounces;
        cb["gCausticRadius"] = mConfig.causticRadius; cb["gGlobalRadius"] = mConfig.globalRadius;
        cb["gGlobalRejection"] = mConfig.globalRejection; cb["gEmissiveScale"] = mConfig.emissiveScale;
        cb["gSpecRoughCutoff"] = mConfig.roughnessCutoff; cb["gSamplingMode"] = mConfig.samplingMode;
        cb["gMultiDiffuseCaustic"] = uint32_t(mConfig.multiDiffuseCaustic);
        cb["gCapacity"] = uint2(mMaps[0].capacity, mMaps[1].capacity);
        root["gLightSample"] = mpLightSample; root["gNumPhotonsPerEmissive"] = mpPhotonsPerTriangle;
        root["gNumPhotonsPerLight"] = mpPhotonsPerLight; root["gPhotonCounter"] = mpCounters;
        for (uint32_t i = 0; i < 2; ++i)
        { root["gPhotonAABB"][i] = mMaps[i].aabbs; root["gPhotonFlux"][i] = mMaps[i].flux; root["gPhotonDir"][i] = mMaps[i].direction; }
        mpScene->raytrace(context, mpGenerateProgram.get(), mpGenerateVars, uint3(mDispatch, 1));
        context->uavBarrier(mpCounters.get());
        context->readBuffer(mpCounters.get(), mStatistics.counts.data(), 0, sizeof(mStatistics.counts));
    };
    shoot();
    bool retry = false;
    uint64_t newTotalCapacity = 0;
    std::array<uint32_t, 2> newCapacity = {mMaps[0].capacity, mMaps[1].capacity};
    for (uint32_t i = 0; i < 2; ++i)
    {
        if (mStatistics.counts[i] > mMaps[i].capacity)
        {
            const bool automatic = i == 0 ? mConfig.causticCapacity == 0 : mConfig.globalCapacity == 0;
            if (automatic) { newCapacity[i] = alignCapacity(uint64_t(mStatistics.counts[i]) * 11 / 10 + 1); retry = true; }
        }
        newTotalCapacity += newCapacity[i];
    }
    if (retry && newTotalCapacity <= mConfig.maxStoredPhotons)
    {
        for (uint32_t i = 0; i < 2; ++i) allocateMap(context, i, newCapacity[i]);
        shoot(); // Same frame/seed and scene; the second pass fills every counted slot.
    }
    for (uint32_t i = 0; i < 2; ++i)
    {
        mStatistics.dropped[i] = mStatistics.counts[i] > mMaps[i].capacity ? mStatistics.counts[i] - mMaps[i].capacity : 0;
        mStatistics.overflow |= mStatistics.dropped[i] != 0;
    }
    ++mStatistics.generationCount;
    if (mStatistics.overflow) return false; // Never build or trace an over-capacity photon AS.
    mpPhotonAS->build(context, {mMaps[0].aabbs, mStatistics.counts[0], mMaps[0].capacity},
        {mMaps[1].aabbs, mStatistics.counts[1], mMaps[1].capacity});
    ++mStatistics.asBuildCount;
    mStatistics.valid = true;
    return true;
}

void RTPM::collect(RenderContext* context)
{
    auto root = mpCollectVars->getRootVar();
    auto cb = root["CB"];
    cb["gCausticRadius"] = mConfig.causticRadius; cb["gGlobalRadius"] = mConfig.globalRadius;
    cb["gFrameCount"] = mFrameCount; cb["gCollectCausticPhotons"] = uint32_t(mConfig.collectCaustic);
    cb["gCollectGlobalPhotons"] = uint32_t(mConfig.collectGlobal);
    cb["gScreenDimensions"] = mpResources->getScreenSize();
    for (uint32_t i = 0; i < 2; ++i)
    { root["gPhotonAABB"][i] = mMaps[i].aabbs; root["gPhotonFlux"][i] = mMaps[i].flux; root["gPhotonDir"][i] = mMaps[i].direction; }
    for (const char* name : {"gVBuffer", "gViewWorld", "gLinDepth", "gPosW"}) root[name] = mpResources->getTexture(name);
    root["gRadianceMap"] = mpRadianceHalf;
    root["gPhotonAS"].setAccelerationStructure(mpPhotonAS->getTlas());
    mpScene->raytrace(context, mpCollectProgram.get(), mpCollectVars, uint3(mpRadianceHalf->getWidth(), mpRadianceHalf->getHeight(), 1));
    context->uavBarrier(mpRadianceHalf.get());
}

void RTPM::postProcess(RenderContext* context)
{
    auto root = mpPostProcess->getRootVar();
    auto cb = root["CB"];
    cb["gDimensions"] = mpResources->getScreenSize(); cb["gFrameCount"] = mFrameCount;
    cb["gHistoryFrames"] = mConfig.historyFrames; cb["gFreezeAfterHistory"] = uint32_t(mConfig.freezeAfterHistory);
    root["gRadiance2x"] = mpRadianceHalf;
    for (const char* name : {"gThp", "gPhotonImage", "gSpecularRadianceHitDist"}) root[name] = mpResources->getTexture(name);
    mpPostProcess->execute(context, mpResources->getWidth(), mpResources->getHeight(), 1);
    context->uavBarrier(mpResources->getTexture("gPhotonImage").get());
    context->uavBarrier(mpResources->getTexture("gSpecularRadianceHitDist").get());
}

void RTPM::clearOutputs(RenderContext* context)
{
    for (const char* name : {"gPhotonImage", "gSpecularRadianceHitDist"})
        mpResources->clearTexture(context, mpResources->getTexture(name), float4(0.f));
    if (mpRadianceHalf) context->clearTexture(mpRadianceHalf.get(), float4(0.f));
}

void RTPM::execute(RenderContext* context)
{
    if (!mpScene || mpResources->getWidth() == 0 || mpResources->getHeight() == 0) return;
    if (!mHaveScreenResources) allocateScreenResources();
    if (!mpGenerateProgram) createPrograms();
    const auto updates = mpScene->getUpdates();
    const bool moved = is_set(updates, Scene::UpdateFlags::CameraMoved);
    if (is_set(updates, Scene::UpdateFlags::RecompileNeeded)) { createPrograms(); mNeedGeneration = true; mFrameCount = 0; }
    const auto lightUpdates = Scene::UpdateFlags::LightsMoved | Scene::UpdateFlags::LightIntensityChanged |
        Scene::UpdateFlags::LightCountChanged | Scene::UpdateFlags::LightPropertiesChanged | Scene::UpdateFlags::LightCollectionChanged |
        Scene::UpdateFlags::EmissiveMaterialsChanged | Scene::UpdateFlags::RenderSettingsChanged | Scene::UpdateFlags::MaterialsChanged |
        Scene::UpdateFlags::GeometryMoved | Scene::UpdateFlags::MeshesChanged |
        Scene::UpdateFlags::CameraSwitched;
    const bool lightsChanged = is_set(updates, lightUpdates);
    if (isRefreshRequested() || !mpResources->getFrameState().historyValid || moved || lightsChanged)
    { mNeedGeneration = true; mFrameCount = 0; clearOutputs(context); }
    if (mConfig.regenerateEveryFrame) mNeedGeneration = true;
    if (mNeedGeneration)
    {
        if (!generate(context)) { clearOutputs(context); acknowledgeRefresh(); return; }
        mNeedGeneration = false;
    }
    collect(context);
    postProcess(context);
    mStatistics.frameIndex = mFrameCount++;
    acknowledgeRefresh();
}

PhotonAccelerationStructure::ProbeResult RTPM::runAsProbe(RenderContext* context) const
{
    if (!mpPhotonAS) throw std::logic_error("Initialize RTPM before running its AS probe.");
    return mpPhotonAS->runProbe(context);
}
} // namespace hrender
