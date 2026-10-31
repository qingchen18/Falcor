#include "SSPM.h"
#include "PathSobolDirections.h"
#include "Scene/Lights/LightCollection.h"
#include "Scene/Material/Material.h"
#include <algorithm>
#include <cmath>
#include <cstring>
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
constexpr uint32_t kCounterCount = 16;
constexpr uint32_t kRareReceiverCapacity = 16384;
constexpr uint32_t kBoundaryPatchCapacity = 4096;
constexpr uint32_t kBoundaryCubeSide = 512;
uint32_t boundaryCapacity(uint32_t mode) { return mode>=3u?16384u:kBoundaryPatchCapacity; }
constexpr uint32_t kDiagnosticBuckets = 1024;
constexpr uint32_t kDiagnosticCategories = 10;
constexpr char kShaderRoot[] = "HRender/Shaders/SSPM/";
uint32_t pathSequenceHash(uint32_t x)
{
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;
    return x;
}
}

SSPM::SSPM() : SSPM(Settings{}) {}
SSPM::SSPM(const Settings& settings) : RenderPass("SSPM") { setSettings(settings); }

void SSPM::setSettings(const Settings& settings)
{
    if (settings.photonSequence > 2u) throw std::invalid_argument("Photon sequence must be 0..2.");
    if (settings.smoothGlobal && !settings.surfaceFlux)
        throw std::invalid_argument("Smooth Global kernel requires calibrated surface flux.");
    if (settings.depositMode > 1u || settings.densityMode > 2u || settings.traceMode > 5u)
        throw std::invalid_argument("Stage 2 modes are outside their valid ranges.");
    if ((settings.densityMode!=0u && !settings.splitEstimate) || (settings.fastDensity && settings.densityMode==2u))
        throw std::invalid_argument("Boundary density requires split estimate and its own bounded scratch texture.");
    if ((settings.fastDensity && !settings.splitEstimate) || (settings.traceMode!=0u && settings.scatterSampling!=0u))
        throw std::invalid_argument("Fast density requires split estimate; prepared materials require original scatter mode.");
    if (settings.surfaceFlux && (!settings.gameMode || !settings.splitEstimate || settings.densityMode!=0u || settings.fastDensity))
        throw std::invalid_argument("C1 surface flux requires game split density mode 0 without fast density.");
    if (settings.surfaceBoundary>5u || (settings.surfaceBoundary && !settings.surfaceFlux))
        throw std::invalid_argument("Surface boundary mode 0..5 requires calibrated SurfaceFlux.");
    if (settings.statisticsMode > 2u) throw std::invalid_argument("SSPM statistics mode must be 0..2.");
    if (settings.surfaceMode > 4u) throw std::invalid_argument("SSPM surface mode must be 0..4.");
    if (settings.globalComponent > 2u) throw std::invalid_argument("Global component must be 0..2.");
    if (settings.indirectRadius<3u || settings.indirectRadius>7u || (settings.splitEstimate && (!settings.gameMode || settings.surfaceMode!=0u)))
        throw std::invalid_argument("Split density requires game legacy receivers and radius 3..7.");
    if (settings.scatterSampling>3u || !std::isfinite(settings.scatterCellSize) || settings.scatterCellSize<=0.f)
        throw std::invalid_argument("Scatter sampling requires mode 0..3 and a positive cell size.");
    if (settings.photonCount == 0 || settings.photonCount > 16000000u || settings.maxBounces == 0 || settings.maxBounces > 64u || settings.samplingMode > 2u || settings.rouletteMode > 4u)
        throw std::invalid_argument("SSPM requires 1..16M photons, 1..64 bounces and sampling mode 0..2.");
    if (!(settings.rejectionProbability > 0.f && settings.rejectionProbability <= 1.f) ||
        !(settings.globalRadius > 0.f) || !(settings.causticRadius > 0.f) || !(settings.depthTolerance > 0.f) ||
        !(settings.emissiveScale >= 0.f) || !(settings.roughnessCutoff >= 0.f && settings.roughnessCutoff <= 1.f) ||
        !(settings.bilateralSigma > 0.f) || !(settings.bilateralRangeSigma > 0.f))
        throw std::invalid_argument("SSPM scalar settings are outside their valid ranges.");
    for (float value : {settings.rejectionProbability, settings.roughnessCutoff, settings.depthTolerance, settings.emissiveScale,
                       settings.globalRadius, settings.causticRadius, settings.bilateralSigma, settings.bilateralRangeSigma})
        if (!std::isfinite(value)) throw std::invalid_argument("SSPM settings must be finite.");
    mProgramsDirty = mProgramsDirty || mSettings.statisticsMode != settings.statisticsMode ||
        mSettings.surfaceMode != settings.surfaceMode || mSettings.independentDeposit != settings.independentDeposit ||
        mSettings.globalComponent != settings.globalComponent || mSettings.photonDiagnostics != settings.photonDiagnostics ||
        mSettings.scatterSampling != settings.scatterSampling || mSettings.splitEstimate != settings.splitEstimate ||
        mSettings.depositMode != settings.depositMode || mSettings.traceMode != settings.traceMode ||
        mSettings.fastDensity != settings.fastDensity || mSettings.densityMode != settings.densityMode ||
        mSettings.surfaceFlux != settings.surfaceFlux || mSettings.smoothGlobal != settings.smoothGlobal ||
        mSettings.surfaceBoundary != settings.surfaceBoundary ||
        mSettings.samplingMode != settings.samplingMode || mSettings.rejectionProbability != settings.rejectionProbability;
    mSettings = settings;
    if (mSettings.gameMode)
    {
        mSettings.regenerateEveryFrame = true;
        mSettings.useBilateralFilter = false;
    }
    mLightsDirty = true;
    refresh();
}

void SSPM::setEvidenceSeed(uint32_t seed)
{
    mSettings.randomSeed=seed;
    mEvidenceSamplePending=true;
    mStatistics.frameSinceReset=0u;
    mGeneratePending=true;
}

bool SSPM::initialize(RenderContext* context, const ResourceManager::SharedPtr& resources)
{
    if (!RenderPass::initialize(context, resources)) return false;
    mpSampleGenerator = SampleGenerator::create(resources->getDevice(), SAMPLE_GENERATOR_UNIFORM);
    mpCounters = resources->createStructuredBuffer(sizeof(uint32_t), kCounterCount);
    // Minimal typed placeholders keep inactive bindings valid. Full framebuffer
    // resources are allocated only by the surface mode that actually uses them.
    resources->requestTextureResource("sspmGameSurfaceStatus", ResourceFormat::R32Uint, ResourceManager::kDefaultFlags, 1, 1);
    resources->requestTextureResource("sspmGameReceiverOwners", ResourceFormat::R32Uint, ResourceManager::kDefaultFlags, 1, 1);
    resources->requestTextureResource("sspmGameRareOwners", ResourceFormat::R32Uint, ResourceManager::kDefaultFlags, 1, 1);
    resources->requestTextureResource("sspmGameSecondaryFlux", ResourceFormat::RGBA32Float, ResourceManager::kDefaultFlags, 1, 1);
    resources->requestTextureResource("sspmGameSecondaryFinal", ResourceFormat::RGBA32Float, ResourceManager::kDefaultFlags, 1, 1);
    resources->requestTextureResource("sspmGameIndirectHorizontal", ResourceFormat::RGBA32Float, ResourceManager::kDefaultFlags, 1, 1);
    resources->requestTextureResource("sspmGameDirectHorizontal", ResourceFormat::RGBA32Float, ResourceManager::kDefaultFlags, 1, 1);
    resources->initializeResources();
    for (auto& timer : mTimers) timer = GpuTimer::create(resources->getDevice());
    context->clearUAV(mpCounters->getUAV().get(), uint4(0));
    Sampler::Desc sampler;
    sampler.setFilterMode(TextureFilteringMode::Linear, TextureFilteringMode::Linear, TextureFilteringMode::Point);
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = TextureAddressingMode::Clamp;
    mpSampler = resources->getDevice()->createSampler(sampler);
    mpResolve = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "ResolveFlux.cs.slang");
    mpSplat = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "Splat.cs.slang");
    mpPost = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "PostProcess.cs.slang");
    mpReceiverLayer = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "ReceiverLayer.cs.slang");
    mpResolveReceiverLayer = ComputePass::create(resources->getDevice(), std::string(kShaderRoot) + "ResolveReceiverLayer.cs.slang");
    mpSparseReceiverTag=ComputePass::create(resources->getDevice(),std::string(kShaderRoot)+"SparseReceiverTag.cs.slang");
    mpResolveSparseReceivers=ComputePass::create(resources->getDevice(),std::string(kShaderRoot)+"ResolveSparseReceivers.cs.slang");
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
    mLightLayoutValid = false;
    mLightLayoutBuilds = mLightLayoutReuses = 0;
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
    updateSurfaceResources();
    mpFluxBits->setName("SSPM.ScreenFloatCAS");
}

void SSPM::updateSurfaceResources()
{
    const auto size = mpResources->getScreenSize();
    if (!size.x || !size.y) return;
    const uint32_t mode = mSettings.gameMode ? mSettings.surfaceMode : 0u;
    const size_t indirectBytes=mSettings.gameMode && mSettings.splitEstimate ? size_t(size.x)*size.y*12u : 12u;
    if (!mpIndirectFluxBits || mpIndirectFluxBits->getSize()!=indirectBytes)
        mpIndirectFluxBits=mpResources->createBuffer(indirectBytes);
    mpResources->updateTextureSize("sspmGameIndirectHorizontal",mSettings.splitEstimate?-1:1,mSettings.splitEstimate?-1:1);
    mpResources->updateTextureSize("sspmGameDirectHorizontal",mSettings.fastDensity?-1:1,mSettings.fastDensity?-1:1);
    const size_t boundaryBytes=mSettings.gameMode && mSettings.splitEstimate && mSettings.densityMode==2u ? size_t(size.x)*size.y*12u : 12u;
    if(!mpBoundaryHorizontal || mpBoundaryHorizontal->getSize()!=boundaryBytes)
        mpBoundaryHorizontal=mpResources->createBuffer(boundaryBytes);
    const uint32_t patchCount=mSettings.surfaceBoundary>=2u?boundaryCapacity(mSettings.surfaceBoundary):1u;
    const uint32_t primaryTileCount=((size.x+7u)/8u)*((size.y+7u)/8u);
    const uint32_t tableCount=mSettings.surfaceBoundary>=3u ? primaryTileCount*8u+6u*(kBoundaryCubeSide/8u)*(kBoundaryCubeSide/8u)*8u :
        (mSettings.surfaceBoundary>=2u?primaryTileCount*4u:1u);
    const auto structured=[&](ref<Buffer>& buffer,uint32_t stride,uint32_t count)
    {
        if(!buffer || buffer->getSize()!=size_t(stride)*count) buffer=mpResources->createStructuredBuffer(stride,count);
    };
    structured(mpBoundaryOwners,4u,tableCount);structured(mpBoundaryPageIDs,4u,tableCount);
    structured(mpBoundaryAllocator,4u,5u);structured(mpBoundaryPatches,48u,patchCount);
    structured(mpBoundaryCells,32u,patchCount*64u);structured(mpBoundaryFinal,16u,patchCount*64u);
    structured(mpBoundaryDemand,8u,tableCount);structured(mpBoundaryPrimaryTiles,32u,mSettings.surfaceBoundary>=2u?primaryTileCount:1u);
    if (mode == mSurfaceResourceMode && all(size == mSurfaceResourceSize)) return;
    const auto resizeTexture = [&](const char* name, bool active)
    {
        mpResources->updateTextureSize(name, active ? -1 : 1, active ? -1 : 1);
    };
    resizeTexture("sspmGameSurfaceStatus", mode >= 2u);
    resizeTexture("sspmGameReceiverOwners", mode >= 3u);
    resizeTexture("sspmGameSecondaryFlux", mode >= 3u);
    resizeTexture("sspmGameSecondaryFinal", mode >= 3u);
    resizeTexture("sspmGameRareOwners", mode >= 4u);
    const size_t secondaryBytes = mode >= 3u ? size_t(size.x)*size.y*12u : 12u;
    if (!mpSecondaryFluxBits || mpSecondaryFluxBits->getSize() != secondaryBytes)
        mpSecondaryFluxBits = mpResources->createBuffer(secondaryBytes);
    const uint32_t rareCount = mode >= 4u ? kRareReceiverCapacity : 1u;
    if (!mpRareReceivers || mpRareReceivers->getSize() != size_t(rareCount)*48u)
        mpRareReceivers = mpResources->createStructuredBuffer(48u, rareCount);
    if (!mpRareAllocator) mpRareAllocator = mpResources->createStructuredBuffer(sizeof(uint32_t), 2u);
    const uint32_t tiles = mode >= 4u ? ((size.x+7u)/8u)*((size.y+7u)/8u) : 1u;
    if (!mpRareTiles || mpRareTiles->getSize() != size_t(tiles)*sizeof(uint32_t))
        mpRareTiles = mpResources->createStructuredBuffer(sizeof(uint32_t), tiles);
    mSurfaceResourceMode = mode;
    mSurfaceResourceSize = size;
}

nlohmann::ordered_json SSPM::getSurfaceResourceUsage() const
{
    nlohmann::ordered_json textures = nlohmann::ordered_json::array();
    uint64_t bytes = 0;
    for (const auto& [name, stride] : std::array<std::pair<const char*, uint32_t>, 7>{{
        {"sspmGameSurfaceStatus",4}, {"sspmGameReceiverOwners",4}, {"sspmGameRareOwners",4},
        {"sspmGameSecondaryFlux",16}, {"sspmGameSecondaryFinal",16}, {"sspmGameIndirectHorizontal",16}, {"sspmGameDirectHorizontal",16}}})
    {
        const auto texture = mpResources->getTexture(name);
        const uint64_t payload = uint64_t(texture->getWidth())*texture->getHeight()*stride;
        bytes += payload;
        textures.push_back({{"name",name}, {"width",texture->getWidth()}, {"height",texture->getHeight()}, {"bytes",payload}});
    }
    for (const auto& buffer : {mpSecondaryFluxBits, mpRareReceivers, mpRareAllocator, mpRareTiles, mpIndirectFluxBits, mpPathDirections, mpBoundaryHorizontal})
        if (buffer) bytes += buffer->getSize();
    for(const auto& buffer:{mpBoundaryOwners,mpBoundaryPageIDs,mpBoundaryAllocator,mpBoundaryPatches,mpBoundaryCells,mpBoundaryFinal,
                           mpBoundaryDemand,mpBoundaryPrimaryTiles})
        if(buffer) bytes+=buffer->getSize();
    return {{"payloadBytes",bytes}, {"textures",textures},
        {"scope","Optional surface resources only; excludes driver alignment, deferred release and shader caches."}};
}

void SSPM::createPrograms()
{
    ProgramDesc desc;
    desc.addShaderModules(mpScene->getShaderModules());
    desc.addShaderLibrary(std::string(kShaderRoot) + "Generate.rt.slang");
    desc.addTypeConformances(mpScene->getTypeConformances());
    desc.setMaxPayloadSize(mSettings.scatterSampling!=0u || mSettings.traceMode==5u ? 112u : 96u);
    desc.setMaxAttributeSize(mpScene->getRaytracingMaxAttributeSize());
    desc.setMaxTraceRecursionDepth(1);
    auto sbt = RtBindingTable::create(1, 1, mpScene->getGeometryCount());
    sbt->setRayGen(desc.addRayGen("rayGen"));
    sbt->setMiss(0, desc.addMiss("miss"));
    if (mpScene->hasGeometryType(Scene::GeometryType::TriangleMesh))
        sbt->setHitGroup(0, mpScene->getGeometryIDs(Scene::GeometryType::TriangleMesh), desc.addHitGroup("closestHit", "anyHit"));
    auto defines = mpScene->getSceneDefines();
    defines.add("HRENDER_STATISTICS_MODE", std::to_string(mSettings.gameMode ? mSettings.statisticsMode : 1u));
    defines.add("HRENDER_GAME_SURFACE", std::to_string(mSettings.gameMode ? mSettings.surfaceMode : 0u));
    defines.add("HRENDER_GLOBAL_COMPONENT", std::to_string(mSettings.gameMode ? mSettings.globalComponent : 0u));
    defines.add("HRENDER_PHOTON_DIAGNOSTICS", mSettings.gameMode && mSettings.photonDiagnostics ? "1" : "0");
    defines.add("HRENDER_SCATTER_SAMPLING", std::to_string(mSettings.gameMode ? mSettings.scatterSampling : 0u));
    defines.add("HRENDER_SPLIT_ESTIMATE", mSettings.gameMode && mSettings.splitEstimate ? "1" : "0");
    defines.add("HRENDER_SURFACE_FLUX", mSettings.surfaceFlux ? "1" : "0");
    defines.add("HRENDER_SURFACE_BOUNDARY",std::to_string(mSettings.surfaceBoundary));
    defines.add("HRENDER_DEPOSIT_MODE", std::to_string(mSettings.gameMode ? mSettings.depositMode : 0u));
    defines.add("HRENDER_PREPARED_MATERIAL", mSettings.gameMode && mSettings.traceMode==1u ? "1" : "0");
    const bool sequence=mSettings.gameMode && (mSettings.traceMode==2u || mSettings.traceMode==4u || mSettings.traceMode==5u);
    defines.add("HRENDER_PATH_SEQUENCE", mSettings.gameMode && mSettings.traceMode==5u ? "2" : (sequence ? "1" : "0"));
    defines.add("HRENDER_RETENTION_ONE",sequence && mSettings.rejectionProbability==1.f ? "1":"0");
    defines.add("HRENDER_STATIC_SAMPLING", mSettings.gameMode && (mSettings.traceMode==3u || mSettings.traceMode==4u) ? std::to_string(mSettings.samplingMode) : "-1");
    if(sequence)
    {
        if(!mpPathDirections)
        {
            // 将相同点集按 12 位分块展开，每次取样只需两次查表。
            std::vector<uint32_t> lookup(32u*8192u,0u);
            for(uint32_t d=0;d<32u;++d)
                for(uint32_t half=0;half<2u;++half)
                    for(uint32_t value=0;value<4096u;++value)
                        for(uint32_t bit=0;bit<12u;++bit)
                            if(value&(1u<<bit)) lookup[d*8192u+half*4096u+value]^=kPathSobolDirections[d*32u+half*12u+bit];
            mpPathDirections=mpResources->createStructuredBuffer(sizeof(uint32_t),uint32_t(lookup.size()),
                ResourceBindFlags::ShaderResource,MemoryType::DeviceLocal,lookup.data());
        }
    }
    else mpPathDirections.reset();
    if (mSettings.gameMode && mSettings.scatterSampling==1u)
    {
        if (!mpScatterRanks) mpScatterRanks=mpResources->createStructuredBuffer(sizeof(uint32_t),262144u);
    }
    else mpScatterRanks.reset();
    if (mSettings.gameMode && mSettings.photonDiagnostics)
    {
        if (!mpDiagnosticMoments)
            mpDiagnosticMoments = mpResources->createBuffer(size_t(kDiagnosticBuckets)*kDiagnosticCategories*32u);
    }
    else mpDiagnosticMoments.reset();
    mIndependentDepositCompiled = false;
    if (mSettings.gameMode && mSettings.independentDeposit)
        for (uint32_t i=0; i<mpScene->getMaterialCount(); ++i)
        {
            const auto& material=mpScene->getMaterial(MaterialID{i});
            if (material->getType()!=MaterialType::Standard || material->getIndexOfRefraction()<=1.0001f)
            { mIndependentDepositCompiled=true; break; }
        }
    defines.add("HRENDER_INDEPENDENT_DEPOSIT", mIndependentDepositCompiled ? "1" : "0");
    defines.add(mpSampleGenerator->getDefines());
    mpGenerateProgram = Program::create(mpResources->getDevice(), desc, defines);
    mpGenerateVars = RtProgramVars::create(mpResources->getDevice(), mpGenerateProgram, sbt);
    mpSampleGenerator->bindShaderData(mpGenerateVars->getRootVar());
    DefineList densityDefines;
    densityDefines.add("HRENDER_FAST_DENSITY",mSettings.fastDensity?"1":"0");
    densityDefines.add("HRENDER_DENSITY_MODE",std::to_string(mSettings.densityMode));
    densityDefines.add("HRENDER_SURFACE_FLUX",mSettings.surfaceFlux?"1":"0");
    densityDefines.add("HRENDER_SURFACE_BOUNDARY",std::to_string(mSettings.surfaceBoundary));
    densityDefines.add("HRENDER_SMOOTH_GLOBAL",mSettings.smoothGlobal?"1":"0");
    mpResolve=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"ResolveFlux.cs.slang","main",densityDefines);
    mpPost=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"PostProcess.cs.slang","main",densityDefines);
    mpSplat = ComputePass::create(mpResources->getDevice(), std::string(kShaderRoot) +
        (mSettings.gameMode && mSettings.splitEstimate ? "SplitSplat.cs.slang" :
        (mSettings.gameMode && mSettings.surfaceMode>=2u ? "SurfaceSplat.cs.slang" : "Splat.cs.slang")),"main",densityDefines);
    if (mSettings.splitEstimate)
        mpIndirectHorizontal=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"SplitSplat.cs.slang","horizontal",densityDefines);
    else mpIndirectHorizontal.reset();
    if(mSettings.surfaceBoundary>=2u)
    {
        mpBoundaryClassify=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"BoundaryClassify.cs.slang");
        mpBoundaryTag=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"BoundaryTag.cs.slang","tag",densityDefines);
        mpBoundaryAllocate=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"BoundaryTag.cs.slang","allocate",densityDefines);
        auto screenDefines=densityDefines;
        if(mSettings.surfaceBoundary==4u)
        {
            // 屏内通道沿用原二维程序，不为未启用的世界卷积占用额外共享内存。
            screenDefines.add("HRENDER_SURFACE_BOUNDARY","3");
            screenDefines.add("HRENDER_BOUNDARY_DOMAIN","1");
            auto worldDefines=densityDefines;worldDefines.add("HRENDER_BOUNDARY_DOMAIN","2");
            mpBoundaryWorldDensity=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"BoundaryDensity.cs.slang","main",worldDefines);
        }
        else mpBoundaryWorldDensity.reset();
        mpBoundaryDensity=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"BoundaryDensity.cs.slang","main",screenDefines);
        ProgramDesc boundary;
        boundary.addShaderModules(mpScene->getShaderModules());
        boundary.addShaderLibrary(std::string(kShaderRoot)+"BoundaryBuild.rt.slang");
        boundary.addTypeConformances(mpScene->getTypeConformances());
        boundary.setMaxPayloadSize(32);boundary.setMaxAttributeSize(mpScene->getRaytracingMaxAttributeSize());
        boundary.setMaxTraceRecursionDepth(1);
        auto table=RtBindingTable::create(1,1,mpScene->getGeometryCount());
        table->setRayGen(boundary.addRayGen("rayGen"));table->setMiss(0,boundary.addMiss("miss"));
        table->setHitGroup(0,mpScene->getGeometryIDs(Scene::GeometryType::TriangleMesh),boundary.addHitGroup("closestHit","anyHit"));
        auto boundaryDefines=mpScene->getSceneDefines();
        boundaryDefines.add("HRENDER_SURFACE_BOUNDARY",std::to_string(mSettings.surfaceBoundary));
        mpBoundaryBuild=Program::create(mpResources->getDevice(),boundary,boundaryDefines);
        mpBoundaryVars=RtProgramVars::create(mpResources->getDevice(),mpBoundaryBuild,table);
    }
    else {mpBoundaryClassify.reset();mpBoundaryTag.reset();mpBoundaryAllocate.reset();mpBoundaryDensity.reset();mpBoundaryWorldDensity.reset();mpBoundaryBuild.reset();mpBoundaryVars.reset();}
    mProgramsDirty = false;
}

void SSPM::bindBoundaryChart(const ShaderVar& constants) const
{
    const auto& bounds=mpScene->getSceneBounds();
    const auto extent=bounds.extent();
    constants["chartCenter"]=bounds.center();
    constants["chartSide"]=std::max({.01f,extent.x,extent.y,extent.z})*1.01f;
}

void SSPM::buildBoundaryReceivers(RenderContext* context)
{
    const auto size=mpResources->getScreenSize();
    const uint32_t capacity=boundaryCapacity(mSettings.surfaceBoundary);
    context->clearUAV(mpBoundaryOwners->getUAV().get(),uint4(0xffffffffu));
    context->clearUAV(mpBoundaryPageIDs->getUAV().get(),uint4(0xffffffffu));
    context->clearUAV(mpBoundaryAllocator->getUAV().get(),uint4(0));
    context->clearUAV(mpBoundaryDemand->getUAV().get(),uint4(0));
    auto classify=mpBoundaryClassify->getRootVar();
    classify["PerFrame"]["screenDim"]=size;
    classify["gReceiverPosition"]=mpResources->getTexture("gDiffuseDepth");
    classify["gReceiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");classify["gReceiverSurface"]=mpResources->getTexture("sspmReceiverSurface");
    classify["gBoundaryPrimaryTiles"]=mpBoundaryPrimaryTiles;
    mpBoundaryClassify->execute(context,uint3(size,1));context->uavBarrier(mpBoundaryPrimaryTiles.get());
    auto tag=mpBoundaryTag->getRootVar();
    tag["PerFrame"]["screenDim"]=size;
    tag["PerFrame"]["viewProjMat"]=mpResources->getFrameState().viewProjection;
    if(mSettings.surfaceBoundary>=3u) bindBoundaryChart(tag["PerFrame"]);
    tag["gPosW"]=mpResources->getTexture("gPosW");tag["gTerminalNormal"]=mpResources->getTexture("sspmTerminalNormal");
    tag["gTerminalSurface"]=mpResources->getTexture("sspmTerminalSurface");
    tag["gReceiverPosition"]=mpResources->getTexture("gDiffuseDepth");
    tag["gReceiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");tag["gReceiverSurface"]=mpResources->getTexture("sspmReceiverSurface");
    tag["gBoundaryOwners"]=mpBoundaryOwners;tag["gBoundaryAllocator"]=mpBoundaryAllocator;
    tag["gBoundaryPrimaryTiles"]=mpBoundaryPrimaryTiles;tag["gBoundaryDemand"]=mpBoundaryDemand;
    mpBoundaryTag->execute(context,uint3(size,1));context->uavBarrier(mpBoundaryOwners.get());context->uavBarrier(mpBoundaryAllocator.get());
    context->uavBarrier(mpBoundaryDemand.get());
    auto allocate=mpBoundaryAllocate->getRootVar();
    allocate["PerFrame"]["screenDim"]=size;allocate["PerFrame"]["capacity"]=capacity;
    if(mSettings.surfaceBoundary>=3u) bindBoundaryChart(allocate["PerFrame"]);
    allocate["gBoundaryOwners"]=mpBoundaryOwners;allocate["gBoundaryPageIDs"]=mpBoundaryPageIDs;
    allocate["gBoundaryAllocator"]=mpBoundaryAllocator;allocate["gBoundaryPatches"]=mpBoundaryPatches;
    allocate["gPosW"]=mpResources->getTexture("gPosW");allocate["gTerminalNormal"]=mpResources->getTexture("sspmTerminalNormal");
    allocate["gTerminalSurface"]=mpResources->getTexture("sspmTerminalSurface");
    mpBoundaryAllocate->execute(context,uint3(uint32_t(mpBoundaryOwners->getSize()/sizeof(uint32_t)),1,1));
    context->uavBarrier(mpBoundaryPageIDs.get());context->uavBarrier(mpBoundaryPatches.get());context->uavBarrier(mpBoundaryAllocator.get());
    auto build=mpBoundaryVars->getRootVar();
    const auto projection=mpScene->getCamera()->getProjMatrix();
    build["PerFrame"]["screenDim"]=size;build["PerFrame"]["capacity"]=capacity;
    build["PerFrame"]["viewProjMat"]=mpResources->getFrameState().viewProjection;
    build["PerFrame"]["pixelAreaScale"]=4.f/(std::abs(projection[0][0]*projection[1][1])*float(size.x)*float(size.y));
    if(mSettings.surfaceBoundary>=3u) bindBoundaryChart(build["PerFrame"]);
    build["gBoundaryAllocator"]=mpBoundaryAllocator;build["gBoundaryPatches"]=mpBoundaryPatches;build["gBoundaryCells"]=mpBoundaryCells;
    build["gBoundaryFinal"]=mpBoundaryFinal;
    mpScene->raytrace(context,mpBoundaryBuild.get(),mpBoundaryVars,uint3(capacity,64,1));
    context->uavBarrier(mpBoundaryCells.get());
    context->uavBarrier(mpBoundaryFinal.get());
}

void SSPM::estimateBoundaryDensity(RenderContext* context)
{
    for(const auto& pass:{mpBoundaryDensity,mpBoundaryWorldDensity})
    {
        if(!pass) continue;
        auto var=pass->getRootVar();
        var["PerFrame"]["screenDim"]=mpResources->getScreenSize();var["PerFrame"]["capacity"]=boundaryCapacity(mSettings.surfaceBoundary);
        var["PerFrame"]["indirectRadius"]=mSettings.indirectRadius;
        if(pass==mpBoundaryWorldDensity || mSettings.surfaceBoundary>=5u)
        {
            var["PerFrame"]["viewProjMat"]=mpResources->getFrameState().viewProjection;
            bindBoundaryChart(var["PerFrame"]);
        }
        if(pass!=mpBoundaryWorldDensity)
        {
            var["gReceiverPosition"]=mpResources->getTexture("gDiffuseDepth");
            var["gReceiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");var["gReceiverSurface"]=mpResources->getTexture("sspmReceiverSurface");
            var["gPhotonRadiance"]=mpResources->getTexture("gPhotonRadiance");var["gIndirectFluxBits"]=mpIndirectFluxBits;
            var["gBoundaryPrimaryTiles"]=mpBoundaryPrimaryTiles;
        }
        var["gBoundaryPageIDs"]=mpBoundaryPageIDs;var["gBoundaryAllocator"]=mpBoundaryAllocator;
        var["gBoundaryPatches"]=mpBoundaryPatches;var["gBoundaryCells"]=mpBoundaryCells;var["gBoundaryFinal"]=mpBoundaryFinal;
        var["gBoundaryDemand"]=mpBoundaryDemand;
        pass->execute(context,uint3(boundaryCapacity(mSettings.surfaceBoundary)*8u,8,1));
    }
    context->uavBarrier(mpBoundaryFinal.get());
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
    if(mSettings.cacheLightLayout && mLightLayoutValid && mpLightSamples && mpPhotonsPerTriangle &&
        mpLightSamples->getWidth()==width && mpLightSamples->getHeight()==height &&
        mCachedPhotonBudget==mSettings.photonCount && mCachedAnalyticCount==analyticCount &&
        mCachedAnalyticIds==analyticIds && mCachedTriangleIds==triangleIds && mCachedPhotonCounts==photonsPerTriangle)
    {
        // 强度、位置仍从本帧 gScene 读取；只有整数配额和实际索引逐项相同才复用布局。
        // 不重新填充和上传数百万个相同的光源编号，光子仍在本帧全部重追踪。
        mLightsDirty=false;
        ++mLightLayoutReuses;
        return;
    }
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
    ++mLightLayoutBuilds;
    mLightLayoutValid=mSettings.cacheLightLayout;
    if(mLightLayoutValid)
    {
        mCachedPhotonBudget=mSettings.photonCount;mCachedAnalyticCount=analyticCount;
        mCachedAnalyticIds=analyticIds;mCachedTriangleIds=triangleIds;mCachedPhotonCounts=photonsPerTriangle;
    }
    mLightsDirty = false;
}

nlohmann::ordered_json SSPM::getLightLayoutStats() const
{
    return {{"enabled",mSettings.cacheLightLayout},{"builds",mLightLayoutBuilds},{"reuses",mLightLayoutReuses},
        {"scope","Exact emitter indices and integer quotas only; current-frame scene values and photons are never reused."}};
}

void SSPM::buildReceiverLayer(RenderContext* context)
{
    auto owners = mpResources->getTexture("sspmGameReceiverOwners");
    context->clearUAV(owners->getUAV().get(), uint4(0xffffffffu));
    auto var = mpReceiverLayer->getRootVar();
    const auto size = mpResources->getScreenSize();
    var["PerFrame"]["screenDim"] = size;
    var["PerFrame"]["viewProjMat"] = mpResources->getFrameState().viewProjection;
    const auto& camera = mpScene->getCamera()->getData();
    var["PerFrame"]["cameraPosition"] = camera.posW;
    var["PerFrame"]["cameraU"] = camera.cameraU;
    var["PerFrame"]["cameraV"] = camera.cameraV;
    var["PerFrame"]["cameraW"] = camera.cameraW;
    var["gTerminalPosition"] = mpResources->getTexture("gPosW");
    var["gTerminalNormal"] = mpResources->getTexture("sspmTerminalNormal");
    var["gTerminalSurface"] = mpResources->getTexture("sspmTerminalSurface");
    var["gReceiverPosition"] = mpResources->getTexture("gDiffuseDepth");
    var["gReceiverNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
    var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    var["gOwners"] = owners;
    mpReceiverLayer->execute(context, uint3(size, 1));
    context->uavBarrier(owners.get());
    auto resolve=mpResolveReceiverLayer->getRootVar();
    resolve["PerFrame"]["screenDim"]=size;
    resolve["PerFrame"]["cameraPosition"]=camera.posW;
    resolve["PerFrame"]["cameraU"]=camera.cameraU;
    resolve["PerFrame"]["cameraV"]=camera.cameraV;
    resolve["PerFrame"]["cameraW"]=camera.cameraW;
    resolve["gOwners"]=owners;
    resolve["gTerminalPosition"]=mpResources->getTexture("gPosW");
    resolve["gTerminalNormal"]=mpResources->getTexture("sspmTerminalNormal");
    resolve["gSecondaryPosition"]=mpResources->getTexture("sspmReceiverPosition");
    mpResolveReceiverLayer->execute(context,uint3(size,1));
    context->uavBarrier(mpResources->getTexture("sspmReceiverPosition").get());
    if(mSettings.surfaceMode>=4u)
    {
        auto rareOwners=mpResources->getTexture("sspmGameRareOwners");
        context->clearUAV(rareOwners->getUAV().get(),uint4(0xffffffffu));
        context->clearUAV(mpRareAllocator->getUAV().get(),uint4(0));
        context->clearUAV(mpRareTiles->getUAV().get(),uint4(0));
        auto tag=mpSparseReceiverTag->getRootVar();
        tag["PerFrame"]["screenDim"]=size;
        tag["PerFrame"]["viewProjMat"]=mpResources->getFrameState().viewProjection;
        tag["PerFrame"]["cameraPosition"]=camera.posW;
        tag["PerFrame"]["cameraU"]=camera.cameraU;tag["PerFrame"]["cameraV"]=camera.cameraV;tag["PerFrame"]["cameraW"]=camera.cameraW;
        tag["gTerminalPosition"]=mpResources->getTexture("gPosW");tag["gTerminalNormal"]=mpResources->getTexture("sspmTerminalNormal");
        tag["gTerminalSurface"]=mpResources->getTexture("sspmTerminalSurface");
        tag["gReceiverPosition"]=mpResources->getTexture("gDiffuseDepth");tag["gReceiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");
        tag["gReceiverSurface"]=mpResources->getTexture("sspmReceiverSurface");
        tag["gSecondaryPosition"]=mpResources->getTexture("sspmReceiverPosition");tag["gOwners"]=owners;tag["gRareOwners"]=rareOwners;
        mpSparseReceiverTag->execute(context,uint3(size,1));context->uavBarrier(rareOwners.get());
        auto sparse=mpResolveSparseReceivers->getRootVar();
        sparse["PerFrame"]["screenDim"]=size;sparse["PerFrame"]["capacity"]=kRareReceiverCapacity;
        sparse["PerFrame"]["cameraPosition"]=camera.posW;
        sparse["PerFrame"]["cameraU"]=camera.cameraU;sparse["PerFrame"]["cameraV"]=camera.cameraV;sparse["PerFrame"]["cameraW"]=camera.cameraW;
        sparse["gTerminalPosition"]=mpResources->getTexture("gPosW");sparse["gTerminalNormal"]=mpResources->getTexture("sspmTerminalNormal");
        sparse["gTerminalSurface"]=mpResources->getTexture("sspmTerminalSurface");sparse["gRareOwners"]=rareOwners;
        sparse["gRareReceivers"]=mpRareReceivers;sparse["gAllocator"]=mpRareAllocator;
        sparse["gRareTiles"]=mpRareTiles;
        mpResolveSparseReceivers->execute(context,uint3(size,1));
        context->uavBarrier(rareOwners.get());context->uavBarrier(mpRareReceivers.get());context->uavBarrier(mpRareAllocator.get());
        context->uavBarrier(mpRareTiles.get());
    }
}

void SSPM::generatePhotons(RenderContext* context)
{
    if (mSettings.profile) mTimers[0]->begin();
    context->clearUAV(mpFluxBits->getUAV().get(), uint4(0));
    if (mSettings.splitEstimate) context->clearUAV(mpIndirectFluxBits->getUAV().get(),uint4(0));
    if (mSettings.gameMode && mSettings.surfaceMode >= 3u) context->clearUAV(mpSecondaryFluxBits->getUAV().get(), uint4(0));
    context->clearUAV(mpCounters->getUAV().get(), uint4(0));
    if (mpDiagnosticMoments) context->clearUAV(mpDiagnosticMoments->getUAV().get(), uint4(0));
    if (mpScatterRanks) context->clearUAV(mpScatterRanks->getUAV().get(),uint4(0));
    if (mSettings.profile) { mTimers[0]->end(); mTimers[1]->begin(); }
    auto var = mpGenerateVars->getRootVar();
    auto cb = var["PerFrame"];
    cb["screenDim"] = mpResources->getScreenSize();
    cb["viewProjMat"] = mpResources->getFrameState().viewProjection;
    mStatistics.samplingOrdinal = mEvidenceSamplePending || mSettings.photonSequence==2u ? 0u :
        uint32_t(mSettings.photonSequence==1u ? mExecutedFrames : mStatistics.frameSinceReset);
    mEvidenceSamplePending=false;
    cb["gFrameCount"] = mStatistics.samplingOrdinal;
    if (mpDiagnosticMoments) var["gDiagnosticMoments"] = mpDiagnosticMoments;
    if (mSettings.gameMode && mSettings.scatterSampling!=0u)
    {
        cb["gScatterCellSize"]=mSettings.scatterCellSize;
        if (mpScatterRanks) var["gScatterRanks"]=mpScatterRanks;
    }
    cb["gRandomSeed"] = mSettings.randomSeed;
    if(mSettings.surfaceBoundary>=3u) bindBoundaryChart(cb);
    if(mpPathDirections)
    {
        if(uint64_t(mDispatch.x)*mDispatch.y>=16777216ull) throw std::invalid_argument("Sobol ordinal exceeds the 24-bit lookup.");
        var["gPathDirections"]=mpPathDirections;
        const auto shift=pathSequenceHash(mSettings.randomSeed^pathSequenceHash(mStatistics.samplingOrdinal+0x9e3779b9u));
        cb["gPathShift"]=shift;
        for(uint32_t i=0;i<8u;++i)
        {
            uint4 values;
            for(uint32_t c=0;c<4u;++c) values[c]=pathSequenceHash(shift^pathSequenceHash(i*4u+c+0x243f6a88u));
            cb["gPathScrambles"][i]=values;
        }
    }
    cb["gMaxRecursion"] = mSettings.maxBounces;
    cb["gSamplingMode"] = mSettings.samplingMode;
    cb["gGlobalRejection"] = mSettings.rejectionProbability;
    cb["gEmissiveScale"] = mSettings.emissiveScale;
    cb["gSpecRoughCutoff"] = mSettings.roughnessCutoff;
    cb["gAnalyticInvPdf"] = mAnalyticInversePdf;
    cb["gDepthTolerance"] = mSettings.depthTolerance;
    cb["gEnableGlobal"] = mSettings.enableGlobal;
    cb["gEnableCaustic"] = mSettings.enableCaustic;
    cb["gRouletteMode"] = mSettings.gameMode ? mSettings.rouletteMode : 0u;
    cb["gStratifiedEmission"] = uint32_t(mSettings.gameMode && mSettings.stratifiedEmission);
    cb["gPhotonsPerAnalytic"] = mStatistics.activeAnalyticLights ? mStatistics.analyticPhotons / mStatistics.activeAnalyticLights : 0u;
    if (mSettings.gameMode && (mSettings.surfaceMode || mSettings.surfaceBoundary))
    {
        var["gReceiverNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
        var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
        if(mSettings.surfaceBoundary>=2u)
        {
            var["gBoundaryPageIDs"]=mpBoundaryPageIDs;var["gBoundaryPatches"]=mpBoundaryPatches;var["gBoundaryCells"]=mpBoundaryCells;
            var["gBoundaryPrimaryTiles"]=mpBoundaryPrimaryTiles;
            if(mSettings.surfaceBoundary>=3u) var["gBoundaryAllocator"]=mpBoundaryAllocator;
        }
        if (mSettings.surfaceMode >= 3u)
        {
            var["gReceiverOwners"] = mpResources->getTexture("sspmGameReceiverOwners");
            var["gSecondaryPosition"] = mpResources->getTexture("sspmReceiverPosition");
            var["gTerminalNormal"] = mpResources->getTexture("sspmTerminalNormal");
            var["gTerminalSurface"] = mpResources->getTexture("sspmTerminalSurface");
            var["gSecondaryFluxBits"] = mpSecondaryFluxBits;
            if(mSettings.surfaceMode>=4u)
            {var["gRareOwners"]=mpResources->getTexture("sspmGameRareOwners");var["gRareReceivers"]=mpRareReceivers;}
        }
    }
    var["gLightSample"] = mpLightSamples;
    var["gNumPhotonsPerEmissive"] = mpPhotonsPerTriangle;
    var["gFluxBits"] = mpFluxBits;
    if (mSettings.splitEstimate) var["gIndirectFluxBits"]=mpIndirectFluxBits;
    var["gCounters"] = mpCounters;
    var["gDiffuseDepth"] = mpResources->getTexture("gDiffuseDepth");
    if (mStatistics.allocatedPhotons) mpScene->raytrace(context, mpGenerateProgram.get(), mpGenerateVars, uint3(mDispatch, 1));
    context->uavBarrier(mpFluxBits.get());
    if (mSettings.splitEstimate) context->uavBarrier(mpIndirectFluxBits.get());
    if (mSettings.gameMode && mSettings.surfaceMode >= 3u) context->uavBarrier(mpSecondaryFluxBits.get());
    if(mSettings.gameMode && mSettings.surfaceMode>=4u) context->uavBarrier(mpRareReceivers.get());
    if(mSettings.surfaceBoundary>=2u) context->uavBarrier(mpBoundaryCells.get());
    if (mpDiagnosticMoments) context->uavBarrier(mpDiagnosticMoments.get());
    if (mpScatterRanks) context->uavBarrier(mpScatterRanks.get());
    context->uavBarrier(mpCounters.get());
    if (mSettings.profile) mTimers[1]->end();
    resolveFlux(context);
    ++mStatistics.generatedFrames;
    mStatistics.gpuCountersRead = false;
    mGeneratePending = false;
}

void SSPM::resolveFlux(RenderContext* context)
{
    if (mSettings.profile) mTimers[2]->begin();
    auto var = mpResolve->getRootVar();
    var["PerFrame"]["screenDim"] = mpResources->getScreenSize();
    var["gFluxBits"] = mpFluxBits;
    var["gPhotonRadiance"] = mpResources->getTexture("gPhotonRadiance");
    var["PerFrame"]["gSecondLayer"] = uint32_t(mSettings.gameMode && mSettings.surfaceMode >= 3u);
    var["gSecondaryFluxBits"] = mpSecondaryFluxBits;
    var["gSecondaryFlux"] = mpResources->getTexture("sspmGameSecondaryFlux");
    if (mSettings.surfaceFlux)
    {
        const auto size=mpResources->getScreenSize();
        const auto projection=mpScene->getCamera()->getProjMatrix();
        var["PerFrame"]["gPixelAreaScale"]=4.f/(std::abs(projection[0][0]*projection[1][1])*float(size.x)*float(size.y));
        var["PerFrame"]["gCameraPosition"]=mpScene->getCamera()->getPosition();
        var["PerFrame"]["gViewProjection"]=mpResources->getFrameState().viewProjection;
        var["gReceiverPosition"]=mpResources->getTexture("gDiffuseDepth");
        var["gReceiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");
    }
    mpResolve->execute(context, uint3(mpResources->getScreenSize(), 1));
    context->uavBarrier(mpResources->getTexture("gPhotonRadiance").get());
    if (mSettings.gameMode && mSettings.surfaceMode >= 3u) context->uavBarrier(mpResources->getTexture("sspmGameSecondaryFlux").get());
    if (mSettings.profile) mTimers[2]->end();
}

void SSPM::splatPhotons(RenderContext* context)
{
    if (mSettings.profile) mTimers[3]->begin();
    if (mSettings.splitEstimate)
    {
        auto horizontal=mpIndirectHorizontal->getRootVar();
        horizontal["PerFrame"]["screenDim"]=mpResources->getScreenSize();
        horizontal["PerFrame"]["gIndirectRadius"]=mSettings.indirectRadius;
        if(mSettings.densityMode==1u) horizontal["PerFrame"]["gCameraPosition"]=mpScene->getCamera()->getPosition();
        horizontal["gIndirectFluxBits"]=mpIndirectFluxBits;
        horizontal["gReceiverPosition"]=mpResources->getTexture("gDiffuseDepth");
        horizontal["gReceiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");
        horizontal["gReceiverSurface"]=mpResources->getTexture("sspmReceiverSurface");
        horizontal["gHorizontalOutput"]=mpResources->getTexture("sspmGameIndirectHorizontal");
        if(mSettings.surfaceFlux) horizontal["gPhotonRadiance"]=mpResources->getTexture("gPhotonRadiance");
        if(mSettings.densityMode==2u) horizontal["gBoundaryOutput"]=mpBoundaryHorizontal;
        if(mSettings.fastDensity)
        {
            horizontal["gPhotonRadiance"]=mpResources->getTexture("gPhotonRadiance");
            horizontal["gDirectOutput"]=mpResources->getTexture("sspmGameDirectHorizontal");
        }
        if(mSettings.surfaceBoundary)
        {
            // 复用合成前尚未使用的输出纹理作 7-tap 通量/面积临时存储。
            horizontal["gDirectOutput"]=mpResources->getTexture("gPhotonImage");
        }
        if(mSettings.surfaceBoundary>=2u) horizontal["gBoundaryPrimaryTiles"]=mpBoundaryPrimaryTiles;
        mpIndirectHorizontal->execute(context,uint3(mpResources->getScreenSize(),1));
        context->uavBarrier(mpResources->getTexture("sspmGameIndirectHorizontal").get());
        if(mSettings.densityMode==2u) context->uavBarrier(mpBoundaryHorizontal.get());
        if(mSettings.fastDensity) context->uavBarrier(mpResources->getTexture("sspmGameDirectHorizontal").get());
        if(mSettings.surfaceBoundary) context->uavBarrier(mpResources->getTexture("gPhotonImage").get());
    }
    auto var = mpSplat->getRootVar();
    var["PerFrame"]["screenDim"] = mpResources->getScreenSize();
    if (!(mSettings.gameMode && mSettings.surfaceMode>=2u) && !mSettings.surfaceBoundary) var["gPosW"] = mpResources->getTexture("gPosW");
    if(!(mSettings.gameMode && mSettings.splitEstimate && (mSettings.fastDensity || mSettings.surfaceBoundary)))
        var["gPhotonRadiance"] = mpResources->getTexture("gPhotonRadiance");
    var["gPhotonRadianceFinal"] = mpResources->getTexture("gPhotonRadianceFinal");
    if (mSettings.gameMode && mSettings.splitEstimate)
    {
        var["PerFrame"]["gIndirectRadius"]=mSettings.indirectRadius;
        if(mSettings.densityMode==1u) var["PerFrame"]["gCameraPosition"]=mpScene->getCamera()->getPosition();
        var["gIndirectHorizontal"]=mpResources->getTexture("sspmGameIndirectHorizontal");
        if(mSettings.densityMode==2u) var["gBoundaryHorizontal"]=mpBoundaryHorizontal;
        if(mSettings.fastDensity) var["gDirectHorizontal"]=mpResources->getTexture("sspmGameDirectHorizontal");
        if(mSettings.surfaceBoundary) var["gDirectHorizontal"]=mpResources->getTexture("gPhotonImage");
        if(mSettings.surfaceBoundary>=2u) var["gBoundaryPrimaryTiles"]=mpBoundaryPrimaryTiles;
        var["gReceiverPosition"]=mpResources->getTexture("gDiffuseDepth");
        var["gReceiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");
        var["gReceiverSurface"]=mpResources->getTexture("sspmReceiverSurface");
    }
    if (mSettings.gameMode && mSettings.surfaceMode>=2u)
    {
        var["PerFrame"]["gSurfaceMode"] = mSettings.surfaceMode;
        var["gReceiverPosition"] = mpResources->getTexture("gDiffuseDepth");
        var["gReceiverNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
        var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
        var["gReceiverOwners"] = mpResources->getTexture("sspmGameReceiverOwners");
        var["gSecondaryPosition"] = mpResources->getTexture("sspmReceiverPosition");
        var["gTerminalNormal"] = mpResources->getTexture("sspmTerminalNormal");
        var["gTerminalSurface"] = mpResources->getTexture("sspmTerminalSurface");
        var["gSecondaryFlux"] = mpResources->getTexture("sspmGameSecondaryFlux");
        var["gSecondaryFinal"] = mpResources->getTexture("sspmGameSecondaryFinal");
    }
    mpSplat->execute(context, uint3(mpResources->getScreenSize(), 1));
    context->uavBarrier(mpResources->getTexture("gPhotonRadianceFinal").get());
    if (mSettings.gameMode && mSettings.surfaceMode >= 3u) context->uavBarrier(mpResources->getTexture("sspmGameSecondaryFinal").get());
    if(mSettings.surfaceBoundary>=2u) estimateBoundaryDensity(context);
    if (mSettings.profile) mTimers[3]->end();
}

void SSPM::postProcess(RenderContext* context)
{
    if (mSettings.profile) mTimers[4]->begin();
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
    var["PerFrame"]["gSurfaceMode"] = mSettings.gameMode ? mSettings.surfaceMode : 0u;
    var["gReceiverPosition"] = mpResources->getTexture("gDiffuseDepth");
    var["gReceiverNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
    var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    var["gTerminalNormal"] = mpResources->getTexture("sspmTerminalNormal");
    var["gTerminalSurface"] = mpResources->getTexture("sspmTerminalSurface");
    var["gSurfaceStatus"] = mpResources->getTexture("sspmGameSurfaceStatus");
    var["gReceiverOwners"] = mpResources->getTexture("sspmGameReceiverOwners");
    var["gSecondaryFinal"] = mpResources->getTexture("sspmGameSecondaryFinal");
    var["gSecondaryPosition"] = mpResources->getTexture("sspmReceiverPosition");
    var["gPhotonRadiance"] = mpResources->getTexture("gPhotonRadiance");
    var["gSecondaryFlux"] = mpResources->getTexture("sspmGameSecondaryFlux");
    var["PerFrame"]["gFuseGame"] = uint32_t(mSettings.gameMode && (mSettings.surfaceMode>=3u || mSettings.splitEstimate));
    var["gRareOwners"]=mpResources->getTexture("sspmGameRareOwners");var["gRareReceivers"]=mpRareReceivers;
    var["gRareTiles"]=mpRareTiles;
    if(mSettings.surfaceBoundary>=2u)
    {
        var["gBoundaryPageIDs"]=mpBoundaryPageIDs;var["gBoundaryPatches"]=mpBoundaryPatches;
        var["gBoundaryFinal"]=mpBoundaryFinal;
        var["gBoundaryPrimaryTiles"]=mpBoundaryPrimaryTiles;
        if(mSettings.surfaceBoundary>=3u) bindBoundaryChart(var["PerFrame"]);
    }
    var["PerFrame"]["gWeightedCamera"] = uint32_t(mSettings.weightedCamera);
    var["finalOutput"] = mpResources->getTexture("finalOutput");
    mpPost->execute(context, uint3(mpResources->getScreenSize(), 1));
    if (mSettings.gameMode && (mSettings.surfaceMode>=3u || mSettings.splitEstimate)) context->uavBarrier(mpResources->getTexture("finalOutput").get());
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
    if (mSettings.profile) mTimers[4]->end();
}

void SSPM::notifySceneUpdates(IScene::UpdateFlags updates)
{
    if (!mSettings.gameMode) return;
    if (mSettings.independentDeposit && is_set(updates, IScene::UpdateFlags::MaterialsChanged)) mProgramsDirty=true;
    const auto lightUpdates = IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightIntensityChanged | IScene::UpdateFlags::LightPropertiesChanged |
        IScene::UpdateFlags::LightCollectionChanged | IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::EmissiveMaterialsChanged | IScene::UpdateFlags::RenderSettingsChanged;
    if (is_set(updates, lightUpdates)) { mLightsDirty = true; refresh(); }
}

void SSPM::execute(RenderContext* context)
{
    if (!mpScene || !mpResources->getWidth() || !mpResources->getHeight()) return;
    updateSurfaceResources();
    const auto updates = mpScene->getUpdates();
    if (is_set(updates, IScene::UpdateFlags::RecompileNeeded)) mProgramsDirty = true;
    if (mSettings.gameMode && mSettings.independentDeposit && is_set(updates, IScene::UpdateFlags::MaterialsChanged)) mProgramsDirty = true;
    const auto lightUpdates = IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightIntensityChanged | IScene::UpdateFlags::LightPropertiesChanged |
        IScene::UpdateFlags::LightCollectionChanged | IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::EmissiveMaterialsChanged | IScene::UpdateFlags::RenderSettingsChanged;
    if (is_set(updates, lightUpdates)) { mLightsDirty = true; refresh(); }
    const auto imageUpdates = IScene::UpdateFlags::CameraMoved | IScene::UpdateFlags::CameraSwitched |
        IScene::UpdateFlags::MaterialsChanged | IScene::UpdateFlags::GeometryMoved | IScene::UpdateFlags::MeshesChanged;
    mStatistics.cameraRefresh=is_set(updates,IScene::UpdateFlags::CameraMoved | IScene::UpdateFlags::CameraSwitched);
    if (is_set(updates, imageUpdates) || !mpResources->getFrameState().historyValid) refresh();
    if (mProgramsDirty) { createPrograms(); refresh(); }
    if (mLightsDirty) createLightSamples(context);
    if (mSettings.profile) mTimers[6]->begin();
    if (mSettings.gameMode && mSettings.surfaceMode >= 3u) buildReceiverLayer(context);
    if(mSettings.surfaceBoundary>=2u) buildBoundaryReceivers(context);
    if (mSettings.profile) mTimers[6]->end();
    mGeneratedThisFrame = mGeneratePending || mSettings.regenerateEveryFrame;
    if (mGeneratedThisFrame) generatePhotons(context);
    splatPhotons(context);
    postProcess(context);
    if (mSettings.profile) mTimers[5]->begin();
    if (mpGameCompose && mSettings.surfaceMode<3u && !mSettings.splitEstimate)
    {
        auto var = mpGameCompose->getRootVar();
        var["PerFrame"]["weightedCamera"] = uint32_t(mSettings.weightedCamera);
        for (const char* name : {"gSpecularRadianceHitDist", "gDiffuseRadianceHitDist", "gPosW", "gLinDepth", "gThp", "gEmissive", "finalOutput"})
            var[name] = mpResources->getTexture(name);
        mpGameCompose->execute(context, uint3(mpResources->getScreenSize(), 1));
        context->uavBarrier(mpResources->getTexture("finalOutput").get());
    }
    if (mSettings.profile)
    {
        mTimers[5]->end();
        for (auto& timer : mTimers) timer->resolve();
    }
    ++mExecutedFrames;
    ++mStatistics.frameSinceReset;
    acknowledgeRefresh();
}

void SSPM::readbackStats(RenderContext* context)
{
    mBoundaryStats={{"mode",mSettings.surfaceBoundary},{"capacityPatches",mSettings.surfaceBoundary>=2u?boundaryCapacity(mSettings.surfaceBoundary):0u},
        {"scope","Current-frame geometry-selected 8x8 receiver patches; real photon packets, no radiance history or image denoising."}};
    mBoundaryStats["projection"]=mSettings.surfaceBoundary>=3u?"six orthographic surface charts, sparse geometry only":"original pinhole";
    mBoundaryStats["matchedWorldBandwidth"]=mSettings.surfaceBoundary>=4u;
    mBoundaryStats["matchedWorldIndirectBandwidth"]=mSettings.surfaceBoundary>=5u;
    mBoundaryStats["separableWorldGlobalDensity"]=mSettings.surfaceBoundary==4u;
    if(mSettings.surfaceBoundary>=3u)
    {
        mBoundaryStats["directionResolution"]=kBoundaryCubeSide;mBoundaryStats["planeSlotsPerTile"]=8u;
        const auto& bounds=mpScene->getSceneBounds();const auto extent=bounds.extent();const auto center=bounds.center();
        const float side=std::max({.01f,extent.x,extent.y,extent.z})*1.01f;
        mBoundaryStats["chartCenterWorld"]={center.x,center.y,center.z};
        mBoundaryStats["chartSideWorld"]=side;mBoundaryStats["chartCellSizeWorld"]=side/float(kBoundaryCubeSide);
        mBoundaryStats["worldBandwidthMetric"]=mSettings.surfaceBoundary>=4u?
            "inverse local projection Jacobian diagonal; cell-integrated positive weights; bounded halo, minimum half cell":"fixed chart texel count";
    }
    if(mSettings.surfaceBoundary>=2u)
    {
        const auto allocator=context->readBuffer<uint32_t>(mpBoundaryAllocator.get());
        if(mSettings.surfaceBoundary>=3u) mBoundaryStats["worldChartsActive"]=allocator.at(2)!=0u;
        mBoundaryStats["requestedPatches"]=allocator.at(0);mBoundaryStats["planeSlotCollisions"]=allocator.at(1);
        mBoundaryStats["affectedTerminalPixels"]=allocator.at(3);mBoundaryStats["capacityOverflow"]=allocator.at(4);
        // 仅保存最后验收报告时读取，不在正常帧内同步或据此改变算法。
        const auto cells=context->readBuffer<uint32_t>(mpBoundaryCells.get());
        uint32_t valid=0,nonzero=0;
        const uint32_t count=std::min(allocator.at(0),boundaryCapacity(mSettings.surfaceBoundary))*64u;
        for(uint32_t cell=0;cell<count;++cell)
        {
            float area;std::memcpy(&area,&cells.at(cell*8u+3u),sizeof(area));
            valid+=uint32_t(std::isfinite(area)&&area>0.f);
            nonzero+=uint32_t((cells.at(cell*8u)|cells.at(cell*8u+1u)|cells.at(cell*8u+2u)|
                cells.at(cell*8u+4u)|cells.at(cell*8u+5u)|cells.at(cell*8u+6u))!=0u);
        }
        mBoundaryStats["validReceiverCells"]=valid;mBoundaryStats["cellsWithPhotonFlux"]=nonzero;
    }
    mPhotonDiagnostics = {{"enabled",mSettings.gameMode && mSettings.photonDiagnostics}, {"available",false}, {"categories",nullptr}};
    if (mpDiagnosticMoments)
    {
        const auto words = context->readBuffer<uint32_t>(mpDiagnosticMoments.get());
        if (words.size() != kDiagnosticBuckets*kDiagnosticCategories*8u) throw std::runtime_error("Invalid photon diagnostic buffer.");
        const char* names[] = {"directIncoming", "indirectIncoming", "causticIncoming", "directDeposited",
            "indirectDeposited", "causticDeposited", "invalidDiffuseGlobal", "invalidDiffuseCaustic",
            "indirectWithoutSpecularAfterDiffuse", "indirectWithSpecularAfterDiffuse"};
        nlohmann::ordered_json categories;
        for (uint32_t category=0; category<kDiagnosticCategories; ++category)
        {
            double rgb[3] = {};
            double squared[3] = {};
            float maximum = 0.f;
            uint64_t count = 0;
            for (uint32_t bucket=0; bucket<kDiagnosticBuckets; ++bucket)
            {
                const size_t offset = (size_t(category)*kDiagnosticBuckets+bucket)*8u;
                for (uint32_t c=0; c<3u; ++c)
                {
                    float value;
                    std::memcpy(&value,&words[offset+c],sizeof(value));
                    if (!std::isfinite(value) || value < 0.f) throw std::runtime_error("Nonfinite photon diagnostic moment.");
                    rgb[c] += value;
                    std::memcpy(&value,&words[offset+4u+c],sizeof(value));
                    if (!std::isfinite(value) || value < 0.f) throw std::runtime_error("Nonfinite photon diagnostic second moment.");
                    squared[c] += value;
                }
                count += words[offset+3u];
                float bucketMaximum;
                std::memcpy(&bucketMaximum,&words[offset+7u],sizeof(bucketMaximum));
                maximum=std::max(maximum,bucketMaximum);
            }
            categories[names[category]] = {{"events",count}, {"sumRGB",{rgb[0],rgb[1],rgb[2]}},
                {"sumSquaredRGB",{squared[0],squared[1],squared[2]}},{"maxPacketChannelFlux",maximum},
                {"linearSrgbLuminance", .2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]}};
        }
        mPhotonDiagnostics["available"] = true;
        mPhotonDiagnostics["categories"] = std::move(categories);
        mPhotonDiagnostics["bufferPayloadBytes"] = mpDiagnosticMoments->getSize();
        mPhotonDiagnostics["scope"] = mSettings.surfaceFlux ?
            "Current-frame photon flux: incoming moments precede retention; deposited moments include retention compensation, without legacy 100*cos. Not pixel counts or a radiance error estimate." :
            "Last frame, all traced channels before display-component filtering. Incoming moments precede thinning and legacy 100*cos; deposited moments include both. Not pixel counts or a radiance error estimate.";
    }
    mStatistics.rareReceiverCount = mStatistics.rareReceiverOverflow = 0;
    if(mSettings.gameMode && mSettings.surfaceMode>=4u)
    {
        const auto allocator=context->readBuffer<uint32_t>(mpRareAllocator.get());
        mStatistics.rareReceiverCount=allocator.at(0);mStatistics.rareReceiverOverflow=allocator.at(1);
    }
    if (mSettings.gameMode && mSettings.statisticsMode == 0u) { mStatistics.gpuCountersRead = false; return; }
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
    mStatistics.independentArrivals = values[8];
    mStatistics.recoveredArrivals = values[9];
    mStatistics.surfaceRejected = values[10];
    mStatistics.secondaryDeposits = values[11];
    mStatistics.sparseDeposits = values[12];
    mStatistics.gpuCountersRead = true;
}

void SSPM::recordTimings()
{
    if (!mSettings.profile || mTimings.size() >= 10000) return;
    nlohmann::ordered_json row = {{"frame", mExecutedFrames}};
    const char* names[] = {"clearMs", "traceDepositMs", "resolveMs", "densityMs", "projectionMs", "composeMs", "receiverCoverageMs"};
    for (size_t i = 0; i < mTimers.size(); ++i)
        row[names[i]] = i < 3 && !mGeneratedThisFrame ? 0. : mTimers[i]->getElapsedTime();
    mTimings.push_back(std::move(row));
}

void SSPM::renderUI(Gui::Widgets& widget)
{
    if (mSettings.gameMode)
        widget.text(mSettings.densityMode==2u ? "Stage 2 / single-frame quality candidate" :
            (mSettings.splitEstimate ? "Stage 1 / separate indirect Global density" : "Legacy density / retained control"));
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
    else
    {
        widget.text("Fresh photons every frame; no image denoising");
        const Gui::DropdownList sequences={{0,"Legacy refresh sequence"},{1,"Continuous photon sequence"},{2,"Stable light samples"}};
        changed |= widget.dropdown("Photon sequence",sequences,settings.photonSequence);
        changed |= widget.var("Global deposit retention", settings.rejectionProbability, .05f, 1.f, .05f);
        const Gui::DropdownList roulette = {{0, "Original luminance"}, {1, "Max RGB after first diffuse"},
            {2, "Max RGB after second diffuse"}, {3, "Max RGB after third diffuse"}, {4,"RGB L2 continuation"}};
        changed |= widget.dropdown("Photon continuation", roulette, settings.rouletteMode);
        changed |= widget.checkbox("Stratified light emission", settings.stratifiedEmission);
        const Gui::DropdownList counters = {{0, "Off"}, {1, "Original atomic counters"}, {2, "Wave-aggregated counters"}};
        changed |= widget.dropdown("SSPM statistics", counters, settings.statisticsMode);
        const Gui::DropdownList surface = {{0, "Legacy reference"}, {1, "Photon deposits only"}, {2, "Checked first layer"},
            {3, "Checked two layers"}, {4,"Checked + sparse fallback"}};
        changed |= widget.dropdown("Receiver surface checks", surface, settings.surfaceMode);
        changed |= widget.checkbox("Independent diffuse deposits", settings.independentDeposit);
        const Gui::DropdownList components = {{0,"All Global"}, {1,"Direct first bounce"}, {2,"Indirect later bounces"}};
        changed |= widget.dropdown("Global contribution", components, settings.globalComponent);
        changed |= widget.checkbox("Photon diagnostics (slow)", settings.photonDiagnostics);
        const Gui::DropdownList scatter={{0,"Original directions"},{1,"Receiver-cell sequence"},{2,"Photon-index sequence"},{3,"First two diffuse directions"}};
        changed |= widget.dropdown("Indirect direction sampling",scatter,settings.scatterSampling);
        if (settings.surfaceMode==0u)
        {
            changed |= widget.checkbox("Separate indirect Global density",settings.splitEstimate);
            if (settings.splitEstimate) changed |= widget.var("Indirect support pixels",settings.indirectRadius,3u,7u);
            if (settings.splitEstimate && settings.densityMode==0u && !settings.fastDensity)
                changed |= widget.checkbox("World-area energy / C1",settings.surfaceFlux);
            if(settings.surfaceFlux)
            {
                changed|=widget.checkbox("Smooth Global photon kernel",settings.smoothGlobal);
                const Gui::DropdownList boundary={{0,"C1 control"},{1,"C2 strict geometry"},{2,"C2 sparse receivers"},{3,"V1 sparse surface charts"},{4,"V2 matched surface detail"}};
                changed|=widget.dropdown("Surface boundary",boundary,settings.surfaceBoundary);
            }
        }
        else settings.splitEstimate=false;
        if (widget.button("Original S2 photon sampling"))
        {
            settings.rejectionProbability = .3f; settings.rouletteMode = 0; settings.stratifiedEmission = false; changed = true;
        }
        if (widget.button("Reduce photon noise"))
        {
            settings.rejectionProbability = 1.f; settings.rouletteMode = 1; settings.stratifiedEmission = true; changed = true;
        }
        if (widget.button("A/B: Balanced control"))
        {
            settings.surfaceFlux=false;
            settings.depositMode=0;settings.densityMode=0;settings.traceMode=0;settings.fastDensity=false;settings.cacheLightLayout=false;
            settings.photonCount = 3000000;
            settings.rejectionProbability = 1.f;
            settings.rouletteMode = 1;
            settings.stratifiedEmission = true;
            settings.surfaceMode = 0;
            settings.independentDeposit = false;
            settings.statisticsMode = 1;
            settings.globalComponent = 0;
            settings.photonDiagnostics = false;
            settings.scatterSampling = 0;
            settings.splitEstimate = false;
            changed = true;
        }
        if (widget.button("A/B: Surface B candidate"))
        {
            settings.surfaceFlux=false;
            settings.depositMode=0;settings.densityMode=0;settings.traceMode=0;settings.fastDensity=false;settings.cacheLightLayout=false;
            settings.photonCount = 3000000;
            settings.rejectionProbability = 1.f;
            settings.rouletteMode = 1;
            settings.stratifiedEmission = true;
            settings.surfaceMode = 4;
            settings.independentDeposit = true;
            settings.statisticsMode = 1;
            settings.globalComponent = 0;
            settings.photonDiagnostics = false;
            settings.scatterSampling = 0;
            settings.splitEstimate = false;
            changed = true;
        }
    }
    if (mSettings.gameMode && widget.button("Stage 1: Same frame budget"))
    {
        settings.surfaceFlux=false;
        settings.depositMode=0;settings.densityMode=0;settings.traceMode=0;settings.fastDensity=false;settings.cacheLightLayout=false;
        settings.photonCount=2600000;settings.rejectionProbability=1.f;
        settings.rouletteMode=1;settings.stratifiedEmission=true;
        settings.surfaceMode=0;settings.independentDeposit=false;settings.statisticsMode=1;
        settings.globalComponent=0;settings.photonDiagnostics=false;settings.scatterSampling=0;
        settings.splitEstimate=true;settings.indirectRadius=7;changed=true;
    }
    if (mSettings.gameMode && widget.button("Stage 1: Quality / 3M photons"))
    {
        settings.surfaceFlux=false;
        settings.depositMode=0;settings.densityMode=0;settings.traceMode=0;settings.fastDensity=false;settings.cacheLightLayout=false;
        settings.photonCount=3000000;settings.rejectionProbability=1.f;
        settings.rouletteMode=1;settings.stratifiedEmission=true;
        settings.surfaceMode=0;settings.independentDeposit=false;settings.statisticsMode=1;
        settings.globalComponent=0;settings.photonDiagnostics=false;settings.scatterSampling=0;
        settings.splitEstimate=true;settings.indirectRadius=7;changed=true;
    }
    if (mSettings.gameMode && widget.button("Stage 2: Quality candidate"))
    {
        settings.surfaceFlux=false;
        // 候选保留独立入口，原有预设仍恢复其完整的对照设置。
        settings.photonCount=2650000;settings.samplingMode=1;settings.rejectionProbability=1.f;
        settings.rouletteMode=2;settings.stratifiedEmission=true;
        settings.surfaceMode=0;settings.independentDeposit=false;settings.statisticsMode=0;
        settings.globalComponent=0;settings.photonDiagnostics=false;settings.scatterSampling=0;
        settings.splitEstimate=true;settings.indirectRadius=7;
        settings.depositMode=0;settings.densityMode=2;settings.traceMode=2;settings.fastDensity=false;
        settings.cacheLightLayout=true;
        changed=true;
    }
    if (mSettings.gameMode && widget.button("C1: Surface flux / calibrated"))
    {
        settings.surfaceFlux=true;settings.photonCount=2600000;settings.samplingMode=1;
        settings.surfaceBoundary=0;
        settings.rejectionProbability=1.f;settings.rouletteMode=1;settings.stratifiedEmission=true;
        settings.surfaceMode=0;settings.independentDeposit=false;settings.statisticsMode=0;
        settings.globalComponent=0;settings.photonDiagnostics=false;settings.scatterSampling=0;
        settings.splitEstimate=true;settings.indirectRadius=7;settings.depositMode=0;settings.densityMode=0;
        settings.traceMode=0;settings.fastDensity=false;settings.cacheLightLayout=false;
        changed=true;
    }
    if(!settings.splitEstimate) { settings.fastDensity=false;settings.densityMode=0; }
    if(!settings.splitEstimate || settings.densityMode!=0u || settings.fastDensity) settings.surfaceFlux=false;
    if(!settings.surfaceFlux) {settings.surfaceBoundary=0;settings.smoothGlobal=false;}
    if(settings.scatterSampling!=0u) settings.traceMode=0;
    if (changed) setSettings(settings);
    if (widget.button("Regenerate photons")) refresh();
}
} // namespace hrender
