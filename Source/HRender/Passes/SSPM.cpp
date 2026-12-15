#include "SSPM.h"
#include "PathSobolDirections.h"
#include "Scene/Lights/LightCollection.h"
#include "Scene/Material/Material.h"
#include "Scene/Material/StandardMaterial.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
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
constexpr uint32_t kMaxBeamRecords = 1u << 20;
constexpr uint32_t kGlobalReplayCapacity = 1u << 20;
constexpr uint32_t kGlobalReplayStride = 48u;
constexpr uint32_t kMaxPhotonContinuations = 2'600'000u;
constexpr uint32_t kPhotonPathStatBounces = 64u;
constexpr uint32_t kPhotonPathStatShards = 64u;
constexpr uint32_t kPhotonPathStatValues = 12u;
constexpr uint32_t kMaxPhotonPrefixRays = 2'600'000u;
constexpr uint32_t kPhotonPrefixCounterShards = 256u;
constexpr uint32_t kOpticalTriangleLimit = 1u << 19;
constexpr uint32_t kOpticalBlockSize = 64u;
const auto kReceiverGeometryChanges = IScene::UpdateFlags::GeometryMoved | IScene::UpdateFlags::GeometryChanged |
    IScene::UpdateFlags::MeshesChanged | IScene::UpdateFlags::MaterialsChanged | IScene::UpdateFlags::DisplacementChanged |
    IScene::UpdateFlags::CurvesMoved | IScene::UpdateFlags::CustomPrimitivesMoved | IScene::UpdateFlags::SDFGeometryChanged |
    IScene::UpdateFlags::RenderSettingsChanged | IScene::UpdateFlags::RecompileNeeded;
constexpr uint32_t kEmissionGroupSize = 4096u;
constexpr uint32_t kAggregateCapacity = 1u << 25;
uint32_t beamRecordSize(uint32_t mode) { return mode ? 64u : 56u; } // CausticBeamRecord.slangh
constexpr uint32_t kRareReceiverCapacity = 16384;
constexpr uint32_t kBoundaryPatchCapacity = 4096;
constexpr uint32_t kBoundaryCubeSide = 512;
constexpr uint32_t kBoundaryNearCubeSide = 1024;
constexpr uint32_t kNearGuideBins=4096;
constexpr uint32_t kNearGuideStride=kNearGuideBins+2u; // CDF 的两个端点以及该灯的混合比例。
uint32_t boundaryCapacity(const SSPM::Settings& settings)
{
    if (settings.globalRefractedSupport) return 32768u;
    return settings.surfaceBoundary >= 3u ? 16384u : kBoundaryPatchCapacity;
}
constexpr uint32_t kDiagnosticBuckets = 1024;
constexpr uint32_t kDiagnosticCategories = 10;
constexpr char kShaderRoot[] = "HRender/Shaders/SSPM/";
uint32_t pathSequenceHash(uint32_t x)
{
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;
    return x;
}

std::array<uint32_t, kEmissionGroupSize> makeEmissionOrder()
{
    std::array<uint32_t, kEmissionGroupSize> order;
    order.fill(~0u);
    for (uint32_t ordinal = 0; ordinal < kEmissionGroupSize; ++ordinal)
    {
        const uint32_t gray = ordinal ^ (ordinal >> 1u);
        uint32_t x = 0, y = 0;
        for (uint32_t bit = 0; bit < 12u; ++bit)
        {
            if ((gray & (1u << bit)) == 0u) continue;
            x ^= kPathSobolDirections[bit];
            y ^= kPathSobolDirections[32u + bit];
        }
        // 发射引导用第一维选择 CDF 区间。排序按第一维的九位、第二维的三位分层。
        const uint32_t bin = ((x >> 23u) << 3u) | (y >> 29u);
        if (order[bin] != ~0u) throw std::logic_error("Sobol emission order is not a permutation.");
        order[bin] = ordinal;
    }
    return order;
}
}

SSPM::SSPM() : SSPM(Settings{}) {}
SSPM::SSPM(const Settings& settings) : RenderPass("SSPM") { setSettings(settings); }

void SSPM::setSettings(const Settings& settings)
{
    if (settings.causticScanline > CausticScanline::kLinePyramidMode || (settings.causticScanline &&
        (!settings.gameMode || !settings.causticFootprint || settings.worldFootprint != 2u || !(settings.referenceAlignment & 2u) ||
         settings.fluxField || settings.beamAggregation || settings.structuredCaustics)))
        throw std::invalid_argument("Caustic scanline comparison requires the game renderer's G world beams without a surface field or H/I.");
    if ((settings.causticScanline == 41u || settings.causticScanline == 42u) && !settings.statisticsMode)
        throw std::invalid_argument("Single-fold optical captures require diagnostic counters.");
    if(!std::isfinite(settings.diagnosticBeamScale) || settings.diagnosticBeamScale<.5f || settings.diagnosticBeamScale>4.f ||
        (settings.diagnosticBeamScale!=1.f && (settings.worldFootprint!=2u || settings.beamAggregation || settings.structuredCaustics)))
        throw std::invalid_argument("Diagnostic beam scale requires G/J and scale 0.5..4.");
    if(settings.fluxField && (settings.worldFootprint!=2u || settings.beamAggregation || settings.structuredCaustics ||
        (settings.fluxField!=256u && settings.fluxField!=384u && settings.fluxField!=512u && settings.fluxField!=1024u)))
        throw std::invalid_argument("Flux field requires G, resolution 256, 384, 512 or 1024, without H/I.");
    if (settings.fluxFieldFractional && !settings.fluxField)
        throw std::invalid_argument("Fractional beam coverage requires the surface flux field.");
    if (settings.fluxFieldMode > SurfaceFluxField::kRgbTerminalMode || (settings.fluxFieldMode && !settings.fluxFieldFractional) ||
        ((settings.fluxFieldMode == 6u || settings.fluxFieldMode == 14u || settings.fluxFieldMode >= SurfaceFluxField::kPartialTerminalMode) &&
            !settings.terminalFluxField))
        throw std::invalid_argument("Field modes require fractional coverage. Range culling and partial replay require terminal caustics.");
    if ((settings.fluxFieldMode == 9u || settings.fluxFieldMode == 10u || settings.fluxFieldMode == 15u) && settings.fluxField != 256u)
        throw std::invalid_argument("Hybrid scatter is currently bounded to a 256-cell atlas.");
    if (settings.terminalFluxField && (!settings.fluxFieldFractional || settings.surfaceBoundary != 7u))
        throw std::invalid_argument("Terminal caustics require the fractional flux field and guided receivers.");
    if (settings.cacheReceiverGeometry && settings.surfaceBoundary != 7u)
        throw std::invalid_argument("Receiver geometry caching requires guided receivers.");
    if (settings.photonWorkMode > 4095u || (settings.photonWorkMode & 12u) == 12u || (settings.photonWorkMode & 192u) == 192u ||
        (settings.photonWorkMode && (!settings.consistentTransport || settings.worldFootprint != 2u)))
        throw std::invalid_argument("Photon work mode requires Transport A and G world footprints. Reordering and inline tracing are exclusive.");
    if ((settings.photonWorkMode & 192u) &&
        (settings.photonSequence != 2u || settings.surfaceBoundary != 7u || (settings.photonWorkMode & 8u)))
        throw std::invalid_argument("Photon hit caching requires stable light samples, guided receivers and the DXR hit program.");
    const bool supportsDeferredCaustic = settings.terminalFluxField || settings.causticScanline == CausticScanline::kLinePyramidMode;
    if ((settings.photonWorkMode & 256u) && !supportsDeferredCaustic)
        throw std::invalid_argument("Empty density skipping requires terminal caustics or SS-LPM.");
    if ((settings.photonWorkMode & 1024u) && (!supportsDeferredCaustic || settings.statisticsMode || settings.photonDiagnostics))
        throw std::invalid_argument("Planar Global requires the deferred terminal caustic or SS-LPM path and statistics mode 0.");
    if ((settings.photonWorkMode & 2048u) && !(settings.photonWorkMode & 1024u) && !settings.pureScreenGI)
        throw std::invalid_argument("Native Global atomics require Planar Global or Pure Screen GI.");
    if (settings.photonSplitDepth && (settings.photonSplitDepth == 2u || settings.photonSplitDepth > 12u ||
        !settings.consistentTransport || settings.worldFootprint != 2u || settings.photonDiagnostics ||
        settings.structuredCaustics || settings.rouletteMode == 5u))
        throw std::invalid_argument("Photon continuation compaction requires G transport, depth 3..12, and no path diagnostics or tail thinning.");
    if (settings.globalRefractedSupport && (!settings.surfaceGlobal || !settings.causticFootprint || settings.surfaceBoundary != 7u))
        throw std::invalid_argument("Refracted Global support requires surface Global and caustic footprints.");
    if (settings.globalPageHalo && !settings.globalRefractedSupport)
        throw std::invalid_argument("Page halo expansion requires refracted Global support.");
    if(settings.structuredCaustics && (settings.worldFootprint!=2u || settings.beamAggregation ||
        settings.structuredCaustics<32u || settings.structuredCaustics>1024u))
        throw std::invalid_argument("Structured caustics requires G, grid 32..1024, and no H aggregation.");
    if(settings.beamAggregation && settings.worldFootprint!=2u)
        throw std::invalid_argument("Beam aggregation requires the G world-footprint path.");
    if(settings.beamAggregationLimit==0u || settings.beamAggregationLimit>kAggregateCapacity)
        throw std::invalid_argument("Beam aggregation capacity must be 1..33554432.");
    if (settings.referenceAlignment > 3u || (settings.referenceAlignment && !settings.causticFootprint))
        throw std::invalid_argument("Reference alignment requires caustic footprints and mode 0..3.");
    if (settings.worldFootprint > 3u || (settings.worldFootprint && settings.referenceAlignment != 3u))
        throw std::invalid_argument("World footprints require reference alignment 3 and mode 0..3.");
    if (settings.causticFootprint && !settings.surfaceGlobal)
        throw std::invalid_argument("Caustic footprints require the surface Global preset.");
    if (settings.surfaceGlobal && !settings.adaptiveGuide)
        throw std::invalid_argument("Surface Global requires the adaptive near-field preset.");
    if (settings.adaptiveGuide && (!settings.consistentTransport || settings.surfaceBoundary != 7u))
        throw std::invalid_argument("Adaptive guiding requires Transport A and near-field receiver guiding.");
    if (settings.consistentTransport && (!settings.surfaceFlux || settings.samplingMode != 0u || settings.traceMode != 0u || settings.scatterSampling != 0u))
        throw std::invalid_argument("Transport A requires SurfaceFlux, native sampling and original trace/scatter modes.");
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
    if (settings.surfaceBoundary>7u || (settings.surfaceBoundary && !settings.surfaceFlux))
        throw std::invalid_argument("Surface boundary mode 0..7 requires calibrated SurfaceFlux.");
    // 完整Sobol路径的先导/主批会共享数字移位，未验证独立性前禁止这个组合。
    if(settings.surfaceBoundary==7u && (settings.traceMode==2u || settings.traceMode==4u))
        throw std::invalid_argument("Near-field guiding requires independent pilot sampling; trace modes 2 and 4 are unsupported.");
    if (settings.statisticsMode > 2u) throw std::invalid_argument("SSPM statistics mode must be 0..2.");
    if (settings.surfaceMode > 4u) throw std::invalid_argument("SSPM surface mode must be 0..4.");
    if (settings.globalComponent > 2u) throw std::invalid_argument("Global component must be 0..2.");
    if (settings.indirectRadius<3u || settings.indirectRadius>7u || (settings.splitEstimate && (!settings.gameMode || settings.surfaceMode!=0u)))
        throw std::invalid_argument("Split density requires game legacy receivers and radius 3..7.");
    if (settings.scatterSampling>3u || !std::isfinite(settings.scatterCellSize) || settings.scatterCellSize<=0.f)
        throw std::invalid_argument("Scatter sampling requires mode 0..3 and a positive cell size.");
    if (settings.photonCount == 0 || settings.photonCount > 16000000u || settings.maxBounces == 0 || settings.maxBounces > 64u || settings.samplingMode > 2u || settings.rouletteMode > 5u)
        throw std::invalid_argument("SSPM requires 1..16M photons, 1..64 bounces and sampling mode 0..2.");
    if (settings.rouletteMode == 5u && (!settings.gameMode || settings.surfaceBoundary != 7u || settings.referenceAlignment != 3u))
        throw std::invalid_argument("Quarter-tail experiment requires reference alignment 3 and near surface boundary.");
    if (!(settings.rejectionProbability > 0.f && settings.rejectionProbability <= 1.f) ||
        !(settings.globalRadius > 0.f) || !(settings.causticRadius > 0.f) || !(settings.depthTolerance > 0.f) ||
        !(settings.emissiveScale >= 0.f) || !(settings.roughnessCutoff >= 0.f && settings.roughnessCutoff <= 1.f) ||
        !(settings.bilateralSigma > 0.f) || !(settings.bilateralRangeSigma > 0.f))
        throw std::invalid_argument("SSPM scalar settings are outside their valid ranges.");
    for (float value : {settings.rejectionProbability, settings.roughnessCutoff, settings.depthTolerance, settings.emissiveScale,
                       settings.globalRadius, settings.causticRadius, settings.bilateralSigma, settings.bilateralRangeSigma})
        if (!std::isfinite(value)) throw std::invalid_argument("SSPM settings must be finite.");
    if (settings.photonTailPolicy > 2u ||
        (settings.photonTailPolicy && (!settings.consistentTransport || settings.surfaceBoundary != 7u ||
            !(settings.referenceAlignment & 1u) || settings.rouletteMode == 5u)))
        throw std::invalid_argument("Tail sampling requires guided consistent transport and a path sequence.");
    if (!std::isfinite(settings.photonTailRetention) || settings.photonTailRetention < .125f || settings.photonTailRetention > 1.f)
        throw std::invalid_argument("Tail retention must be in [0.125, 1].");
    mProgramsDirty = mProgramsDirty || mSettings.statisticsMode != settings.statisticsMode ||
        mSettings.surfaceMode != settings.surfaceMode || mSettings.independentDeposit != settings.independentDeposit ||
        mSettings.globalComponent != settings.globalComponent || mSettings.photonDiagnostics != settings.photonDiagnostics ||
        mSettings.scatterSampling != settings.scatterSampling || mSettings.splitEstimate != settings.splitEstimate ||
        mSettings.depositMode != settings.depositMode || mSettings.traceMode != settings.traceMode ||
        mSettings.fastDensity != settings.fastDensity || mSettings.densityMode != settings.densityMode ||
        mSettings.surfaceFlux != settings.surfaceFlux || mSettings.smoothGlobal != settings.smoothGlobal ||
        mSettings.surfaceBoundary != settings.surfaceBoundary || mSettings.consistentTransport != settings.consistentTransport ||
        mSettings.adaptiveGuide != settings.adaptiveGuide || mSettings.surfaceGlobal != settings.surfaceGlobal ||
        mSettings.causticFootprint != settings.causticFootprint ||
        mSettings.referenceAlignment != settings.referenceAlignment ||
        mSettings.worldFootprint != settings.worldFootprint ||
        mSettings.diagnosticBeamScale != settings.diagnosticBeamScale ||
        mSettings.globalReplayInstance != settings.globalReplayInstance ||
        mSettings.fluxField != settings.fluxField ||
        mSettings.fluxFieldFractional != settings.fluxFieldFractional ||
        mSettings.fluxFieldMode != settings.fluxFieldMode || mSettings.photonWorkMode != settings.photonWorkMode ||
        mSettings.causticScanline != settings.causticScanline ||
        mSettings.terminalFluxField != settings.terminalFluxField ||
        mSettings.cacheReceiverGeometry != settings.cacheReceiverGeometry ||
        mSettings.photonSplitDepth != settings.photonSplitDepth ||
        mSettings.photonTailPolicy != settings.photonTailPolicy || mSettings.photonPathStats != settings.photonPathStats ||
        mSettings.globalRefractedSupport != settings.globalRefractedSupport ||
        mSettings.globalPageHalo != settings.globalPageHalo ||
        mSettings.fresnelReflection != settings.fresnelReflection ||
        mSettings.decoupledDirect != settings.decoupledDirect ||
        mSettings.generalPbrGI != settings.generalPbrGI ||
        mSettings.pureScreenGI != settings.pureScreenGI ||
        mSettings.temporalReuse != settings.temporalReuse ||
        mSettings.structuredCaustics != settings.structuredCaustics ||
        mSettings.beamAggregation != settings.beamAggregation ||
        ((mSettings.rouletteMode == 5u) != (settings.rouletteMode == 5u)) ||
        mSettings.samplingMode != settings.samplingMode || mSettings.rejectionProbability != settings.rejectionProbability;
    mDiHistoryValid = false;
    mDiSeedOrdinal = 0u;
    mDiWarmFrames = 0u;
    mGiHistoryValid = false;
    mStabilizeHistoryValid = false;
    mReflHistoryValid = false;
    mHasMeshDeformThisFrame = false;
    mStaticStabilizeFrames = 0u;
    mAnchoredTargetValid = false;
    mLatticeCamValid = false;
    mGuideHistoryValid = false;
    mQuotaFocusValid = false;
    mSettings = settings;
    mPhotonPrefixReady = false;
    if (mSettings.gameMode)
    {
        mSettings.regenerateEveryFrame = true;
        mSettings.useBilateralFilter = false;
    }
    mLightsDirty = true;
    if (mpResources) updateSurfaceResources();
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
    resources->requestTextureResource("sspmDirectRadiance", ResourceFormat::RGBA16Float, ResourceManager::kDefaultFlags, 1, 1);
    resources->requestTextureResource("sspmReflDirectIrrad", ResourceFormat::RGBA16Float, ResourceManager::kDefaultFlags, 1, 1);
    resources->requestTextureResource("sspmPureIndirect", ResourceFormat::RGBA16Float, ResourceManager::kDefaultFlags, 1, 1);
    resources->requestTextureResource("sspmReflIndirect", ResourceFormat::RGBA16Float, ResourceManager::kDefaultFlags, 1, 1);
    resources->initializeResources();
    for (auto& timer : mTimers) timer = GpuTimer::create(resources->getDevice());
    for (auto& timer : mPhotonTimers) timer = GpuTimer::create(resources->getDevice());
    for (auto& timer : mBeamTimers) timer = GpuTimer::create(resources->getDevice());
    mpDirectTimer = GpuTimer::create(resources->getDevice());
    for (auto& timer : mDiSubTimers) timer = GpuTimer::create(resources->getDevice());
    mpPureGiTimer = GpuTimer::create(resources->getDevice());
    for (auto& timer : mGiSubTimers) timer = GpuTimer::create(resources->getDevice());
    context->clearUAV(mpCounters->getUAV().get(), uint4(0));
    Sampler::Desc sampler;
    sampler.setFilterMode(TextureFilteringMode::Linear, TextureFilteringMode::Linear, TextureFilteringMode::Point);
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = TextureAddressingMode::Clamp;
    mpSampler = resources->getDevice()->createSampler(sampler);
    createScreenBuffer();
    return true;
}

void SSPM::setScene(const ref<Scene>& scene)
{
    RenderPass::setScene(scene);
    mSceneProgramsDirty = true;
    mLightsDirty = true;
    mLightLayoutValid = false;
    mLightLayoutBuilds = mLightLayoutReuses = 0;
    mpGenerateProgram.reset();
    mpGenerateVars.reset();
    mpDirectLighting.reset();
    mpDirectSpatialShade.reset();
    mpDirectFilterStoch.reset();
    mpDirectTemporalStoch.reset();
    mpDirectComposite.reset();
    mpEnvMapSampler.reset();
    mpEmissiveSampler.reset();
    mpBoundaryGeometryCache.reset();
    mPhotonPrefixReady = false;
    mDiHistoryValid = false;
    mDiSeedOrdinal = 0u;
    mDiWarmFrames = 0u;
    mGiHistoryValid = false;
    mStabilizeHistoryValid = false;
    mReflHistoryValid = false;
    mHasMeshDeformThisFrame = false;
    mStaticStabilizeFrames = 0u;
    mAnchoredTargetValid = false;
    mLatticeCamValid = false;
    mGuideHistoryValid = false;
    mQuotaFocusValid = false;
    mStaticPhotonOrdinal = 0u;
    mPrevViewProjValid = false;
    mPendingSceneUpdates = IScene::UpdateFlags::None;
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
    mDiHistoryValid = false;
    mDiWarmFrames = 0u;
    mGiHistoryValid = false;
    mStabilizeHistoryValid = false;
    mReflHistoryValid = false;
    mHasMeshDeformThisFrame = false;
    mStaticStabilizeFrames = 0u;
    mPrevViewProjValid = false;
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
    if (mSettings.globalReplayInstance != ~0u)
    {
        if (!mpGlobalReplayRecords) mpGlobalReplayRecords = mpResources->createStructuredBuffer(kGlobalReplayStride, kGlobalReplayCapacity);
        if (!mpGlobalReplayCount) mpGlobalReplayCount = mpResources->createBuffer(4u);
    }
    else
    {
        mpGlobalReplayRecords.reset();
        mpGlobalReplayCount.reset();
    }
    mpResources->updateTextureSize("sspmGameIndirectHorizontal",mSettings.splitEstimate?-1:1,mSettings.splitEstimate?-1:1);
    const bool directOutput=mSettings.fastDensity || mSettings.surfaceBoundary==7u;
    mpResources->updateTextureSize("sspmGameDirectHorizontal",directOutput?-1:1,directOutput?-1:1);
    const bool useDecoupledDirect = mSettings.gameMode && mSettings.decoupledDirect;
    mpResources->updateTextureSize("sspmDirectRadiance", useDecoupledDirect ? -1 : 1, useDecoupledDirect ? -1 : 1);
    mpResources->updateTextureSize("sspmReflDirectIrrad", (useDecoupledDirect && mSettings.fresnelReflection) ? -1 : 1,
                                   (useDecoupledDirect && mSettings.fresnelReflection) ? -1 : 1);
    if (useDecoupledDirect)
    {
        const uint2 diDim = uint2((size.x + 1u) / 2u, (size.y + 1u) / 2u);
        if (any(diDim != mDiReservoirDim) || !mpDiReservoirs[0] || !mpDiMidReservoirs || !mpDiPrevPosW[0] || !mpDiStochHist[0] || !mpDiStochPing || !mpDiStochPong)
        {
            mDiReservoirDim = diDim;
            mDiHistoryValid = false;
            const uint32_t pxCount = diDim.x * diDim.y;
            auto device = mpResources->getDevice();
            const auto texFlags = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
            for (uint32_t i = 0u; i < 2u; ++i)
            {
                mpDiReservoirs[i]   = mpResources->createStructuredBuffer(32u, pxCount);
                mpDiPrevPosW[i]     = device->createTexture2D(diDim.x, diDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
                mpDiPrevNormInst[i] = device->createTexture2D(diDim.x, diDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
                mpDiStochHist[i]    = device->createTexture2D(diDim.x, diDim.y, ResourceFormat::RGBA16Float, 1, 1, nullptr, texFlags);
            }
            mpDiStochPing     = device->createTexture2D(diDim.x, diDim.y, ResourceFormat::RGBA16Float, 1, 1, nullptr, texFlags);
            mpDiStochPong     = device->createTexture2D(diDim.x, diDim.y, ResourceFormat::RGBA16Float, 1, 1, nullptr, texFlags);
            mpDiMidReservoirs = mpResources->createStructuredBuffer(32u, pxCount);
        }
    }
    else
    {
        for (uint32_t i = 0u; i < 2u; ++i)
        {
            mpDiReservoirs[i].reset();
            mpDiPrevPosW[i].reset();
            mpDiPrevNormInst[i].reset();
            mpDiStochHist[i].reset();
        }
        mpDiStochPing.reset();
        mpDiStochPong.reset();
        mpDiMidReservoirs.reset();
        mDiReservoirDim = {0, 0};
        mDiHistoryValid = false;
    }
    const bool usePureGi = mSettings.gameMode && mSettings.pureScreenGI;
    mpResources->updateTextureSize("sspmPureIndirect", usePureGi ? -1 : 1, usePureGi ? -1 : 1);
    mpResources->updateTextureSize("sspmReflIndirect", (usePureGi && mSettings.fresnelReflection) ? -1 : 1,
                                   (usePureGi && mSettings.fresnelReflection) ? -1 : 1);
    if (usePureGi)
    {
        const uint2 giDim = uint2((size.x + 3u) / 4u, (size.y + 3u) / 4u);
        if (any(giDim != mPureGiDim) || !mpScreenGiPosArea || !mpScreenGiSecPosArea || !mpGiHistIrrad[0])
        {
            mPureGiDim = giDim;
            mGiHistoryValid = false;
            auto device = mpResources->getDevice();
            const auto texFlags = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
            mpScreenGiPosArea     = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
            mpScreenGiNormInst    = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
            mpScreenGiPing        = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
            mpScreenGiPong        = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
            mpScreenGiDirPing     = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA16Float, 1, 1, nullptr, texFlags);
            mpScreenGiDirPong     = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA16Float, 1, 1, nullptr, texFlags);
            mpScreenGiSecPosArea  = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
            mpScreenGiSecNormInst = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
            mpScreenGiSecPing     = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
            mpScreenGiSecPong     = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
            mpScreenGiSecDirPing  = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA16Float, 1, 1, nullptr, texFlags);
            mpScreenGiSecDirPong  = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA16Float, 1, 1, nullptr, texFlags);
            for (uint32_t i = 0u; i < 2u; ++i)
            {
                mpGiPrevPosArea[i]     = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
                mpGiPrevNormInst[i]    = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
                mpGiPrevSecPosArea[i]  = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
                mpGiPrevSecNormInst[i] = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
                mpGiHistIrrad[i]       = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
                mpGiHistDir[i]         = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA16Float, 1, 1, nullptr, texFlags);
                mpGiHistSecIrrad[i]    = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
                mpGiHistSecDir[i]      = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA16Float, 1, 1, nullptr, texFlags);
            }
            mpGiResPick           = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Uint,  1, 1, nullptr, texFlags);
            mpGiResWeight         = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr, texFlags);
            mpGiSecResPick        = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RG32Uint,    1, 1, nullptr, texFlags);
            mpGiSecResWeight      = device->createTexture2D(giDim.x, giDim.y, ResourceFormat::RG32Float,   1, 1, nullptr, texFlags);
            mpScreenGiFlux        = mpResources->createBuffer(size_t(giDim.x) * giDim.y * 12u);
            mpScreenGiDirFlux     = mpResources->createBuffer(size_t(giDim.x) * giDim.y * 16u);
            mpScreenGiSecFlux     = mpResources->createBuffer(size_t(giDim.x) * giDim.y * 12u);
            mpScreenGiSecDirFlux  = mpResources->createBuffer(size_t(giDim.x) * giDim.y * 16u);
            mpSheetGiFlux         = mpResources->createBuffer(64u * 4096u * 12u);
            mpSheetGiIrrad        = mpResources->createStructuredBuffer(16u, 64u * 4096u);
        }
        if (!mpPhotonEmitters)
        {
            mpPhotonEmitters     = mpResources->createStructuredBuffer(32u, 2097152u);
            mpPhotonEmitterCount = mpResources->createBuffer(4u);
            mpDenseBricksL456    = mpResources->createBuffer(9364u * 8u);
            mpFineBrickHash      = mpResources->createBuffer(262144u * 16u);
            mpVoxelHash          = mpResources->createBuffer(1048576u * 8u);
            mpClusterKeys        = mpResources->createBuffer(1048576u * 4u);
            mpClusterData        = mpResources->createBuffer(1048576u * 16u);
            mpClusterReps        = mpResources->createStructuredBuffer(8u, 1048576u * 3u);
            mpBakedClusters      = mpResources->createStructuredBuffer(32u, 1048576u);
            mpCoarseL7Slots      = mpResources->createStructuredBuffer(4u, 1024u);
            mpCoarseL7Count      = mpResources->createBuffer(4u);
            auto* initCtx = mpResources->getDevice()->getRenderContext();
            initCtx->clearUAV(mpClusterData->getUAV().get(), uint4(0u));
            initCtx->clearUAV(mpClusterReps->getUAV().get(), uint4(0u));
            initCtx->uavBarrier(mpClusterData.get());
            initCtx->uavBarrier(mpClusterReps.get());
        }
    }
    else
    {
        mpScreenGiPosArea.reset(); mpScreenGiNormInst.reset(); mpScreenGiPing.reset(); mpScreenGiPong.reset();
        mpScreenGiDirPing.reset(); mpScreenGiDirPong.reset();
        mpScreenGiSecPosArea.reset(); mpScreenGiSecNormInst.reset(); mpScreenGiSecPing.reset(); mpScreenGiSecPong.reset();
        mpScreenGiSecDirPing.reset(); mpScreenGiSecDirPong.reset();
        mpGiResPick.reset(); mpGiResWeight.reset(); mpGiSecResPick.reset(); mpGiSecResWeight.reset();
        for (uint32_t i = 0u; i < 2u; ++i)
        {
            mpGiPrevPosArea[i].reset(); mpGiPrevNormInst[i].reset();
            mpGiPrevSecPosArea[i].reset(); mpGiPrevSecNormInst[i].reset();
            mpGiHistIrrad[i].reset(); mpGiHistDir[i].reset();
            mpGiHistSecIrrad[i].reset(); mpGiHistSecDir[i].reset();
        }
        mGiHistoryValid = false;
        mpScreenGiFlux.reset(); mpScreenGiDirFlux.reset(); mpScreenGiSecFlux.reset(); mpScreenGiSecDirFlux.reset();
        mpSheetGiFlux.reset(); mpSheetGiIrrad.reset();
        mpPhotonEmitters.reset(); mpPhotonEmitterCount.reset(); mpDenseBricksL456.reset();
        mpFineBrickHash.reset(); mpVoxelHash.reset(); mpClusterKeys.reset(); mpClusterData.reset(); mpClusterReps.reset(); mpBakedClusters.reset();
        mpCoarseL7Slots.reset(); mpCoarseL7Count.reset();
        mPureGiDim = {0, 0};
    }
    const bool useShortStabilize = mSettings.gameMode && mSettings.pureScreenGI && mSettings.temporalReuse;
    if (useShortStabilize)
    {
        const bool dimChanged = any(size != mStabilizeDim);
        if (dimChanged || !mpStabilizeInput || !mpStabilizeHist[0])
        {
            mStabilizeDim = size;
            mStabilizeHistoryValid = false;
            mReflHistoryValid = false;
            mStaticStabilizeFrames = 0u;
            auto device = mpResources->getDevice();
            const auto texFlags = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
            mpStabilizeInput = device->createTexture2D(size.x, size.y, ResourceFormat::RGBA16Float, 1, 1, nullptr, texFlags);
            for (uint32_t i = 0u; i < 2u; ++i)
                mpStabilizeHist[i] = device->createTexture2D(size.x, size.y, ResourceFormat::RGBA16Float, 1, 1, nullptr, texFlags);
            mpReflHist[0].reset();
            mpReflHist[1].reset();
        }
        if (mSettings.fresnelReflection)
        {
            if (!mpReflHist[0] || !mpReflHist[1])
            {
                mReflHistoryValid = false;
                auto device = mpResources->getDevice();
                const auto texFlags = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
                for (uint32_t i = 0u; i < 2u; ++i)
                    mpReflHist[i] = device->createTexture2D(size.x, size.y, ResourceFormat::RGBA16Float, 1, 1, nullptr, texFlags);
            }
        }
        else
        {
            mpReflHist[0].reset();
            mpReflHist[1].reset();
            mReflHistoryValid = false;
        }
    }
    else
    {
        mpStabilizeInput.reset();
        mpStabilizeHist[0].reset();
        mpStabilizeHist[1].reset();
        mpReflHist[0].reset();
        mpReflHist[1].reset();
        mStabilizeDim = {0, 0};
        mStabilizeHistoryValid = false;
        mReflHistoryValid = false;
        mStaticStabilizeFrames = 0u;
    }
    const size_t boundaryBytes=mSettings.gameMode && mSettings.splitEstimate && mSettings.densityMode==2u ? size_t(size.x)*size.y*12u : 12u;
    if(!mpBoundaryHorizontal || mpBoundaryHorizontal->getSize()!=boundaryBytes)
        mpBoundaryHorizontal=mpResources->createBuffer(boundaryBytes);
    const uint32_t patchCount=mSettings.surfaceBoundary>=2u?boundaryCapacity(mSettings):1u;
    const uint32_t primaryTileCount=((size.x+7u)/8u)*((size.y+7u)/8u);
    const uint32_t worldTileCount=mSettings.surfaceBoundary>=6u ?
        (kBoundaryNearCubeSide/8u)*(6u*(kBoundaryCubeSide+kBoundaryNearCubeSide)/8u) : 6u*(kBoundaryCubeSide/8u)*(kBoundaryCubeSide/8u);
    const uint32_t tableCount=mSettings.surfaceBoundary>=3u ? primaryTileCount*8u+worldTileCount*8u :
        (mSettings.surfaceBoundary>=2u?primaryTileCount*4u:1u);
    const auto structured=[&](ref<Buffer>& buffer,uint32_t stride,uint32_t count)
    {
        if(!buffer || buffer->getSize()!=size_t(stride)*count)
        {
            buffer=mpResources->createStructuredBuffer(stride,count);
            if (&buffer == &mpBoundaryAllocator) mpResources->getDevice()->getRenderContext()->clearUAV(buffer->getUAV().get(), uint4(0));
        }
    };
    structured(mpBoundaryOwners,4u,tableCount);structured(mpBoundaryPageIDs,4u,tableCount);
    if (mSettings.photonWorkMode & 32u) structured(mpBoundaryDepositKeys, 4u, (tableCount + 3u) / 4u);
    else mpBoundaryDepositKeys.reset();
    structured(mpBoundaryAllocator,4u,mSettings.adaptiveGuide?7u:5u);structured(mpBoundaryPatches,48u,patchCount);
    structured(mpBoundaryCells,32u,patchCount*64u);structured(mpBoundaryFinal,16u,patchCount*64u);
    if (mSettings.surfaceGlobal) structured(mpGlobalPageFluxArea, sizeof(float4), patchCount);
    else mpGlobalPageFluxArea.reset();
    if (mSettings.causticFootprint)
    {
        // 焦散只记录 L-S*-D 前缀，每条主批光路最多一条记录。G 按真实预算分配，
        // 不能让 GPU 执行顺序决定哪些光子退回点核；F 的历史容量保留作对照。
        structured(mpBeamRecords,beamRecordSize(mSettings.worldFootprint),mSettings.worldFootprint>=2u ?
            std::max(mSettings.photonCount,mStatistics.allocatedPhotons) : std::min(kMaxBeamRecords,mSettings.photonCount));
        if (!mpBeamDrawArgs)
            mpBeamDrawArgs=mpResources->createBuffer(32,ResourceBindFlags::ShaderResource|ResourceBindFlags::UnorderedAccess|ResourceBindFlags::IndirectArg);
    }
    else {mpBeamRecords.reset();mpBeamDrawArgs.reset();}
    if (mSettings.causticScanline == 13u) structured(mpFilmBeams, 48u, mpBeamRecords->getElementCount());
    else mpFilmBeams.reset();
    if (mSettings.causticScanline >= 19u && mSettings.causticScanline != CausticScanline::kLinePyramidMode) structured(mpPathFolds, 4u, mpBeamRecords->getElementCount());
    else mpPathFolds.reset();
    if (mSettings.worldFootprint && mSettings.causticFootprint)
    {
        auto device=mpResources->getDevice();
        const uint2 coarse=(size+uint2(3))/4u;
        const auto flags=ResourceBindFlags::ShaderResource|ResourceBindFlags::UnorderedAccess|ResourceBindFlags::RenderTarget;
        if(!mpBeamCoarseFlux || mpBeamCoarseFlux->getWidth()!=coarse.x || mpBeamCoarseFlux->getHeight()!=coarse.y)
            mpBeamCoarseFlux=device->createTexture2D(coarse.x,coarse.y,ResourceFormat::RGBA32Float,1,1,nullptr,flags);
        if(!mpBeamSafeMask || mpBeamSafeMask->getWidth()!=size.x || mpBeamSafeMask->getHeight()!=size.y)
        {
            mpBeamSafeMask=device->createTexture2D(size.x,size.y,ResourceFormat::R32Uint,1,1,nullptr,flags);
            mpBeamStencil=device->createTexture2D(size.x,size.y,ResourceFormat::D32FloatS8Uint,1,1,nullptr,ResourceBindFlags::DepthStencil);
        }
    }
    else {mpBeamCoarseFlux.reset();mpBeamSafeMask.reset();mpBeamStencil.reset();}
    if(mSettings.worldFootprint==2u)
    {
        const auto coarse=(size+uint2(3u))/4u;
        const auto flags=ResourceBindFlags::ShaderResource|ResourceBindFlags::UnorderedAccess|ResourceBindFlags::RenderTarget;
        auto device=mpResources->getDevice();
        if(!mpBeamMonoFlux || mpBeamMonoFlux->getWidth()!=size.x || mpBeamMonoFlux->getHeight()!=size.y)
            mpBeamMonoFlux=device->createTexture2D(size.x,size.y,ResourceFormat::R32Float,1,1,nullptr,flags);
        if(!mpBeamMonoCoarse || mpBeamMonoCoarse->getWidth()!=coarse.x || mpBeamMonoCoarse->getHeight()!=coarse.y)
            mpBeamMonoCoarse=device->createTexture2D(coarse.x,coarse.y,ResourceFormat::R32Float,1,1,nullptr,flags);
        if(!mpBeamClassArgs)
            mpBeamClassArgs=mpResources->createBuffer(96,ResourceBindFlags::UnorderedAccess|ResourceBindFlags::IndirectArg);
        const auto beamCapacity=uint32_t(mpBeamRecords->getSize()/64u);
        structured(mpBeamDrawIndices,4u,beamCapacity*2u);structured(mpBeamProjection,12u,beamCapacity);
        structured(mpBeamReceiverBounds,16u,std::max(1u,mpScene?mpScene->getGeometryInstanceCount():0u));
    }
    else {mpBeamMonoFlux.reset();mpBeamMonoCoarse.reset();mpBeamClassArgs.reset();mpBeamReceiverBounds.reset();mpBeamDrawIndices.reset();mpBeamProjection.reset();}
    if(mSettings.beamAggregation)
    {
        const auto dim=(size+uint2(3u))/4u;
        structured(mpAggregateTiles,32u,dim.x*dim.y);
        structured(mpAggregateBoundary,8u,kAggregateCapacity);
        if(!mpAggregateArgs) mpAggregateArgs=mpResources->createBuffer(32u,ResourceBindFlags::UnorderedAccess|ResourceBindFlags::IndirectArg);
        const auto flags=ResourceBindFlags::ShaderResource|ResourceBindFlags::UnorderedAccess|ResourceBindFlags::RenderTarget;
        for(auto* texture:{&mpAggregateC0,&mpAggregateC1})
            if(!*texture || (*texture)->getWidth()!=dim.x || (*texture)->getHeight()!=dim.y)
                *texture=mpResources->getDevice()->createTexture2D(dim.x,dim.y,ResourceFormat::RGBA32Float,1,1,nullptr,flags);
    }
    else {mpAggregateTiles.reset();mpAggregateBoundary.reset();mpAggregateArgs.reset();mpAggregateC0.reset();mpAggregateC1.reset();}
    structured(mpBoundaryDemand,8u,tableCount);structured(mpBoundaryPrimaryTiles,32u,mSettings.surfaceBoundary>=2u?primaryTileCount:1u);
    if(mSettings.surfaceBoundary==7u)
    {
        const uint32_t minGuideLights = mpScene ? std::max(1u, uint32_t(mpScene->getActiveAnalyticLights().size())) : 1u;
        mGuideLightCount = std::max(mGuideLightCount, minGuideLights);
        structured(mpGuideHistogram,4u,2u*kNearGuideBins*mGuideLightCount);
        structured(mpGuideCdf,4u,kNearGuideStride*mGuideLightCount);
    }
    else {mpGuideHistogram.reset();mpGuideCdf.reset();}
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
    for (const auto& buffer : {mpSecondaryFluxBits, mpRareReceivers, mpRareAllocator, mpRareTiles, mpIndirectFluxBits, mpPathDirections, mpBoundaryHorizontal,mpGuideHistogram,mpGuideCdf})
        if (buffer) bytes += buffer->getSize();
    for(const auto& buffer:{mpBoundaryOwners,mpBoundaryPageIDs,mpBoundaryAllocator,mpBoundaryPatches,mpBoundaryCells,mpBoundaryFinal,
                           mpBoundaryDemand,mpBoundaryPrimaryTiles,mpGlobalPageFluxArea,mpBeamRecords,mpBeamDrawArgs,mpFilmBeams,mpPathFolds,
                           mpBeamClassArgs,mpBeamDrawIndices,mpBeamProjection,mpBeamReceiverBounds,
                           mpAggregateTiles,mpAggregateBoundary,mpAggregateArgs})
        if(buffer) bytes+=buffer->getSize();
    for(const auto& [name,texture]:std::array<std::pair<const char*,ref<Texture>>,2>{{
        {"beamMonoFine",mpBeamMonoFlux},{"beamMonoCoarse",mpBeamMonoCoarse}}})
    {
        if(!texture) continue;
        const uint64_t payload=uint64_t(texture->getWidth())*texture->getHeight()*4u;
        bytes+=payload;
        textures.push_back({{"name",name},{"width",texture->getWidth()},{"height",texture->getHeight()},{"bytes",payload}});
    }
    for(const auto& texture:{mpAggregateC0,mpAggregateC1})
        if(texture) bytes+=uint64_t(texture->getWidth())*texture->getHeight()*16u;
    if(mpStructuredCaustics) bytes+=mpStructuredCaustics->storageBytes();
    if(mpFluxField) bytes+=mpFluxField->storageBytes();
    if (mpPlanarGlobalAtlas) bytes += mpPlanarGlobalAtlas->storageBytes();
    for (const auto& buffer : {mpScreenGiFlux, mpScreenGiDirFlux, mpScreenGiSecFlux, mpScreenGiSecDirFlux, mpSheetGiFlux, mpSheetGiIrrad,
                               mpPhotonEmitters, mpPhotonEmitterCount, mpDenseBricksL456, mpFineBrickHash, mpVoxelHash, mpClusterKeys, mpClusterData,
                               mpBakedClusters, mpCoarseL7Slots, mpCoarseL7Count})
        if (buffer) bytes += buffer->getSize();
    for (const auto& tex : {mpScreenGiPosArea, mpScreenGiNormInst, mpScreenGiPing, mpScreenGiPong,
                            mpScreenGiSecPosArea, mpScreenGiSecNormInst, mpScreenGiSecPing, mpScreenGiSecPong,
                            mpGiResPick, mpGiResWeight,
                            mpGiPrevPosArea[0], mpGiPrevPosArea[1], mpGiPrevNormInst[0], mpGiPrevNormInst[1],
                            mpGiPrevSecPosArea[0], mpGiPrevSecPosArea[1], mpGiPrevSecNormInst[0], mpGiPrevSecNormInst[1],
                            mpGiHistIrrad[0], mpGiHistIrrad[1], mpGiHistSecIrrad[0], mpGiHistSecIrrad[1]})
        if (tex) bytes += uint64_t(tex->getWidth()) * tex->getHeight() * 16u;
    for (const auto& tex : {mpScreenGiDirPing, mpScreenGiDirPong, mpScreenGiSecDirPing, mpScreenGiSecDirPong,
                            mpGiHistDir[0], mpGiHistDir[1], mpGiHistSecDir[0], mpGiHistSecDir[1]})
        if (tex) bytes += uint64_t(tex->getWidth()) * tex->getHeight() * 8u;
    for (const auto& buffer : {mpBoundaryGeometryCache, mpBoundaryCacheFlags, mpBoundaryCacheCounters})
        if (buffer) bytes += buffer->getSize();
    if (mpBoundaryDepositKeys) bytes += mpBoundaryDepositKeys->getSize();
    if (mpPhotonContinuations) bytes += mpPhotonContinuations->getSize() + mpPhotonContinuationCount->getSize();
    if (mpPhotonPrefixHits) bytes += mpPhotonPrefixHits->getSize() + mpPhotonPrefixCounters->getSize();
    for (const auto& buffer : {mpOpticalRanges, mpOpticalBlocks, mpOpticalTriangles})
        if (buffer) bytes += buffer->getSize();
    return {{"payloadBytes",bytes}, {"textures",textures},
        {"scope","Optional surface resources only; excludes driver alignment, deferred release and shader caches."}};
}

void SSPM::createPrograms()
{
    const auto traceDevice = mpResources->getDevice();
    const bool useSer = (mSettings.photonWorkMode & 4u) &&
        traceDevice->isFeatureSupported(Device::SupportedFeatures::ShaderExecutionReorderingAPI);
    const bool useInlineTrace = (mSettings.photonWorkMode & 8u) && !mpScene->hasProceduralGeometry() &&
        traceDevice->isFeatureSupported(Device::SupportedFeatures::RaytracingTier1_1);
    mPhotonPrefixDepth = !mpScene->hasProceduralGeometry() && !(mSettings.gameMode && mSettings.temporalReuse) &&
        traceDevice->isFeatureSupported(Device::SupportedFeatures::ShaderExecutionReorderingAPI) ? (mSettings.photonWorkMode & 192u) >> 6u : 0u;
    const bool materialHitGroups = (mSettings.photonWorkMode & 2u) != 0u && !useInlineTrace;
    const bool sslpmCaustic = mSettings.causticScanline == CausticScanline::kLinePyramidMode;
    const bool deferTerminal = (mSettings.terminalFluxField || sslpmCaustic) && !mSettings.photonDiagnostics && mSettings.statisticsMode == 0u;
    const bool trackNarrowDeposits = mSettings.causticScanline >= 33u && !sslpmCaustic && mSettings.splitEstimate;
    ProgramDesc desc;
    desc.addShaderModules(mpScene->getShaderModules());
    desc.addShaderLibrary(std::string(kShaderRoot) + "Generate.rt.slang");
    const auto sceneConformances = mpScene->getTypeConformances();
    if (!materialHitGroups) desc.addTypeConformances(sceneConformances);
    if ((useSer || mPhotonPrefixDepth) && traceDevice->getType() == Device::Type::D3D12)
        desc.addCompilerArguments({"-Xdxc", "-disable-payload-qualifiers", "-Xdxc", "-enable-lifetime-markers"});
    const bool generalPbr = mSettings.gameMode && mSettings.generalPbrGI;
    mGenerateEnvActive = generalPbr && mpScene->useEnvLight() && mpScene->getEnvMap() != nullptr;
    const uint32_t basePayloadSize = mSettings.causticFootprint || mSettings.scatterSampling != 0u || mSettings.traceMode == 5u ? 112u : 96u;
    desc.setMaxPayloadSize(basePayloadSize + (mPhotonPrefixDepth ? sizeof(uint32_t) : 0u) + (generalPbr ? 16u : 0u));
    desc.setMaxAttributeSize(mpScene->getRaytracingMaxAttributeSize());
    desc.setMaxTraceRecursionDepth(1);
    auto sbt = RtBindingTable::create(1, 1, mpScene->getGeometryCount());
    sbt->setRayGen(materialHitGroups ? desc.addRayGen("rayGen", sceneConformances) : desc.addRayGen("rayGen"));
    sbt->setMiss(0, desc.addMiss("miss"));
    if (materialHitGroups)
    {
        const auto& materials = mpScene->getMaterialSystem();
        for (auto type : materials.getMaterialTypes())
        {
            const auto geometry = mpScene->getGeometryIDs(Scene::GeometryType::TriangleMesh, type);
            if (!geometry.empty())
                sbt->setHitGroup(0, geometry, desc.addHitGroup("closestHit", "anyHit", "", materials.getTypeConformances(type), to_string(type)));
        }
    }
    else if (mpScene->hasGeometryType(Scene::GeometryType::TriangleMesh))
        sbt->setHitGroup(0, mpScene->getGeometryIDs(Scene::GeometryType::TriangleMesh), desc.addHitGroup("closestHit", "anyHit"));
    auto defines = mpScene->getSceneDefines();
    const uint32_t effectiveGlobalComp = mSettings.gameMode
        ? ((mSettings.decoupledDirect && mSettings.globalComponent == 0u) ? 2u : mSettings.globalComponent)
        : 0u;
    defines.add("HRENDER_STATISTICS_MODE", std::to_string(mSettings.gameMode ? mSettings.statisticsMode : 1u));
    defines.add("HRENDER_GAME_SURFACE", std::to_string(mSettings.gameMode ? mSettings.surfaceMode : 0u));
    defines.add("HRENDER_GLOBAL_COMPONENT", std::to_string(effectiveGlobalComp));
    defines.add("HRENDER_PHOTON_DIAGNOSTICS", mSettings.gameMode && mSettings.photonDiagnostics ? "1" : "0");
    defines.add("HRENDER_SCATTER_SAMPLING", std::to_string(mSettings.gameMode ? mSettings.scatterSampling : 0u));
    defines.add("HRENDER_SPLIT_ESTIMATE", mSettings.gameMode && mSettings.splitEstimate ? "1" : "0");
    defines.add("HRENDER_SURFACE_FLUX", mSettings.surfaceFlux ? "1" : "0");
    defines.add("HRENDER_SURFACE_BOUNDARY",std::to_string(mSettings.surfaceBoundary));
    defines.add("HRENDER_CONSISTENT_TRANSPORT", mSettings.consistentTransport ? "1" : "0");
    defines.add("HRENDER_ADAPTIVE_GUIDE", mSettings.adaptiveGuide ? "1" : "0");
    defines.add("HRENDER_SURFACE_GLOBAL", mSettings.surfaceGlobal ? "1" : "0");
    defines.add("HRENDER_CAUSTIC_FOOTPRINT", mSettings.causticFootprint ? "1" : "0");
    defines.add("HRENDER_REFERENCE_ALIGNMENT", std::to_string(mSettings.referenceAlignment));
    defines.add("HRENDER_WORLD_FOOTPRINT", std::to_string(mSettings.worldFootprint));
    defines.add("HRENDER_FULL_TERMINAL_FIELD", mSettings.terminalFluxField ? "1" : "0");
    defines.add("HRENDER_SSLPM_CAUSTIC", sslpmCaustic ? "1" : "0");
    defines.add("HRENDER_DEFER_TERMINAL_CAUSTIC", deferTerminal ? "1" : "0");
    defines.add("HRENDER_TRACK_NARROW_DEPOSITS", trackNarrowDeposits ? "1" : "0");
    defines.add("HRENDER_HOMOGENEOUS_BEAM_BOUNDS", (mSettings.photonWorkMode & 1u) ? "1" : "0");
    defines.add("HRENDER_CACHE_FILM_BEAMS", mSettings.causticScanline == 13u ? "1" : "0");
    defines.add("HRENDER_RECORD_PATH_FOLDS", mSettings.causticScanline >= 19u && !sslpmCaustic ? "1" : "0");
    defines.add("HRENDER_PHOTON_SER", useSer ? "1" : "0");
    defines.add("HRENDER_INLINE_PHOTON_TRACE", useInlineTrace ? "1" : "0");
    defines.add("HRENDER_COMPACT_PHOTON_TAIL", mSettings.photonSplitDepth ? "1" : "0");
    defines.add("HRENDER_SPLIT_AT_FIRST_DIFFUSE", mSettings.photonSplitDepth == 1u ? "1" : "0");
    defines.add("HRENDER_PHOTON_TAIL_POLICY", std::to_string(mSettings.photonTailPolicy));
    defines.add("HRENDER_PHOTON_PATH_STATS", mSettings.photonPathStats ? "1" : "0");
    defines.add("PHOTON_PATH_STAT_SHARDS", std::to_string(kPhotonPathStatShards));
    defines.add("PHOTON_PATH_STAT_VALUES", std::to_string(kPhotonPathStatValues));
    defines.add("HRENDER_ORDER_PHOTON_EMISSION", (mSettings.photonWorkMode & 16u) ? "1" : "0");
    defines.add("HRENDER_INDEXED_BOUNDARY_DEPOSITS", (mSettings.photonWorkMode & 32u) ? "1" : "0");
    defines.add("HRENDER_PHOTON_PREFIX_DEPTH", std::to_string(mPhotonPrefixDepth));
    defines.add("HRENDER_PHOTON_PREFIX_SHARDS", std::to_string(kPhotonPrefixCounterShards));
    const bool cacheOpticalGeometry = (mSettings.photonWorkMode & 512u) != 0u;
    defines.add("HRENDER_OPTICAL_GEOMETRY_CACHE", cacheOpticalGeometry ? "1" : "0");
    const bool pureScreenGi = mSettings.gameMode && mSettings.pureScreenGI;
    const bool planarGlobal = !pureScreenGi && ((mSettings.photonWorkMode & 1024u) != 0u);
    defines.add("HRENDER_PLANAR_GLOBAL", planarGlobal ? "1" : "0");
    defines.add("HRENDER_PURE_SCREEN_GI", pureScreenGi ? "1" : "0");
    if (mSettings.globalReplayInstance != ~0u) defines.add("HRENDER_RECORD_GLOBAL_DEPOSITS", "1");
    bool nativeFloatAtomic = false;
#if FALCOR_NVAPI_AVAILABLE
    nativeFloatAtomic = traceDevice->getType() == Device::Type::D3D12 &&
        traceDevice->getInfo().adapterName.find("NVIDIA") != std::string::npos;
#endif
    const bool nativeGlobalAtomic = planarGlobal && (mSettings.photonWorkMode & 2048u) && nativeFloatAtomic;
    defines.add("HRENDER_PLANAR_GLOBAL_NATIVE_ATOMIC", nativeGlobalAtomic ? "1" : "0");
    defines.add("HRENDER_PURE_SCREEN_GI_NATIVE_ATOMIC", (pureScreenGi && nativeFloatAtomic) ? "1" : "0");
    defines.add("HRENDER_GENERAL_PBR", generalPbr ? "1" : "0");
    defines.add("HRENDER_USE_ENVMAP_SAMPLER", mGenerateEnvActive ? "1" : "0");
    if (mProgramsDirty)
        mpPlanarGlobalAtlas = planarGlobal ? std::make_unique<PlanarGlobalAtlas>(mpResources, mSettings.smoothGlobal, mSettings.profile, generalPbr) : nullptr;
    mpBuildOpticalGeometry.reset();
    mpOpticalRanges.reset();
    mpOpticalBlocks.reset();
    mpOpticalTriangles.reset();
    mOpticalGeometryDirty = true;
    mOpticalBuilds = 0u;
    if (cacheOpticalGeometry)
    {
        ProgramDesc optical;
        optical.addShaderModules(mpScene->getShaderModules());
        optical.addShaderLibrary(std::string(kShaderRoot) + "OpticalGeometry.cs.slang").csEntry("main");
        optical.addTypeConformances(sceneConformances);
        mpBuildOpticalGeometry = ComputePass::create(traceDevice, optical, mpScene->getSceneDefines());
    }
    mpPhotonPrefixHits.reset();
    mpPhotonPrefixCounters.reset();
    mPhotonPrefixReady = false;
    mpPhotonContinuations.reset();
    mpPhotonContinuationCount.reset();
    mpPhotonPathCounts.reset();
    if (mSettings.photonPathStats)
        mpPhotonPathCounts = mpResources->createStructuredBuffer(4u, kPhotonPathStatBounces * kPhotonPathStatValues * kPhotonPathStatShards);
    mpTailReceiverDemand.reset();
    mpCountTailReceivers = mSettings.photonTailPolicy == 2u ? ComputePass::create(traceDevice,
        std::string(kShaderRoot) + "PhotonTailReceivers.cs.slang", "main") : nullptr;
    if ((mSettings.photonWorkMode & 16u) && !mpPhotonEmissionOrder)
    {
        const auto order = makeEmissionOrder();
        mpPhotonEmissionOrder = traceDevice->createStructuredBuffer(sizeof(uint32_t), kEmissionGroupSize,
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, order.data());
    }
    else if ((mSettings.photonWorkMode & 16u) == 0u) mpPhotonEmissionOrder.reset();
    defines.add("HRENDER_STRUCTURED_CAUSTICS",mSettings.structuredCaustics?"1":"0");
    defines.add("HRENDER_DEPOSIT_MODE", std::to_string(mSettings.gameMode ? mSettings.depositMode : 0u));
    defines.add("HRENDER_PREPARED_MATERIAL", mSettings.gameMode && mSettings.traceMode==1u ? "1" : "0");
    const bool alignedSequence=(mSettings.referenceAlignment&1u)!=0u;
    const bool sequence=mSettings.gameMode && (alignedSequence || mSettings.traceMode==2u || mSettings.traceMode==4u || mSettings.traceMode==5u);
    defines.add("HRENDER_PATH_SEQUENCE", mSettings.gameMode && !alignedSequence && mSettings.traceMode==5u ? "2" : (sequence ? "1" : "0"));
    defines.add("HRENDER_RETENTION_ONE",sequence && mSettings.rejectionProbability==1.f ? "1":"0");
    defines.add("HRENDER_QUARTER_DIFFUSE_TAIL",mSettings.gameMode && mSettings.rouletteMode == 5u ? "1" : "0");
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
    mIndependentDepositCompiled = mSettings.consistentTransport || generalPbr;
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

    mpDirectLighting.reset();
    mpDirectSpatialShade.reset();
    mpDirectFilterStoch.reset();
    mpDirectTemporalStoch.reset();
    mpDirectComposite.reset();
    mpEnvMapSampler.reset();
    mDirectLightEnvActive = false;
    mDirectLightEmissiveActive = false;
    const bool needEnvSampler = mGenerateEnvActive || (mSettings.gameMode && mSettings.decoupledDirect && mpScene->useEnvLight() && mpScene->getEnvMap() != nullptr);
    if (needEnvSampler)
        mpEnvMapSampler = std::make_unique<EnvMapSampler>(traceDevice, mpScene->getEnvMap());
    if (mSettings.gameMode && mSettings.decoupledDirect)
    {
        auto* rc = traceDevice->getRenderContext();
        mDirectLightEnvActive = mpScene->useEnvLight() && mpScene->getEnvMap() != nullptr;
        mDirectLightEmissiveActive = false;
        if (mpScene->getRenderSettings().useEmissiveLights)
        {
            auto lc = mpScene->getILightCollection(rc);
            if (lc)
            {
                lc->update(rc);
                if (mpScene->useEmissiveLights() && lc->getActiveLightCount(rc) > 0u)
                {
                    mDirectLightEmissiveActive = true;
                    if (!mpEmissiveSampler)
                        mpEmissiveSampler = std::make_unique<LightBVHSampler>(rc, lc);
                    mpEmissiveSampler->update(rc, lc);
                }
            }
        }
        if (!mDirectLightEmissiveActive) mpEmissiveSampler.reset();
        const uint32_t initAnalyticCount = mpScene->useAnalyticLights() ? mpScene->getLightCount() : 0u;
        bool initDetOnly = !mDirectLightEnvActive && !mDirectLightEmissiveActive && (initAnalyticCount <= 4u);
        if (initDetOnly)
        {
            for (uint32_t i = 0u; i < initAnalyticCount; ++i)
            {
                const auto t = mpScene->getLight(i)->getType();
                if (t != LightType::Point && t != LightType::Directional)
                {
                    initDetOnly = false;
                    break;
                }
            }
        }
        mLastDeterministicDirect = initDetOnly;
        auto directDefines = mpScene->getSceneDefines();
        directDefines.add("PAD_RANDOM_NUMBERS", "0");
        directDefines.add("HRENDER_FRESNEL_REFLECTION", mSettings.fresnelReflection ? "1" : "0");
        directDefines.add("HRENDER_USE_ENVMAP_SAMPLER", mDirectLightEnvActive ? "1" : "0");
        directDefines.add("HRENDER_USE_EMISSIVE_SAMPLER", mDirectLightEmissiveActive ? "1" : "0");
        directDefines.add("HRENDER_DETERMINISTIC_ANALYTIC_ONLY", initDetOnly ? "1" : "0");
        if (mDirectLightEmissiveActive && mpEmissiveSampler)
            directDefines.add(mpEmissiveSampler->getDefines());
        auto makeDiPass = [&](const char* entry)
        {
            ProgramDesc d;
            d.addShaderModules(mpScene->getShaderModules());
            d.addShaderLibrary(std::string(kShaderRoot) + "DirectLighting.cs.slang").csEntry(entry);
            d.addTypeConformances(sceneConformances);
            d.setShaderModel(ShaderModel::SM6_6);
            return ComputePass::create(traceDevice, d, directDefines);
        };
        mpDirectLighting     = makeDiPass("csInitialAndTemporalDI");
        mpDirectSpatialShade = initDetOnly ? nullptr : makeDiPass("csSpatialReuseAndShadeDI");
        mpDirectComposite    = initDetOnly ? nullptr : makeDiPass("csCompositeFullResDI");
        {
            DefineList filterDefs;
            filterDefs.add("HRENDER_DI_FILTER_ONLY", "1");
            filterDefs.add("HRENDER_FRESNEL_REFLECTION", "0");
            ProgramDesc df;
            df.addShaderLibrary(std::string(kShaderRoot) + "DirectLighting.cs.slang").csEntry("csFilterStochasticDI").setShaderModel(ShaderModel::SM6_6);
            mpDirectFilterStoch = ComputePass::create(traceDevice, df, filterDefs);
            ProgramDesc dt;
            dt.addShaderLibrary(std::string(kShaderRoot) + "DirectLighting.cs.slang").csEntry("csTemporalStabilizeStochDI").setShaderModel(ShaderModel::SM6_6);
            mpDirectTemporalStoch = ComputePass::create(traceDevice, dt, filterDefs);
        }
    }

    mpPureGiInit.reset(); mpPureGiBinEmitters.reset(); mpPureGiMipClusters.reset(); mpPureGiBakeClusters.reset();
    mpPureGiSelect.reset(); mpPureGiTrace.reset();
    mpPureGiAtrous.reset(); mpPureGiTemporal.reset(); mpPureGiResolveSheets.reset(); mpPureGiUpsample.reset();
    if (pureScreenGi)
    {
        DefineList lightGiDefs;
        lightGiDefs.add("HRENDER_FRESNEL_REFLECTION", mSettings.fresnelReflection ? "1" : "0");
        lightGiDefs.add("HRENDER_PURE_SCREEN_GI_NATIVE_ATOMIC", nativeFloatAtomic ? "1" : "0");
        lightGiDefs.add("HRENDER_GI_ENABLE_RAYQUERY", "0");
        auto makeLightGiPass = [&](const char* entry)
        {
            ProgramDesc d;
            d.addShaderLibrary(std::string(kShaderRoot) + "PureScreenGI.cs.slang").csEntry(entry).setShaderModel(ShaderModel::SM6_6);
            return ComputePass::create(traceDevice, d, lightGiDefs);
        };
        mpPureGiInit          = makeLightGiPass("csInitScreenGiGrid");
        mpPureGiBinEmitters   = makeLightGiPass("csBinPhotonEmitters");
        mpPureGiMipClusters   = makeLightGiPass("csMipPhotonClusters");
        mpPureGiBakeClusters  = makeLightGiPass("csBakeClusters");
        mpPureGiSelect        = makeLightGiPass("csSelectGiReservoirs");
        mpPureGiAtrous        = makeLightGiPass("csAtrousScreenGi");
        mpPureGiTemporal      = makeLightGiPass("csTemporalStabilizeGi");
        mpPureGiResolveSheets = makeLightGiPass("csResolveSheetGi");
        mpPureGiUpsample      = makeLightGiPass("csUpsamplePureGi");

        auto traceGiDefs = mpScene->getSceneDefines();
        traceGiDefs.add("HRENDER_FRESNEL_REFLECTION", mSettings.fresnelReflection ? "1" : "0");
        traceGiDefs.add("HRENDER_PURE_SCREEN_GI_NATIVE_ATOMIC", nativeFloatAtomic ? "1" : "0");
        traceGiDefs.add("HRENDER_GI_ENABLE_RAYQUERY", "1");
        ProgramDesc td;
        td.addShaderModules(mpScene->getShaderModules());
        td.addShaderLibrary(std::string(kShaderRoot) + "PureScreenGI.cs.slang").csEntry("csTraceGiReservoirs");
        td.addTypeConformances(sceneConformances);
        td.setShaderModel(ShaderModel::SM6_6);
        mpPureGiTrace = ComputePass::create(traceDevice, td, traceGiDefs);
    }

    if (mSettings.surfaceBoundary >= 2u && !pureScreenGi)
    {
        ProgramDesc boundary;
        boundary.addShaderModules(mpScene->getShaderModules());
        boundary.addShaderLibrary(std::string(kShaderRoot) + "BoundaryBuild.rt.slang");
        boundary.addTypeConformances(mpScene->getTypeConformances());
        boundary.setMaxPayloadSize(32); boundary.setMaxAttributeSize(mpScene->getRaytracingMaxAttributeSize());
        boundary.setMaxTraceRecursionDepth(1);
        auto table = RtBindingTable::create(1, 1, mpScene->getGeometryCount());
        table->setRayGen(boundary.addRayGen("rayGen")); table->setMiss(0, boundary.addMiss("miss"));
        table->setHitGroup(0, mpScene->getGeometryIDs(Scene::GeometryType::TriangleMesh), boundary.addHitGroup("closestHit", "anyHit"));
        auto boundaryDefines = mpScene->getSceneDefines();
        boundaryDefines.add("HRENDER_SURFACE_BOUNDARY", std::to_string(mSettings.surfaceBoundary));
        boundaryDefines.add("HRENDER_CAUSTIC_FOOTPRINT", mSettings.causticFootprint ? "1" : "0");
        boundaryDefines.add("HRENDER_BOUNDARY_GEOMETRY_CACHE", mSettings.cacheReceiverGeometry ? "1" : "0");
        mpBoundaryBuild = Program::create(mpResources->getDevice(), boundary, boundaryDefines);
        mpBoundaryVars = RtProgramVars::create(mpResources->getDevice(), mpBoundaryBuild, table);
    }
    else
    {
        mpBoundaryBuild.reset();
        mpBoundaryVars.reset();
    }
    if (mSettings.structuredCaustics)
        mpStructuredCaustics = std::make_unique<StructuredCaustics>(mpResources, mpScene, mSettings.structuredCaustics);
    else
        mpStructuredCaustics.reset();

    mSceneProgramsDirty = false;
    if (!mProgramsDirty)
        return;

    DefineList densityDefines;
    densityDefines.add("HRENDER_FAST_DENSITY",mSettings.fastDensity?"1":"0");
    densityDefines.add("HRENDER_DENSITY_MODE",std::to_string(mSettings.densityMode));
    densityDefines.add("HRENDER_SURFACE_FLUX",mSettings.surfaceFlux?"1":"0");
    densityDefines.add("HRENDER_SURFACE_BOUNDARY",std::to_string(mSettings.surfaceBoundary));
    densityDefines.add("HRENDER_SMOOTH_GLOBAL",mSettings.smoothGlobal?"1":"0");
    densityDefines.add("HRENDER_ADAPTIVE_GUIDE",mSettings.adaptiveGuide?"1":"0");
    densityDefines.add("HRENDER_SURFACE_GLOBAL",mSettings.surfaceGlobal?"1":"0");
    densityDefines.add("HRENDER_GLOBAL_REFRACTED_SUPPORT", mSettings.globalRefractedSupport ? "1" : "0");
    densityDefines.add("HRENDER_GLOBAL_PAGE_HALO", mSettings.globalPageHalo ? "1" : "0");
    densityDefines.add("HRENDER_CAUSTIC_FOOTPRINT",mSettings.causticFootprint?"1":"0");
    densityDefines.add("HRENDER_REFERENCE_ALIGNMENT",std::to_string(mSettings.referenceAlignment));
    densityDefines.add("HRENDER_WORLD_FOOTPRINT",std::to_string(mSettings.worldFootprint));
    densityDefines.add("HRENDER_BEAM_AGGREGATION",mSettings.beamAggregation?"1":"0");
    densityDefines.add("HRENDER_FLUX_FIELD",mSettings.fluxField?"1":"0");
    densityDefines.add("HRENDER_FULL_TERMINAL_FIELD", mSettings.terminalFluxField ? "1" : "0");
    densityDefines.add("HRENDER_PARTIAL_TERMINAL_FIELD", mSettings.fluxFieldMode >= SurfaceFluxField::kPartialTerminalMode ? "1" : "0");
    densityDefines.add("HRENDER_RGB_TERMINAL_FIELD", mSettings.fluxFieldMode == SurfaceFluxField::kRgbTerminalMode ? "1" : "0");
    densityDefines.add("HRENDER_BOUNDARY_GEOMETRY_CACHE", mSettings.cacheReceiverGeometry ? "1" : "0");
    densityDefines.add("HRENDER_INDEXED_BOUNDARY_DEPOSITS", (mSettings.photonWorkMode & 32u) ? "1" : "0");
    densityDefines.add("HRENDER_SKIP_EMPTY_DENSITY", trackNarrowDeposits || (deferTerminal && ((mSettings.photonWorkMode & 256u) || planarGlobal)) ? "1" : "0");
    densityDefines.add("HRENDER_TRACK_NARROW_DEPOSITS", trackNarrowDeposits ? "1" : "0");
    densityDefines.add("HRENDER_PLANAR_GLOBAL", planarGlobal ? "1" : "0");
    densityDefines.add("HRENDER_SSLPM_CAUSTIC", sslpmCaustic ? "1" : "0");
    densityDefines.add("HRENDER_PURE_SCREEN_GI", pureScreenGi ? "1" : "0");
    densityDefines.add("HRENDER_FRESNEL_REFLECTION", (mSettings.gameMode && mSettings.fresnelReflection) ? "1" : "0");
    densityDefines.add("HRENDER_REFL_TEMPORAL", (mSettings.gameMode && mSettings.fresnelReflection && pureScreenGi && mSettings.temporalReuse) ? "1" : "0");
    densityDefines.add("HRENDER_DECOUPLED_DIRECT", (mSettings.gameMode && mSettings.decoupledDirect) ? "1" : "0");
    mpShortStabilize.reset();
    if (mSettings.gameMode && pureScreenGi && mSettings.temporalReuse)
    {
        ProgramDesc sDesc;
        sDesc.addShaderLibrary(std::string(kShaderRoot) + "ShortWindowStabilize.cs.slang").csEntry("main").setShaderModel(ShaderModel::SM6_6);
        mpShortStabilize = ComputePass::create(traceDevice, sDesc);
    }
    mpReplayTerminalCaustics = (mSettings.terminalFluxField && deferTerminal) ? ComputePass::create(traceDevice,
        std::string(kShaderRoot) + "ReplayTerminalCaustics.cs.slang", "main", densityDefines) : nullptr;
    mpPrepareBoundaryGeometryCache = (mSettings.cacheReceiverGeometry && !pureScreenGi) ? ComputePass::create(traceDevice,
        std::string(kShaderRoot) + "BoundaryTag.cs.slang", "prepareGeometryCache", densityDefines) : nullptr;
    if (!mpPrepareBoundaryGeometryCache)
    {
        mpBoundaryGeometryCache.reset();
        mpBoundaryCacheFlags.reset();
        mpBoundaryCacheCounters.reset();
    }
    densityDefines.add("HRENDER_MONO_FLUX",mSettings.worldFootprint==2u?"1":"0");
    const bool skipScreenDensityPasses = sslpmCaustic && pureScreenGi &&
        !mSettings.photonDiagnostics && mSettings.statisticsMode == 0u && mSettings.globalReplayInstance == ~0u &&
        !mSettings.terminalFluxField;
    densityDefines.add("HRENDER_SKIP_LEGACY_POST_DENSITY", skipScreenDensityPasses ? "1" : "0");
    mpPost=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"PostProcess.cs.slang","main",densityDefines);
    mpGuideBuild=mSettings.surfaceBoundary==7u?
        ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"NearGuideCDF.cs.slang","main",densityDefines):nullptr;
    mpGuideDecay=mSettings.surfaceBoundary==7u?
        ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"NearGuideCDF.cs.slang","decayHistogram",densityDefines):nullptr;
    if (!skipScreenDensityPasses)
    {
        mpResolve=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"ResolveFlux.cs.slang","main",densityDefines);
        mpSplat = ComputePass::create(mpResources->getDevice(), std::string(kShaderRoot) +
            (mSettings.gameMode && mSettings.splitEstimate ? "SplitSplat.cs.slang" :
            (mSettings.gameMode && mSettings.surfaceMode>=2u ? "SurfaceSplat.cs.slang" : "Splat.cs.slang")),"main",densityDefines);
        if (mSettings.splitEstimate)
            mpIndirectHorizontal=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"SplitSplat.cs.slang","horizontal",densityDefines);
        else mpIndirectHorizontal.reset();
    }
    else
    {
        mpResolve.reset();
        mpSplat.reset();
        mpIndirectHorizontal.reset();
    }
    if (mSettings.surfaceBoundary >= 2u && !pureScreenGi)
    {
        mpBoundaryClassify=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"BoundaryClassify.cs.slang");
        mpBoundaryTag=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"BoundaryTag.cs.slang","tag",densityDefines);
        mpBoundaryAllocate=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"BoundaryTag.cs.slang","allocate",densityDefines);
        auto screenDefines=densityDefines;
        if(mSettings.surfaceBoundary==4u || mSettings.surfaceBoundary>=6u)
        {
            // 屏内通道沿用原二维程序，不为未启用的世界卷积占用额外共享内存。
            screenDefines.add("HRENDER_SURFACE_BOUNDARY","3");
            screenDefines.add("HRENDER_BOUNDARY_DOMAIN","1");
            auto worldDefines=densityDefines;worldDefines.add("HRENDER_BOUNDARY_DOMAIN","2");
            mpBoundaryWorldDensity=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"BoundaryDensity.cs.slang","main",worldDefines);
        }
        else mpBoundaryWorldDensity.reset();
        mpBoundaryDensity=ComputePass::create(mpResources->getDevice(),std::string(kShaderRoot)+"BoundaryDensity.cs.slang","main",screenDefines);
    }
    else {mpBoundaryClassify.reset();mpBoundaryTag.reset();mpBoundaryAllocate.reset();mpBoundaryDensity.reset();mpBoundaryWorldDensity.reset();}
    mpBoundaryExpandNear = (mSettings.globalPageHalo && !pureScreenGi)
        ? ComputePass::create(mpResources->getDevice(), std::string(kShaderRoot) + "BoundaryTag.cs.slang", "expandNear", densityDefines)
        : nullptr;
    if (mSettings.surfaceGlobal && !skipScreenDensityPasses)
        mpPoolGlobal = ComputePass::create(mpResources->getDevice(), std::string(kShaderRoot) + "SurfaceGlobal.cs.slang", "pool", densityDefines);
    else mpPoolGlobal.reset();
    if (mSettings.causticFootprint)
    {
        auto device=mpResources->getDevice();
        const auto path=std::string(kShaderRoot)+"CausticBeamSplat.slang";
        mpPrepareBeamDraw=ComputePass::create(device,path,"prepareDraw",densityDefines);
        if (mSettings.causticScanline == 0u)
        {
            mpBeamSplat=RasterPass::create(device,path,"vsMain","psMain",densityDefines);
            if(mSettings.worldFootprint==2u)
            {
                auto colorDefines=densityDefines;colorDefines.add("HRENDER_MONO_FLUX","0");
                mpBeamColorSplat=RasterPass::create(device,path,"vsMain","psMain",colorDefines);
                mpClassifyBeamFlux=ComputePass::create(device,path,"classifyFlux",densityDefines);
                mpPrepareBeamClasses=ComputePass::create(device,path,"prepareClasses",densityDefines);
                const auto boundsPath=std::string(kShaderRoot)+"WorldBeamGrid.slang";
                mpClearBeamBounds=ComputePass::create(device,boundsPath,"clearBounds",densityDefines);
                mpGatherBeamBounds=ComputePass::create(device,boundsPath,"gatherBounds",densityDefines);
            }
            else {mpBeamColorSplat.reset();mpClassifyBeamFlux.reset();mpPrepareBeamClasses.reset();mpClearBeamBounds.reset();mpGatherBeamBounds.reset();}
            mpBeamFbo=Fbo::create(device);
            mpBeamNoDepth=DepthStencilState::create(DepthStencilState::Desc().setDepthEnabled(false).setDepthWriteMask(false));
            for(auto pass:{mpBeamSplat,mpBeamColorSplat}) if(pass)
            {
                auto state=pass->getState();
                state->setVao(Vao::create(Vao::Topology::TriangleStrip,VertexLayout::create()));
                state->setRasterizerState(RasterizerState::create(RasterizerState::Desc().setCullMode(RasterizerState::CullMode::None)));
                state->setDepthStencilState(mpBeamNoDepth);
                BlendState::Desc blend;
                blend.setRtBlend(0,true).setRtParams(0,BlendState::BlendOp::Add,BlendState::BlendOp::Add,
                    BlendState::BlendFunc::One,BlendState::BlendFunc::One,BlendState::BlendFunc::Zero,BlendState::BlendFunc::One);
                blend.setRenderTargetWriteMask(0,true,true,true,false);
                if(mSettings.worldFootprint==2u && pass==mpBeamSplat)
                {
                    blend.setRtParams(0,BlendState::BlendOp::Add,BlendState::BlendOp::Add,
                        BlendState::BlendFunc::One,BlendState::BlendFunc::One,BlendState::BlendFunc::One,BlendState::BlendFunc::One);
                    blend.setRenderTargetWriteMask(0,true,true,true,true);
                }
                state->setBlendState(BlendState::create(blend));
            }
            if(mSettings.worldFootprint)
            {
                const auto coarsePath=std::string(kShaderRoot)+"WorldBeamGrid.slang";
                mpBeamMask=RasterPass::create(device,coarsePath,"maskVertex","maskPixel",densityDefines);
                if(mSettings.worldFootprint==2u)
                {
                    mpBeamVisibilityDepth=RasterPass::create(device,coarsePath,"maskVertex","visibilityDepth",densityDefines);
                    auto depthState=mpBeamVisibilityDepth->getState();
                    depthState->setVao(Vao::create(Vao::Topology::TriangleList,VertexLayout::create()));
                    depthState->setRasterizerState(RasterizerState::create(RasterizerState::Desc().setCullMode(RasterizerState::CullMode::None)));
                    depthState->setDepthStencilState(DepthStencilState::create(DepthStencilState::Desc()
                        .setDepthEnabled(true).setDepthWriteMask(true).setDepthFunc(ComparisonFunc::Always)));
                    mpBeamVisibleDepth=DepthStencilState::create(DepthStencilState::Desc()
                        .setDepthEnabled(true).setDepthWriteMask(false).setDepthFunc(ComparisonFunc::LessEqual));
                }
                else {mpBeamVisibilityDepth.reset();mpBeamVisibleDepth.reset();}
                mpBeamUpsample=ComputePass::create(device,coarsePath,"reconstruct",densityDefines);
                mpBeamMaskFbo=Fbo::create(device);
                auto maskState=mpBeamMask->getState();
                maskState->setVao(Vao::create(Vao::Topology::TriangleList,VertexLayout::create()));
                maskState->setRasterizerState(RasterizerState::create(RasterizerState::Desc().setCullMode(RasterizerState::CullMode::None)));
                using Face=DepthStencilState::Face;using Op=DepthStencilState::StencilOp;
                maskState->setDepthStencilState(DepthStencilState::create(DepthStencilState::Desc()
                    .setDepthEnabled(false).setDepthWriteMask(false).setStencilEnabled(true)
                    .setStencilFunc(Face::FrontAndBack,ComparisonFunc::Always).setStencilOp(Face::FrontAndBack,Op::Keep,Op::Keep,Op::IncreaseSaturate)));
                mpBeamEdgeDepth=DepthStencilState::create(DepthStencilState::Desc()
                    .setDepthEnabled(mSettings.worldFootprint==2u).setDepthWriteMask(false).setDepthFunc(ComparisonFunc::LessEqual).setStencilEnabled(true)
                    .setStencilWriteMask(0).setStencilFunc(Face::FrontAndBack,ComparisonFunc::NotEqual));
            }
        }
        else
        {
            mpBeamSplat.reset();mpBeamFbo.reset();mpBeamColorSplat.reset();mpClassifyBeamFlux.reset();mpPrepareBeamClasses.reset();
            mpBeamMask.reset();mpBeamUpsample.reset();mpBeamMaskFbo.reset();mpBeamEdgeDepth.reset();
            mpBeamVisibilityDepth.reset();mpBeamVisibleDepth.reset();mpClearBeamBounds.reset();mpGatherBeamBounds.reset();
        }
        if (mSettings.worldFootprint == 2u && !mSettings.terminalFluxField && mSettings.causticScanline != 0u &&
            mSettings.causticScanline != CausticScanline::kLinePyramidMode)
        {
            const auto boundsPath = std::string(kShaderRoot) + "WorldBeamGrid.slang";
            mpClearBeamBounds = ComputePass::create(device, boundsPath, "clearBounds", densityDefines);
            mpGatherBeamBounds = ComputePass::create(device, boundsPath, "gatherBounds", densityDefines);
        }
    }
    else {mpPrepareBeamDraw.reset();mpBeamSplat.reset();mpBeamFbo.reset();mpBeamColorSplat.reset();mpClassifyBeamFlux.reset();mpPrepareBeamClasses.reset();}
    if(mSettings.beamAggregation)
    {
        auto device=mpResources->getDevice();const auto path=std::string(kShaderRoot)+"CausticBeamSplat.slang";
        mpAggregateBuild=ComputePass::create(device,path,"buildAggregateTiles",densityDefines);
        mpAggregatePrepare=ComputePass::create(device,path,"prepareAggregate",densityDefines);
        mpAggregateResolve=ComputePass::create(device,path,"resolveAggregate",densityDefines);
        mpAggregateSplat=RasterPass::create(device,path,"vsAggregate","psAggregate",densityDefines);
        mpAggregateBoundarySplat=RasterPass::create(device,path,"vsAggregateBoundary","psMain",densityDefines);
        mpAggregateFbo=Fbo::create(device);
        for(auto pass:{mpAggregateSplat,mpAggregateBoundarySplat})
        {
            auto state=pass->getState();state->setVao(Vao::create(Vao::Topology::TriangleStrip,VertexLayout::create()));
            state->setRasterizerState(RasterizerState::create(RasterizerState::Desc().setCullMode(RasterizerState::CullMode::None)));
            BlendState::Desc blend;
            for(uint32_t rt=0;rt<2;++rt)
            {
                blend.setRtBlend(rt,true).setRtParams(rt,BlendState::BlendOp::Add,BlendState::BlendOp::Add,
                    BlendState::BlendFunc::One,BlendState::BlendFunc::One,BlendState::BlendFunc::One,BlendState::BlendFunc::One);
                blend.setRenderTargetWriteMask(rt,true,true,true,true);
            }
            state->setBlendState(BlendState::create(blend));
            state->setDepthStencilState(pass==mpAggregateSplat?mpBeamNoDepth:mpBeamVisibleDepth);
        }
    }
    else {mpAggregateBuild.reset();mpAggregatePrepare.reset();mpAggregateResolve.reset();mpAggregateSplat.reset();mpAggregateBoundarySplat.reset();mpAggregateFbo.reset();}
    if(!mSettings.worldFootprint) {mpBeamMask.reset();mpBeamUpsample.reset();mpBeamMaskFbo.reset();mpBeamEdgeDepth.reset();}
    if(mSettings.worldFootprint!=2u) {mpBeamVisibilityDepth.reset();mpBeamVisibleDepth.reset();mpClearBeamBounds.reset();mpGatherBeamBounds.reset();}
    if (mSettings.fluxField)
        mpFluxField = std::make_unique<SurfaceFluxField>(mpResources, mSettings.fluxField, mSettings.fluxFieldFractional,
            mSettings.fluxFieldMode, mSettings.terminalFluxField);
    else mpFluxField.reset();
    if (mSettings.causticScanline)
    {
        if (!mpCausticScanline || mCompiledScanlineMode != mSettings.causticScanline || mCompiledScanlineStats != mSettings.statisticsMode)
        {
            mpCausticScanline = std::make_unique<CausticScanline>(mpResources, mSettings.causticScanline, mSettings.statisticsMode);
            mCompiledScanlineMode = mSettings.causticScanline;
            mCompiledScanlineStats = mSettings.statisticsMode;
        }
    }
    else
    {
        mpCausticScanline.reset();
        mCompiledScanlineMode = 0u;
    }
    mpScaleReplay=mSettings.diagnosticBeamScale!=1.f ? ComputePass::create(mpResources->getDevice(),
        std::string(kShaderRoot)+"SurfaceFluxField.cs.slang","scaleReplay",DefineList{{"FIELD_SIDE","512"}}) : nullptr;
    mProgramsDirty = false;
}

void SSPM::bindBoundaryChart(const ShaderVar& constants) const
{
    const auto& bounds=mpScene->getSceneBounds();
    const auto extent=bounds.extent();
    constants["chartCenter"]=bounds.center();
    constants["chartSide"]=std::max({.01f,extent.x,extent.y,extent.z})*1.01f;
}

void SSPM::bindCausticKernel(const ShaderVar& constants, bool horizontal) const
{
    const auto camera = mpScene->getCamera();
    const auto& data = camera->getData();
    const auto projection = camera->getProjMatrix();
    const auto size = mpResources->getScreenSize();
    const auto extent = mpScene->getSceneBounds().extent();
    const float axisScale = horizontal ? 2.f / (float(size.x) * projection[0][0]) : 2.f / (float(size.y) * projection[1][1]);
    constants["gCameraPosition"] = data.posW;
    constants["gCameraForward"] = normalize(data.cameraW);
    constants["gPixelAxis"] = axisScale * normalize(horizontal ? data.cameraU : data.cameraV);
    // 以发射路径面密度换算支持半径；视距和接收面倾角另由投影微分处理。
    constants["gCausticWorldRadius"] = 3.5f * std::max({.01f, extent.x, extent.y, extent.z}) /
                                      std::sqrt(float(std::max(1u, mSettings.photonCount)));
}

void SSPM::buildBoundaryReceivers(RenderContext* context)
{
    const auto size=mpResources->getScreenSize();
    const uint32_t capacity=boundaryCapacity(mSettings);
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
    if (mpPlanarGlobalAtlas) mpPlanarGlobalAtlas->bind(tag);
    tag["PerFrame"]["screenDim"]=size;
    tag["PerFrame"]["viewProjMat"]=mpResources->getFrameState().viewProjection;
    if(mSettings.surfaceBoundary>=3u) bindBoundaryChart(tag["PerFrame"]);
    tag["gPosW"]=mpResources->getTexture("gPosW");tag["gTerminalNormal"]=mpResources->getTexture("sspmTerminalNormal");
    tag["gTerminalSurface"]=mpResources->getTexture("sspmTerminalSurface");
    if(mSettings.surfaceBoundary>=6u) tag["gCameraPath"]=mpResources->getTexture("gPathInfo");
    tag["gReceiverPosition"]=mpResources->getTexture("gDiffuseDepth");
    tag["gReceiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");tag["gReceiverSurface"]=mpResources->getTexture("sspmReceiverSurface");
    tag["gBoundaryOwners"]=mpBoundaryOwners;tag["gBoundaryAllocator"]=mpBoundaryAllocator;
    tag["gBoundaryPrimaryTiles"]=mpBoundaryPrimaryTiles;tag["gBoundaryDemand"]=mpBoundaryDemand;
    if (mpBoundaryExpandNear)
    {
        context->uavBarrier(mpBoundaryPageIDs.get());
        tag["gBoundaryPageIDs"] = mpBoundaryPageIDs;
    }
    mpBoundaryTag->execute(context,uint3(size,1));context->uavBarrier(mpBoundaryOwners.get());context->uavBarrier(mpBoundaryAllocator.get());
    context->uavBarrier(mpBoundaryDemand.get());
    if (mpBoundaryExpandNear)
    {
        context->uavBarrier(mpBoundaryPageIDs.get());
        auto expand = mpBoundaryExpandNear->getRootVar();
        expand["PerFrame"]["screenDim"] = size;
        bindBoundaryChart(expand["PerFrame"]);
        expand["gPosW"] = mpResources->getTexture("gPosW");
        expand["gTerminalNormal"] = mpResources->getTexture("sspmTerminalNormal");
        expand["gTerminalSurface"] = mpResources->getTexture("sspmTerminalSurface");
        expand["gBoundaryOwners"] = mpBoundaryOwners;
        expand["gBoundaryPageIDs"] = mpBoundaryPageIDs;
        expand["gBoundaryAllocator"] = mpBoundaryAllocator;
        constexpr uint32_t across = kBoundaryNearCubeSide / 8u;
        mpBoundaryExpandNear->execute(context, uint3(6u * across * across * 8u, 1u, 1u));
        context->uavBarrier(mpBoundaryOwners.get());
        context->uavBarrier(mpBoundaryAllocator.get());
        context->uavBarrier(mpBoundaryPageIDs.get());
        // The buffer held seed owners only until the halo pass finished.
        context->clearUAV(mpBoundaryPageIDs->getUAV().get(), uint4(0xffffffffu));
        context->uavBarrier(mpBoundaryPageIDs.get());
    }
    auto allocate=mpBoundaryAllocate->getRootVar();
    allocate["PerFrame"]["screenDim"]=size;allocate["PerFrame"]["capacity"]=capacity;
    if(mSettings.surfaceBoundary>=3u) bindBoundaryChart(allocate["PerFrame"]);
    allocate["gBoundaryOwners"]=mpBoundaryOwners;allocate["gBoundaryPageIDs"]=mpBoundaryPageIDs;
    allocate["gBoundaryAllocator"]=mpBoundaryAllocator;allocate["gBoundaryPatches"]=mpBoundaryPatches;
    allocate["gPosW"]=mpResources->getTexture("gPosW");allocate["gTerminalNormal"]=mpResources->getTexture("sspmTerminalNormal");
    allocate["gTerminalSurface"]=mpResources->getTexture("sspmTerminalSurface");
    if (mpBoundaryDepositKeys)
    {
        context->clearUAV(mpBoundaryDepositKeys->getUAV().get(), uint4(0));
        context->uavBarrier(mpBoundaryDepositKeys.get());
        allocate["gBoundaryDepositKeys"] = mpBoundaryDepositKeys;
    }
    if(mSettings.surfaceBoundary>=6u) allocate["PerFrame"]["allocationDomain"]=0u;
    mpBoundaryAllocate->execute(context,uint3(uint32_t(mpBoundaryOwners->getSize()/sizeof(uint32_t)),1,1));
    const uint32_t lastDomain=mSettings.causticFootprint?2u:(mSettings.surfaceBoundary>=6u?1u:0u);
    for(uint32_t domain=1;domain<=lastDomain;++domain)
    {
        context->uavBarrier(mpBoundaryAllocator.get());context->uavBarrier(mpBoundaryPageIDs.get());context->uavBarrier(mpBoundaryPatches.get());
        if (mpBoundaryDepositKeys) context->uavBarrier(mpBoundaryDepositKeys.get());
        allocate["PerFrame"]["allocationDomain"]=domain;
        mpBoundaryAllocate->execute(context,uint3(uint32_t(mpBoundaryOwners->getSize()/sizeof(uint32_t)),1,1));
    }
    context->uavBarrier(mpBoundaryPageIDs.get());context->uavBarrier(mpBoundaryPatches.get());context->uavBarrier(mpBoundaryAllocator.get());
    if (mpBoundaryDepositKeys) context->uavBarrier(mpBoundaryDepositKeys.get());
    auto build=mpBoundaryVars->getRootVar();
    const auto projection=mpScene->getCamera()->getProjMatrix();
    build["PerFrame"]["screenDim"]=size;build["PerFrame"]["capacity"]=capacity;
    build["PerFrame"]["viewProjMat"]=mpResources->getFrameState().viewProjection;
    build["PerFrame"]["pixelAreaScale"]=4.f/(std::abs(projection[0][0]*projection[1][1])*float(size.x)*float(size.y));
    if(mSettings.surfaceBoundary>=3u) bindBoundaryChart(build["PerFrame"]);
    build["gBoundaryAllocator"]=mpBoundaryAllocator;build["gBoundaryPatches"]=mpBoundaryPatches;build["gBoundaryCells"]=mpBoundaryCells;
    build["gBoundaryFinal"]=mpBoundaryFinal;
    if (mpPrepareBoundaryGeometryCache)
    {
        const uint32_t worldSlots = mpBoundaryPageIDs->getElementCount() - mpBoundaryPrimaryTiles->getElementCount() * 8u;
        if (!mpBoundaryGeometryCache || mpBoundaryGeometryCache->getElementCount() != worldSlots)
        {
            mpBoundaryGeometryCache = mpResources->createStructuredBuffer(32u, worldSlots);
            mBoundaryCacheGeneration = 0u;
        }
        if (!mpBoundaryCacheFlags || mpBoundaryCacheFlags->getElementCount() != capacity)
            mpBoundaryCacheFlags = mpResources->createStructuredBuffer(4u, capacity);
        if (!mpBoundaryCacheCounters) mpBoundaryCacheCounters = mpResources->createStructuredBuffer(4u, 2u);

        const auto bounds = mpScene->getSceneBounds();
        if (mBoundaryCacheGeneration == 0u || bounds != mBoundaryCacheBounds || is_set(mpScene->getUpdates(), kReceiverGeometryChanges))
        {
            const bool clearCache = mBoundaryCacheGeneration == 0u || mBoundaryCacheGeneration == std::numeric_limits<uint32_t>::max();
            mBoundaryCacheGeneration = clearCache ? 1u : mBoundaryCacheGeneration + 1u;
            if (clearCache)
            {
                context->clearUAV(mpBoundaryGeometryCache->getUAV().get(), uint4(0));
                context->uavBarrier(mpBoundaryGeometryCache.get());
            }
            mBoundaryCacheBounds = bounds;
        }
        context->clearUAV(mpBoundaryCacheCounters->getUAV().get(), uint4(0));
        context->uavBarrier(mpBoundaryCacheCounters.get());
        auto cache = mpPrepareBoundaryGeometryCache->getRootVar();
        cache["PerFrame"]["screenDim"] = size;
        cache["PerFrame"]["capacity"] = capacity;
        cache["PerFrame"]["cacheGeneration"] = mBoundaryCacheGeneration;
        cache["gBoundaryAllocator"] = mpBoundaryAllocator;
        cache["gBoundaryPatches"] = mpBoundaryPatches;
        cache["gBoundaryGeometryCache"] = mpBoundaryGeometryCache;
        cache["gBoundaryCacheFlags"] = mpBoundaryCacheFlags;
        cache["gBoundaryCacheCounters"] = mpBoundaryCacheCounters;
        mpPrepareBoundaryGeometryCache->execute(context, uint3(capacity, 1u, 1u));
        context->uavBarrier(mpBoundaryGeometryCache.get());
        context->uavBarrier(mpBoundaryCacheFlags.get());
        build["gBoundaryGeometryCache"] = mpBoundaryGeometryCache;
        build["gBoundaryCacheFlags"] = mpBoundaryCacheFlags;
    }
    mpScene->raytrace(context,mpBoundaryBuild.get(),mpBoundaryVars,uint3(capacity,64,1));
    if (mpPrepareBoundaryGeometryCache) context->uavBarrier(mpBoundaryGeometryCache.get());
    context->uavBarrier(mpBoundaryCells.get());
    context->uavBarrier(mpBoundaryFinal.get());
}

void SSPM::estimateBoundaryDensity(RenderContext* context)
{
    if (mpPoolGlobal)
    {
        auto var = mpPoolGlobal->getRootVar();
        const uint32_t capacity = boundaryCapacity(mSettings);
        var["PerFrame"]["capacity"] = capacity;
        var["PerFrame"]["screenDim"] = mpResources->getScreenSize();
        var["PerFrame"]["viewProjMat"] = mpResources->getFrameState().viewProjection;
        bindBoundaryChart(var["PerFrame"]);
        var["gBoundaryAllocator"] = mpBoundaryAllocator;
        var["gBoundaryPatches"] = mpBoundaryPatches;
        var["gBoundaryCells"] = mpBoundaryCells;
        if (!mSettings.causticFootprint) var["gBoundaryPrimaryTiles"] = mpBoundaryPrimaryTiles;
        var["gGlobalPageFluxArea"] = mpGlobalPageFluxArea;
        mpPoolGlobal->execute(context, uint3(capacity * 64u, 1, 1));
        context->uavBarrier(mpGlobalPageFluxArea.get());
    }
    for(const auto& pass:{mpBoundaryDensity,mpBoundaryWorldDensity})
    {
        if(!pass) continue;
        auto var=pass->getRootVar();
        if (mpPlanarGlobalAtlas) mpPlanarGlobalAtlas->bind(var);
    if (mSettings.gameMode && mSettings.pureScreenGI && mpCausticScanline)
    {
        auto setOpt = [&](const char* k, const auto& val) { if (var.hasMember(k)) var[k] = val; };
        var["PerFrame"]["gGiDim"] = mPureGiDim;
        var["PerFrame"]["gPureGiSceneCenter"] = mpScene->getSceneBounds().center();
        if (var["PerFrame"].hasMember("gPureGiCameraPos"))
            var["PerFrame"]["gPureGiCameraPos"] = mpScene->getCamera() ? mpScene->getCamera()->getData().posW : float3(0.f);
        setOpt("gScreenGiPosArea", mpScreenGiPosArea);
        setOpt("gScreenGiNormInst", mpScreenGiNormInst);
        setOpt("gScreenGiSecPosArea", mpScreenGiSecPosArea);
        setOpt("gScreenGiSecNormInst", mpScreenGiSecNormInst);
        setOpt("gScreenGiFlux", mpScreenGiFlux);
        setOpt("gScreenGiDirFlux", mpScreenGiDirFlux);
        setOpt("gScreenGiSecFlux", mpScreenGiSecFlux);
        setOpt("gScreenGiSecDirFlux", mpScreenGiSecDirFlux);
        setOpt("gPureGiSheetControl", mpCausticScanline->sslpmSheetControl());
        setOpt("gPureGiSheets", mpCausticScanline->sslpmSheets());
        setOpt("gSheetGiFlux", mpSheetGiFlux);
    }
        var["PerFrame"]["screenDim"]=mpResources->getScreenSize();var["PerFrame"]["capacity"]=boundaryCapacity(mSettings);
        var["PerFrame"]["indirectRadius"]=mSettings.indirectRadius;
        if(pass==mpBoundaryWorldDensity || mSettings.surfaceBoundary==5u)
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
        if (mSettings.terminalFluxField) var["gFieldState"] = mpFluxField->fallbackArgs();
        if (pass == mpBoundaryWorldDensity && mSettings.surfaceGlobal)
            var["gGlobalPageFluxArea"] = mpGlobalPageFluxArea;
        pass->execute(context,uint3(boundaryCapacity(mSettings)*8u,8,1));
    }
    context->uavBarrier(mpBoundaryFinal.get());
}

void SSPM::createLightSamples(RenderContext* context)
{
    const bool generalPbr = mSettings.gameMode && mSettings.generalPbrGI;
    const auto& allActive = mpScene->getActiveAnalyticLights();
    std::vector<uint32_t> analyticIds;
    mEnvLightID = ~0u;
    mGuideEmissiveBase = ~0u;

    const auto& sceneBounds = mpScene->getSceneBounds();
    const float sceneRadius = std::max(0.5f, 0.5f * length(sceneBounds.extent()));
    const float targetR = std::min(sceneRadius * 1.05f, 28.f);
    const float diskArea = float(M_PI) * targetR * targetR;
    const auto lum3 = [](const float3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; };
    double analyticPower = 0.0;
    bool hasGuidedAnalytic = false;

    if (mpScene->useAnalyticLights())
    {
        for (uint32_t i = 0; i < allActive.size(); ++i)
        {
            if (!generalPbr)
            {
                if (allActive[i]->getType() == LightType::Point && allActive[i]->getPower() > 0.f)
                {
                    analyticIds.push_back(i);
                    hasGuidedAnalytic = true;
                }
            }
            else
            {
                const auto& ld = allActive[i]->getData();
                const float lum = lum3(ld.intensity);
                if (!(lum > 0.f) || !std::isfinite(lum)) continue;
                const auto ltype = allActive[i]->getType();
                if (ltype == LightType::Point || ltype == LightType::Directional || ltype == LightType::Distant ||
                    ltype == LightType::Rect || ltype == LightType::Disc || ltype == LightType::Sphere)
                {
                    analyticIds.push_back(i);
                    if (ltype == LightType::Point || ltype == LightType::Rect || ltype == LightType::Disc)
                        hasGuidedAnalytic = true;
                    if (ltype == LightType::Point)
                    {
                        const float omega = ld.openingAngle < float(M_PI) * 0.5f
                            ? 2.f * float(M_PI) * (1.f - std::cos(ld.openingAngle))
                            : 4.f * float(M_PI);
                        analyticPower += double(lum) * omega;
                    }
                    else if (ltype == LightType::Directional || ltype == LightType::Distant)
                    {
                        analyticPower += double(lum) * diskArea;
                    }
                    else
                    {
                        analyticPower += double(lum) * float(M_PI) * std::max(1e-4f, ld.surfaceArea);
                    }
                }
            }
        }
    }
    if (generalPbr && mpScene->useEnvLight() && mpScene->getEnvMap() != nullptr)
    {
        const auto& envMap = mpScene->getEnvMap();
        const float envLum = lum3(envMap->getTint()) * envMap->getIntensity();
        if (envLum > 0.f && std::isfinite(envLum))
        {
            mEnvLightID = static_cast<uint32_t>(allActive.size());
            analyticIds.push_back(mEnvLightID);
            analyticPower += double(envLum) * float(M_PI) * diskArea * 0.35;
        }
    }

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

    const bool emissiveGuided = generalPbr && !triangleIds.empty() && triangles.size() <= 64u;
    if (emissiveGuided)
        mGuideEmissiveBase = static_cast<uint32_t>(allActive.size()) + 1u;

    if (mSettings.surfaceBoundary == 7u)
    {
        mGuideLightCount = generalPbr
            ? std::max(1u, static_cast<uint32_t>(allActive.size()) + 1u + (emissiveGuided ? static_cast<uint32_t>(triangles.size()) : 0u))
            : std::max(1u, static_cast<uint32_t>(allActive.size()));
        updateSurfaceResources();
    }

    // 先导预算从总预算中扣除，主批按自己的真实配额归一化；仅当存在带 guideSlot 的光源时才发射先导批。
    mGuidePilotCount = mSettings.surfaceBoundary == 7u && (hasGuidedAnalytic || emissiveGuided) ? (mSettings.photonCount / 256u) * 16u : 0u;
    const uint32_t photonBudget = mSettings.photonCount - mGuidePilotCount;

    uint32_t analyticCount = 0;
    const auto sourceCount = analyticIds.size() + meshIds.size();
    if (!analyticIds.empty())
    {
        uint32_t provisional = 0u;
        if (!generalPbr || triangleIds.empty())
        {
            provisional = triangleIds.empty() ? photonBudget : static_cast<uint32_t>(double(photonBudget) * analyticIds.size() / sourceCount);
        }
        else
        {
            const bool hasEnvSky = mEnvLightID != ~0u;
            const double emissivePower = totalFlux * std::max(0.f, mSettings.emissiveScale) * (hasEnvSky && sceneRadius > 28.f ? 0.15 : 1.0);
            const double frac = (analyticPower + emissivePower > 0.0)
                ? std::clamp(analyticPower / (analyticPower + emissivePower), 0.25, hasEnvSky ? 0.92 : 0.85)
                : 0.5;
            provisional = static_cast<uint32_t>(double(photonBudget) * frac);
        }
        const auto lightCount = static_cast<uint32_t>(analyticIds.size());
        analyticCount = std::max(lightCount, ((provisional + lightCount - 1) / lightCount) * lightCount);
    }
    const uint32_t emissiveBudget = triangleIds.empty() ? 0u : (photonBudget > analyticCount ? photonBudget - analyticCount : 0u);
    std::vector<uint32_t> photonsPerTriangle(std::max<size_t>(1, triangles.size()), 0);
    uint32_t emissiveCount = 0;
    if (totalFlux > 0.0 && emissiveBudget)
    {
        const bool useViewProximity = generalPbr && sceneRadius > 14.f && mpScene->getCamera() && triangleIds.size() > 64u;
        if (useViewProximity)
        {
            const auto& camData = mpScene->getCamera()->getData();
            const float3 anchorPos = clamp(camData.posW, sceneBounds.minPoint, sceneBounds.maxPoint);
            mLastQuotaFocusPos = anchorPos;
            mQuotaFocusValid = true;

            std::vector<double> weights(triangleIds.size(), 0.0);
            double weightSum = 0.0;
            for (size_t idx = 0; idx < triangleIds.size(); ++idx)
            {
                const auto& tri = triangles[triangleIds[idx]];
                const float3 c = tri.getCenter();
                const float3 toAnchor = anchorPos - c;
                const double dist2Near = std::max(4.0, double(dot(toAnchor, toAnchor)));
                const double dist2Mid  = std::max(16.0, double(dot(toAnchor, toAnchor)));
                const double orient = (dot(tri.normal, toAnchor) > -0.25f * std::sqrt(float(dist2Near))) ? 1.0 : 0.35;
                const double invDistMix = orient * (0.55 / dist2Near + 0.45 / dist2Mid);
                const double w = double(tri.flux) * invDistMix;
                weights[idx] = w;
                weightSum += w;
            }
            for (size_t idx = 0; idx < triangleIds.size(); ++idx)
            {
                const uint32_t id = triangleIds[idx];
                const double uniformShare = double(triangles[id].flux) / totalFlux;
                const double viewShare = (weightSum > 0.0) ? (weights[idx] / weightSum) : uniformShare;
                // 防御性混合分布 (75% 视域邻近重要度 + 25% 全局功率均匀下界)：
                // 既将约四分之三光子预算聚焦于相机视锥邻域，又严格将远端/背向高功率面光源的单光子最大能量上界限制在均匀配额的 4 倍以内，避免单帧极高权重光子斑点。
                const double mixedShare = 0.75 * viewShare + 0.25 * uniformShare;
                const uint32_t count = std::max(1u, static_cast<uint32_t>(std::llround(double(emissiveBudget) * mixedShare)));
                photonsPerTriangle[id] = count;
                emissiveCount += count;
            }
        }
        else
        {
            mQuotaFocusValid = false;
            for (const auto id : triangleIds)
            {
                const auto count = std::max(1u, static_cast<uint32_t>(std::ceil(double(emissiveBudget) * triangles[id].flux / totalFlux)));
                photonsPerTriangle[id] = count;
                emissiveCount += count;
            }
        }
    }
    const uint32_t allocated = analyticCount + emissiveCount;
    // 面光源整数取整可能略超用户预算，主批启动前仍保证每条光路有容量。
    if(mSettings.worldFootprint>=2u && mpBeamRecords->getSize()<size_t(allocated)*64u)
    {
        mpBeamRecords=mpResources->createStructuredBuffer(64u,allocated);
        if (mpFilmBeams) mpFilmBeams=mpResources->createStructuredBuffer(48u,allocated);
        if (mpPathFolds) mpPathFolds=mpResources->createStructuredBuffer(4u,allocated);
        if(mSettings.worldFootprint==2u)
        {
            mpBeamDrawIndices=mpResources->createStructuredBuffer(4u,allocated*2u);
            mpBeamProjection=mpResources->createStructuredBuffer(12u,allocated);
        }
    }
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
        mCachedPhotonBudget==photonBudget && mCachedAnalyticCount==analyticCount &&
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
    mLogicalSampleExtent = emissiveGuided ? cursor : analyticCount;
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
        mCachedPhotonBudget=photonBudget;mCachedAnalyticCount=analyticCount;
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
    if (!mpReceiverLayer)
        mpReceiverLayer = ComputePass::create(mpResources->getDevice(), std::string(kShaderRoot) + "ReceiverLayer.cs.slang");
    if (!mpResolveReceiverLayer)
        mpResolveReceiverLayer = ComputePass::create(mpResources->getDevice(), std::string(kShaderRoot) + "ResolveReceiverLayer.cs.slang");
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
        if (!mpSparseReceiverTag)
            mpSparseReceiverTag = ComputePass::create(mpResources->getDevice(), std::string(kShaderRoot) + "SparseReceiverTag.cs.slang");
        if (!mpResolveSparseReceivers)
            mpResolveSparseReceivers = ComputePass::create(mpResources->getDevice(), std::string(kShaderRoot) + "ResolveSparseReceivers.cs.slang");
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

void SSPM::bindOpticalGeometry(RenderContext* context, const ShaderVar& generator)
{
    if (mOpticalGeometryDirty)
    {
        const uint32_t instances = mpScene->getGeometryInstanceCount();
        std::vector<uint2> ranges(std::max(1u, instances), uint2(0u));
        std::vector<uint2> blocks;
        uint32_t total = 0u;
        for (uint32_t id = 0; id < instances; ++id)
        {
            const auto& instance = mpScene->getGeometryInstance(id);
            if (instance.getType() != Scene::GeometryType::TriangleMesh) continue;
            if (mSettings.gameMode && mSettings.generalPbrGI && instance.materialID < mpScene->getMaterialCount())
            {
                const auto& mat = mpScene->getMaterial(MaterialID{instance.materialID});
                bool optical = mat->getType() == MaterialType::PBRTDielectric || mat->getType() == MaterialType::PBRTConductor;
                if (auto stdMat = dynamic_ref_cast<StandardMaterial>(mat))
                {
                    optical = (stdMat->getSpecularTransmission() > 0.f && stdMat->getRoughness() <= 0.12f) ||
                              (stdMat->getMetallic() >= 0.99f && stdMat->getRoughness() <= 0.06f);
                }
                if (!optical) continue;
            }
            const uint32_t count = mpScene->getMesh(MeshID{instance.geometryID}).getTriangleCount();
            if (count > kOpticalTriangleLimit - total || blocks.size() + (count + kOpticalBlockSize - 1u) / kOpticalBlockSize > 65535u)
                continue;
            ranges[id] = uint2(total, count);
            for (uint32_t base = 0; base < count; base += kOpticalBlockSize) blocks.emplace_back(id, base);
            total += count;
        }
        const auto upload = [&](ref<Buffer>& buffer, const std::vector<uint2>& values)
        {
            const uint32_t count = uint32_t(values.size());
            if (!buffer || buffer->getElementCount() != count)
                buffer = mpResources->createStructuredBuffer(8u, count, ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, values.data());
            else context->updateBuffer(buffer.get(), values.data());
        };
        upload(mpOpticalRanges, ranges);
        if (!mpOpticalTriangles || mpOpticalTriangles->getElementCount() != std::max(1u, total))
            mpOpticalTriangles = mpResources->createStructuredBuffer(64u, std::max(1u, total));
        if (!blocks.empty())
        {
            upload(mpOpticalBlocks, blocks);
            auto build = mpBuildOpticalGeometry->getRootVar();
            mpScene->bindShaderData(build["gScene"]);
            build["gBuildRanges"] = mpOpticalRanges;
            build["gBuildBlocks"] = mpOpticalBlocks;
            build["gBuildTriangles"] = mpOpticalTriangles;
            mpBuildOpticalGeometry->execute(context, uint3(uint32_t(blocks.size()) * kOpticalBlockSize, 1u, 1u));
            context->uavBarrier(mpOpticalTriangles.get());
        }
        mOpticalTriangleCount = total;
        mOpticalGeometryDirty = false;
        ++mOpticalBuilds;
    }
    generator["gBeamTriangleRanges"] = mpOpticalRanges;
    generator["gBeamTriangles"] = mpOpticalTriangles;
}

bool SSPM::canSkipLegacyScreenDensity() const
{
    const bool globalCovered = (mSettings.gameMode && mSettings.pureScreenGI) ||
        (mpPlanarGlobalAtlas && mpPlanarGlobalAtlas->allReceiversMapped());
    return mSettings.causticScanline == CausticScanline::kLinePyramidMode &&
        globalCovered &&
        !mSettings.photonDiagnostics && mSettings.statisticsMode == 0u &&
        mSettings.globalReplayInstance == ~0u;
}

void SSPM::generatePhotons(RenderContext* context)
{
    const bool skipLegacyDensity = canSkipLegacyScreenDensity();
    if (mSettings.profile) mTimers[0]->begin();
    if (mpPlanarGlobalAtlas) mpPlanarGlobalAtlas->clear(context);
    if (!skipLegacyDensity)
    {
        context->clearUAV(mpFluxBits->getUAV().get(), uint4(0));
        if (mSettings.splitEstimate) context->clearUAV(mpIndirectFluxBits->getUAV().get(),uint4(0));
    }
    if (mpGlobalReplayCount)
    {
        context->clearUAV(mpGlobalReplayCount->getUAV().get(), uint4(0));
        context->uavBarrier(mpGlobalReplayCount.get());
    }
    if (mSettings.gameMode && mSettings.surfaceMode >= 3u && !skipLegacyDensity) context->clearUAV(mpSecondaryFluxBits->getUAV().get(), uint4(0));
    context->clearUAV(mpCounters->getUAV().get(), uint4(0));
    if (mpBeamDrawArgs)
    {
        context->clearUAV(mpBeamDrawArgs->getUAV().get(),uint4(0));
        context->uavBarrier(mpBeamDrawArgs.get());
    }
    if (mpDiagnosticMoments) context->clearUAV(mpDiagnosticMoments->getUAV().get(), uint4(0));
    if (mpScatterRanks) context->clearUAV(mpScatterRanks->getUAV().get(),uint4(0));
    if (mSettings.profile) { mTimers[0]->end(); mTimers[1]->begin(); }
    if(mpStructuredCaustics) mpStructuredCaustics->generate(context,mSettings.enableCaustic && mSettings.maxBounces>=2u,mSettings.profile);
    auto var = mpGenerateVars->getRootVar();
    if (mpBuildOpticalGeometry) bindOpticalGeometry(context, var);
    if (mpPlanarGlobalAtlas) mpPlanarGlobalAtlas->bind(var);
    if (mSettings.gameMode && mSettings.pureScreenGI && mpCausticScanline)
    {
        auto setRoot = [&](const char* k, const auto& val) { if (var.hasMember(k)) var[k] = val; };
        if (var.hasMember("PerFrame"))
        {
            auto pf = var["PerFrame"];
            if (pf.hasMember("gGiDim")) pf["gGiDim"] = mPureGiDim;
            if (pf.hasMember("gPureGiSceneCenter")) pf["gPureGiSceneCenter"] = mpScene->getSceneBounds().center();
            if (pf.hasMember("gPureGiCameraPos"))
                pf["gPureGiCameraPos"] = mpScene->getCamera() ? mpScene->getCamera()->getData().posW : float3(0.f);
        }
        setRoot("gScreenGiPosArea", mpScreenGiPosArea);
        setRoot("gScreenGiNormInst", mpScreenGiNormInst);
        setRoot("gScreenGiSecPosArea", mpScreenGiSecPosArea);
        setRoot("gScreenGiSecNormInst", mpScreenGiSecNormInst);
        setRoot("gScreenGiFlux", mpScreenGiFlux);
        setRoot("gScreenGiDirFlux", mpScreenGiDirFlux);
        setRoot("gScreenGiSecFlux", mpScreenGiSecFlux);
        setRoot("gScreenGiSecDirFlux", mpScreenGiSecDirFlux);
        setRoot("gPureGiSheetControl", mpCausticScanline->sslpmSheetControl());
        setRoot("gPureGiSheets", mpCausticScanline->sslpmSheets());
        setRoot("gSheetGiFlux", mpSheetGiFlux);
        setRoot("gPhotonEmitters", mpPhotonEmitters);
        setRoot("gPhotonEmitterCount", mpPhotonEmitterCount);
    }
    if (mpGlobalReplayRecords)
    {
        var["PerFrame"]["gGlobalReplayInstance"] = mSettings.globalReplayInstance;
        var["PerFrame"]["gGlobalReplayCapacity"] = kGlobalReplayCapacity;
        var["gGlobalReplayRecords"] = mpGlobalReplayRecords;
        var["gGlobalReplayCount"] = mpGlobalReplayCount;
    }
    if(mpStructuredCaustics) mpStructuredCaustics->bindGenerator(var);
    auto cb = var["PerFrame"];
    if (mSettings.causticFootprint)
    {
        var["gBeams"]=mpBeamRecords;
        if (mpFilmBeams) var["gFilmBeams"]=mpFilmBeams;
        if (mpPathFolds) var["gPathFolds"]=mpPathFolds;
        var["gBeamDrawArgs"]=mpBeamDrawArgs;
        if(mSettings.worldFootprint==2u && !mSettings.terminalFluxField && mSettings.causticScanline != CausticScanline::kLinePyramidMode) var["gBeamReceiverBounds"]=mpBeamReceiverBounds;
    }
    cb["screenDim"] = mpResources->getScreenSize();
    cb["viewProjMat"] = mpResources->getFrameState().viewProjection;
    if (mEvidenceSamplePending || mSettings.photonSequence == 2u)
    {
        mStatistics.samplingOrdinal = 0u;
    }
    else
    {
        mStatistics.samplingOrdinal = uint32_t(mSettings.photonSequence == 1u ? mExecutedFrames : mStatistics.frameSinceReset);
    }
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
    cb["gRouletteMode"] = mSettings.gameMode ? (mSettings.rouletteMode == 5u ? 3u : mSettings.rouletteMode) : 0u;
    cb["gSkipPhotonDeposits"] = mSettings.photonTraceOnly;
    if (mSettings.photonTailPolicy) cb["gPhotonTailRetention"] = mSettings.photonTailRetention;
    if (mpPhotonPathCounts)
    {
        context->clearUAV(mpPhotonPathCounts->getUAV().get(), uint4(0));
        context->uavBarrier(mpPhotonPathCounts.get());
        var["gPhotonPathCounts"] = mpPhotonPathCounts;
    }
    cb["gStratifiedEmission"] = uint32_t(mSettings.gameMode && mSettings.stratifiedEmission);
    cb["gPhotonsPerAnalytic"] = mStatistics.activeAnalyticLights ? mStatistics.analyticPhotons / mStatistics.activeAnalyticLights : 0u;
    if (mSettings.worldFootprint) cb["gMeshEmissionCount"] = mStatistics.emissivePhotons;
    if (mSettings.gameMode && mSettings.generalPbrGI)
    {
        const auto& bounds = mpScene->getSceneBounds();
        const float sceneRadius = std::max(0.5f, 0.5f * length(bounds.extent()));
        const float3 outerCenter = bounds.center();
        const float outerR = sceneRadius * 1.05f;
        float3 targetCenter = outerCenter;
        float targetR = outerR;
        if (sceneRadius > 34.f && mpScene->getCamera())
        {
            // Purely position-snapped world emission anchor: strictly invariant to camera yaw/pitch (cameraW), focal zoom, and local dolly motion.
            const auto& camData = mpScene->getCamera()->getData();
            if (!mAnchoredTargetValid || length(camData.posW - mAnchoredTargetCenter) > 18.0f)
            {
                float3 snapped = float3(
                    std::round(camData.posW.x / 12.f) * 12.f,
                    std::round(camData.posW.y / 12.f) * 12.f,
                    std::round(camData.posW.z / 12.f) * 12.f);
                mAnchoredTargetCenter = clamp(snapped, bounds.minPoint, bounds.maxPoint);
                mAnchoredTargetValid = true;
            }
            targetCenter = mAnchoredTargetCenter;
            targetR = 36.f;
        }
        cb["gTargetSphere"] = float4(targetCenter, targetR);
        cb["gOuterTargetSphere"] = float4(outerCenter, outerR);
        cb["gParallelStandoff"] = std::max(2.f * targetR, 2.f * outerR + 1.f);
        cb["gEnvLightID"] = mEnvLightID;
        cb["gGuideEmissiveBase"] = mGuideEmissiveBase;
        if (mGenerateEnvActive)
        {
            if (!mpEnvMapSampler || mpEnvMapSampler->getEnvMap() != mpScene->getEnvMap())
                mpEnvMapSampler = std::make_unique<EnvMapSampler>(mpResources->getDevice(), mpScene->getEnvMap());
            mpEnvMapSampler->bindShaderData(cb["gEnvMapSampler"]);
        }
    }
    if (mSettings.gameMode && (mSettings.surfaceMode || mSettings.surfaceBoundary))
    {
        var["gReceiverNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
        var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
        if(mSettings.surfaceBoundary>=2u)
        {
            var["gBoundaryPageIDs"]=mpBoundaryPageIDs;var["gBoundaryPatches"]=mpBoundaryPatches;var["gBoundaryCells"]=mpBoundaryCells;
            var["gBoundaryPrimaryTiles"]=mpBoundaryPrimaryTiles;
            if (mpBoundaryDepositKeys) var["gBoundaryDepositKeys"] = mpBoundaryDepositKeys;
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
    if (mpPhotonEmissionOrder) var["gPhotonEmissionOrder"] = mpPhotonEmissionOrder;
    var["gNumPhotonsPerEmissive"] = mpPhotonsPerTriangle;
    var["gFluxBits"] = mpFluxBits;
    if (mSettings.splitEstimate) var["gIndirectFluxBits"]=mpIndirectFluxBits;
    var["gCounters"] = mpCounters;
    var["gDiffuseDepth"] = mpResources->getTexture("gDiffuseDepth");
    const bool splitTail = mSettings.photonSplitDepth && mSettings.maxBounces > mSettings.photonSplitDepth;
    uint32_t continuationCapacity = 0u;
    if (mPhotonPrefixDepth)
    {
        const uint32_t rays = uint32_t(std::min(uint64_t(mDispatch.x) * mDispatch.y, uint64_t(kMaxPhotonPrefixRays)));
        const uint32_t entries = std::max(1u, rays * mPhotonPrefixDepth);
        if (!mpPhotonPrefixHits || mpPhotonPrefixHits->getElementCount() != entries)
        {
            mpPhotonPrefixHits = mpResources->getDevice()->createStructuredBuffer(var["gPhotonPrefixHits"], entries);
            mPhotonPrefixReady = false;
        }
        if (!mpPhotonPrefixCounters) mpPhotonPrefixCounters = mpResources->createStructuredBuffer(16u, kPhotonPrefixCounterShards);
        if (mSettings.profile)
        {
            context->clearUAV(mpPhotonPrefixCounters->getUAV().get(), uint4(0u));
            context->uavBarrier(mpPhotonPrefixCounters.get());
        }
        var["gPhotonPrefixHits"] = mpPhotonPrefixHits;
        var["gPhotonPrefixCounters"] = mpPhotonPrefixCounters;
        cb["gPhotonPrefixRays"] = rays;
        cb["gPhotonPrefixReady"] = mPhotonPrefixReady;
        cb["gProfilePhotonPrefix"] = mSettings.profile;
    }
    if (mSettings.photonSplitDepth)
    {
        continuationCapacity = splitTail ? std::max(1u, std::min(mStatistics.allocatedPhotons, kMaxPhotonContinuations)) : 1u;
        if (!mpPhotonContinuations || mpPhotonContinuations->getElementCount() != continuationCapacity)
            mpPhotonContinuations = mpResources->getDevice()->createStructuredBuffer(var["gPhotonContinuations"], continuationCapacity);
        if (!mpPhotonContinuationCount) mpPhotonContinuationCount = mpResources->createBuffer(sizeof(uint32_t));
        context->clearUAV(mpPhotonContinuationCount->getUAV().get(), uint4(0));
        context->uavBarrier(mpPhotonContinuationCount.get());
        var["gPhotonContinuations"] = mpPhotonContinuations;
        var["gPhotonContinuationCount"] = mpPhotonContinuationCount;
        cb["gPhotonSplitDepth"] = mSettings.photonSplitDepth;
        cb["gPhotonContinuationPhase"] = 0u;
    }
    if (mpCountTailReceivers)
    {
        if (mSettings.profile) mPhotonTimers[0]->begin();
        const uint32_t instanceCount = std::max(1u, mpScene->getGeometryInstanceCount());
        if (!mpTailReceiverDemand || mpTailReceiverDemand->getElementCount() != instanceCount)
            mpTailReceiverDemand = mpResources->createStructuredBuffer(4u, instanceCount);
        context->clearUAV(mpTailReceiverDemand->getUAV().get(), uint4(0));
        context->uavBarrier(mpTailReceiverDemand.get());
        const auto screenSize = mpResources->getScreenSize();
        const uint2 samples = (screenSize + 7u) / 8u;
        auto demand = mpCountTailReceivers->getRootVar();
        demand["PerFrame"]["screenDim"] = screenSize;
        demand["primaryNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
        demand["primarySurface"] = mpResources->getTexture("sspmReceiverSurface");
        demand["terminalNormal"] = mpResources->getTexture("sspmTerminalNormal");
        demand["terminalSurface"] = mpResources->getTexture("sspmTerminalSurface");
        demand["receiverDemand"] = mpTailReceiverDemand;
        mpCountTailReceivers->execute(context, uint3(samples, 1u));
        context->uavBarrier(mpTailReceiverDemand.get());
        var["gTailReceiverDemand"] = mpTailReceiverDemand;
        cb["gTailDemandSamples"] = samples.x * samples.y;
        if (mSettings.profile) mPhotonTimers[0]->end();
    }
    if(mSettings.surfaceBoundary==7u)
    {
        var["gGuideHistogram"]=mpGuideHistogram;var["gGuideCdf"]=mpGuideCdf;
        cb["gGuidePilotCount"]=mGuidePilotCount;cb["gGuideLogicalCount"]=(mSettings.gameMode && mSettings.generalPbrGI) ? mLogicalSampleExtent : mStatistics.analyticPhotons;
        cb["gGuideMainDispatch"]=mDispatch;
        if (mGuidePilotCount > 0u)
        {
            context->clearUAV(mpGuideHistogram->getUAV().get(),uint4(0));
            mGuideHistoryValid = true;
            context->uavBarrier(mpGuideHistogram.get());
            cb["gGuidePhase"]=1u;
            if (mSettings.profile) mPhotonTimers[1]->begin();
            mpScene->raytrace(context,mpGenerateProgram.get(),mpGenerateVars,uint3((mGuidePilotCount+511u)/512u,512u,1u));
            if (mSettings.profile) { mPhotonTimers[1]->end(); mPhotonTimers[2]->begin(); }
            if (mpPhotonPathCounts) context->uavBarrier(mpPhotonPathCounts.get());
            context->uavBarrier(mpGuideHistogram.get());
            auto guide=mpGuideBuild->getRootVar();guide["PerFrame"]["lightCount"]=mGuideLightCount;
            guide["gHistogram"]=mpGuideHistogram;guide["gCdf"]=mpGuideCdf;
            if(mSettings.adaptiveGuide && !mSettings.causticFootprint) guide["gBoundaryAllocator"]=mpBoundaryAllocator;
            mpGuideBuild->execute(context,uint3(mGuideLightCount*256u,1u,1u));
            context->uavBarrier(mpGuideCdf.get());
            if (mSettings.profile) mPhotonTimers[2]->end();
        }
        else
        {
            if (!mGuideHistoryValid)
            {
                context->clearUAV(mpGuideHistogram->getUAV().get(), uint4(0));
                context->clearUAV(mpGuideCdf->getUAV().get(), uint4(0));
                context->uavBarrier(mpGuideHistogram.get());
                context->uavBarrier(mpGuideCdf.get());
                mGuideHistoryValid = true;
            }
            if (mSettings.profile)
            {
                mPhotonTimers[1]->begin(); mPhotonTimers[1]->end();
                mPhotonTimers[2]->begin(); mPhotonTimers[2]->end();
            }
        }
        cb["gGuidePhase"]=2u;
    }
    if (mSettings.profile) mPhotonTimers[3]->begin();
    if (mStatistics.allocatedPhotons) mpScene->raytrace(context, mpGenerateProgram.get(), mpGenerateVars, uint3(mDispatch, 1));
    if (mSettings.profile) mPhotonTimers[3]->end();
    if (mpPhotonPrefixHits && mStatistics.allocatedPhotons)
    {
        context->uavBarrier(mpPhotonPrefixHits.get());
        if (mSettings.profile) context->uavBarrier(mpPhotonPrefixCounters.get());
        mPhotonPrefixReady = true;
    }
    const auto synchronizeDeposits = [&]()
    {
        if (mpPlanarGlobalAtlas) mpPlanarGlobalAtlas->synchronize(context);
        if (mSettings.gameMode && mSettings.pureScreenGI)
        {
            context->uavBarrier(mpScreenGiFlux.get());
            context->uavBarrier(mpScreenGiDirFlux.get());
            context->uavBarrier(mpScreenGiSecFlux.get());
            context->uavBarrier(mpScreenGiSecDirFlux.get());
            context->uavBarrier(mpPhotonEmitters.get());
            context->uavBarrier(mpPhotonEmitterCount.get());
        }
        context->uavBarrier(mpFluxBits.get());
        if (mSettings.splitEstimate) context->uavBarrier(mpIndirectFluxBits.get());
        if (mSettings.gameMode && mSettings.surfaceMode >= 3u) context->uavBarrier(mpSecondaryFluxBits.get());
        if (mSettings.gameMode && mSettings.surfaceMode >= 4u) context->uavBarrier(mpRareReceivers.get());
        if (mSettings.surfaceBoundary >= 2u) context->uavBarrier(mpBoundaryCells.get());
        if (mpDiagnosticMoments) context->uavBarrier(mpDiagnosticMoments.get());
        if (mpScatterRanks) context->uavBarrier(mpScatterRanks.get());
        context->uavBarrier(mpCounters.get());
    };
    if (splitTail && mStatistics.allocatedPhotons)
    {
        if (mSettings.profile) mPhotonTimers[4]->begin();
        synchronizeDeposits();
        if (mpPhotonPathCounts) context->uavBarrier(mpPhotonPathCounts.get());
        context->uavBarrier(mpPhotonContinuations.get());
        context->uavBarrier(mpPhotonContinuationCount.get());
        cb["gPhotonContinuationPhase"] = 1u;
        const uint32_t rows = (continuationCapacity + mDispatch.x - 1u) / mDispatch.x;
        mpScene->raytrace(context, mpGenerateProgram.get(), mpGenerateVars, uint3(mDispatch.x, rows, 1u));
        if (mSettings.profile) mPhotonTimers[4]->end();
    }
    synchronizeDeposits();
    if (mSettings.profile) mTimers[1]->end();
    if (skipLegacyDensity)
    {
        if (mSettings.profile) { mTimers[2]->begin(); mTimers[2]->end(); }
        if (mSettings.causticFootprint && (mSettings.referenceAlignment & 2u) == 0u) rasterizeBeams(context);
    }
    else resolveFlux(context);
    ++mStatistics.generatedFrames;
    mStatistics.gpuCountersRead = false;
    mGeneratePending = false;
}

void SSPM::bindBeamAggregation(const ShaderVar& root) const
{
    const auto bind=[&](const char* name,const auto& value){if(root.hasMember(name)) root[name]=value;};
    if(root.hasMember("PerFrame"))
    {
        auto cb=root["PerFrame"];
        const auto constant=[&](const char* name,const auto& value){if(cb.hasMember(name)) cb[name]=value;};
        constant("screenDim",mpResources->getScreenSize());
        constant("viewProjMat",mpResources->getFrameState().viewProjection);
        constant("inverseViewProjMat",inverse(mpResources->getFrameState().viewProjection));
        constant("cameraPosition",mpScene->getCamera()->getPosition());
        constant("aggregateCapacity",mSettings.beamAggregationLimit);
        constant("beamCapacity",uint32_t(mpBeamRecords->getSize()/64u));
        constant("drawMode",0u);
    }
    bind("beams",mpBeamRecords);bind("beamDrawIndices",mpBeamDrawIndices);bind("beamProjection",mpBeamProjection);
    bind("splitDrawArgs",mpBeamClassArgs);bind("aggregateArgs",mpAggregateArgs);
    bind("aggregateTiles",mpAggregateTiles);bind("aggregateBoundary",mpAggregateBoundary);
    bind("aggregateC0",mpAggregateC0);bind("aggregateC1",mpAggregateC1);bind("aggregateOutput",mpBeamMonoFlux);
    bind("receiverPosition",mpResources->getTexture("gDiffuseDepth"));
    bind("receiverNormal",mpResources->getTexture("sspmReceiverNormalArea"));
    bind("receiverSurface",mpResources->getTexture("sspmReceiverSurface"));bind("primaryTiles",mpBoundaryPrimaryTiles);
}

void SSPM::buildBeamAggregation(RenderContext* context)
{
    context->clearUAV(mpAggregateArgs->getUAV().get(),uint4(0));
    context->clearUAV(mpAggregateC0->getUAV().get(),float4(0));
    context->clearUAV(mpAggregateC1->getUAV().get(),float4(0));
    bindBeamAggregation(mpAggregateBuild->getRootVar());
    mpAggregateBuild->execute(context,uint3((mpResources->getScreenSize()+uint2(3u))/4u,1));
    context->uavBarrier(mpAggregateTiles.get());context->uavBarrier(mpAggregateArgs.get());
    mpAggregateFbo->attachColorTarget(mpAggregateC0,0);mpAggregateFbo->attachColorTarget(mpAggregateC1,1);
    mpAggregateFbo->attachDepthStencilTarget(nullptr);
    auto state=mpAggregateSplat->getState();state->setFbo(mpAggregateFbo);
    bindBeamAggregation(mpAggregateSplat->getRootVar());
    context->drawIndirect(state.get(),mpAggregateSplat->getVars().get(),1,mpBeamClassArgs.get(),0u,nullptr,0);
    context->uavBarrier(mpAggregateArgs.get());context->uavBarrier(mpAggregateBoundary.get());
    bindBeamAggregation(mpAggregatePrepare->getRootVar());
    mpAggregatePrepare->execute(context,uint3(1));context->uavBarrier(mpAggregateArgs.get());
}

void SSPM::resolveBeamAggregation(RenderContext* context)
{
    mpAggregateFbo->attachColorTarget(mpBeamMonoFlux,0);mpAggregateFbo->attachColorTarget(nullptr,1);
    mpAggregateFbo->attachDepthStencilTarget(mpBeamStencil);
    auto state=mpAggregateBoundarySplat->getState();state->setFbo(mpAggregateFbo);
    bindBeamAggregation(mpAggregateBoundarySplat->getRootVar());
    context->drawIndirect(state.get(),mpAggregateBoundarySplat->getVars().get(),1,mpAggregateArgs.get(),0u,nullptr,0);
    bindBeamAggregation(mpAggregateResolve->getRootVar());
    mpAggregateResolve->execute(context,uint3(mpResources->getScreenSize(),1));
    context->uavBarrier(mpBeamMonoFlux.get());
}

void SSPM::rasterizeBeams(RenderContext* context)
{
    context->uavBarrier(mpBeamRecords.get());
    context->uavBarrier(mpBeamDrawArgs.get());
    if(mpScaleReplay)
    {
        auto scale=mpScaleReplay->getRootVar();scale["replayBeams"]=mpBeamRecords;scale["drawArgs"]=mpBeamDrawArgs;
        const uint32_t capacity=uint32_t(mpBeamRecords->getSize()/64u);
        scale["ReplayFrame"]["replayCapacity"]=capacity;scale["ReplayFrame"]["replayScale"]=mSettings.diagnosticBeamScale;
        mpScaleReplay->execute(context,uint3(capacity,1,1));context->uavBarrier(mpBeamRecords.get());
    }
    auto prepare=mpPrepareBeamDraw->getRootVar();
    prepare["PerFrame"]["beamCapacity"]=uint32_t(mpBeamRecords->getSize()/beamRecordSize(mSettings.worldFootprint));
    prepare["drawArgs"]=mpBeamDrawArgs;
    mpPrepareBeamDraw->execute(context,uint3(1));
    context->uavBarrier(mpBeamDrawArgs.get());
    const bool resolved=(mSettings.referenceAlignment&2u)!=0u;
    // 密度估计已消费完横向暂存。E 在这里复用它保存光束通量，避免双 MRT 过绘制。
    const auto flux=mpResources->getTexture(resolved?"sspmGameIndirectHorizontal":"gPhotonRadiance");
    if (mpCausticScanline)
    {
        if (mpFilmBeams) context->uavBarrier(mpFilmBeams.get());
        if (mpPathFolds) context->uavBarrier(mpPathFolds.get());
        mpCausticScanline->execute(context, mpBeamRecords, mpBeamDrawArgs, flux, mSettings.profile,
                                  mpFilmBeams, mpPathFolds, mSettings.diagnosticBeamScale,
                                  mSettings.gameMode && mSettings.fresnelReflection);
        return;
    }
    const auto fallbackArgs = mSettings.terminalFluxField ? mpFluxField->fallbackArgs() : nullptr;
    if (resolved) context->clearUAV(flux->getUAV().get(),float4(0.f));
    if(mpFluxField) mpFluxField->build(context,mpBeamRecords,mpBeamDrawArgs,mSettings.profile);
    if (mpReplayTerminalCaustics)
    {
        if (mSettings.profile) mBeamTimers[4]->begin();
        auto replay = mpReplayTerminalCaustics->getRootVar();
        replay["PerFrame"]["screenDim"] = mpResources->getScreenSize();
        replay["PerFrame"]["viewProjMat"] = mpResources->getFrameState().viewProjection;
        replay["PerFrame"]["capacity"] = uint32_t(mpBeamRecords->getSize() / 64u);
        bindBoundaryChart(replay["PerFrame"]);
        replay["beams"] = mpBeamRecords;
        if (mpFluxField->rejected())
        {
            replay["rejectedBeamIndices"] = mpFluxField->rejected();
            replay["fieldCounters"] = mpFluxField->counters();
        }
        else replay["beamArgs"] = mpBeamDrawArgs;
        replay["gDiffuseDepth"] = mpResources->getTexture("gDiffuseDepth");
        replay["gReceiverNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
        replay["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
        replay["gBoundaryPageIDs"] = mpBoundaryPageIDs;
        replay["gBoundaryAllocator"] = mpBoundaryAllocator;
        replay["gBoundaryPatches"] = mpBoundaryPatches;
        replay["gBoundaryPrimaryTiles"] = mpBoundaryPrimaryTiles;
        replay["gBoundaryCells"] = mpBoundaryCells;
        if (mpBoundaryDepositKeys) replay["gBoundaryDepositKeys"] = mpBoundaryDepositKeys;
        mpReplayTerminalCaustics->executeIndirect(context, fallbackArgs.get(), SurfaceFluxField::kReplayArgsOffset);
        context->uavBarrier(mpBoundaryCells.get());
        if (mSettings.profile) mBeamTimers[4]->end();
    }
    if(mSettings.worldFootprint)
    {
        // 只有四个粗网格接收点都属于同一平面时才允许插值；其余像素写入模板，完整计算。
        if(mSettings.profile) mBeamTimers[0]->begin();
        if(mSettings.worldFootprint==2u)
        {
            context->clearUAV(mpBeamMonoFlux->getUAV().get(),float4(0.f));
            context->clearUAV(mpBeamMonoCoarse->getUAV().get(),float4(0.f));
            context->clearUAV(mpBeamClassArgs->getUAV().get(),uint4(0));
            context->uavBarrier(mpBeamClassArgs.get());
            const uint32_t capacity=uint32_t(mpBeamRecords->getSize()/beamRecordSize(mSettings.worldFootprint));
            auto classify=mpClassifyBeamFlux->getRootVar();
            if (mpFluxField && mpFluxField->rejected())
            {
                classify["rejectedBeamIndices"] = mpFluxField->rejected();
                classify["fieldCounters"] = mpFluxField->counters();
            }
            else
            {
                if (mpFluxField) classify["fieldAccepted"] = mpFluxField->accepted();
                classify["drawArgs"] = mpBeamDrawArgs;
            }
            classify["PerFrame"]["beamCapacity"]=capacity;classify["beams"]=mpBeamRecords;
            classify["PerFrame"]["screenDim"]=mpResources->getScreenSize();
            classify["PerFrame"]["viewProjMat"]=mpResources->getFrameState().viewProjection;
            classify["beamDrawIndices"]=mpBeamDrawIndices;classify["beamProjection"]=mpBeamProjection;
            classify["splitDrawArgs"]=mpBeamClassArgs;
            if (fallbackArgs) mpClassifyBeamFlux->executeIndirect(context, fallbackArgs.get(), SurfaceFluxField::kClassifyArgsOffset);
            else mpClassifyBeamFlux->execute(context,uint3(capacity,1,1));
            context->uavBarrier(mpBeamClassArgs.get());
            context->uavBarrier(mpBeamDrawIndices.get());context->uavBarrier(mpBeamProjection.get());
            auto split=mpPrepareBeamClasses->getRootVar();
            split["splitDrawArgs"]=mpBeamClassArgs;
            mpPrepareBeamClasses->execute(context,uint3(1));
            context->uavBarrier(mpBeamClassArgs.get());
            if(mSettings.beamAggregation) buildBeamAggregation(context);
        }
        context->clearUAV(mpBeamSafeMask->getUAV().get(),uint4(1));
        context->clearDsv(mpBeamStencil->getDSV().get(),1.f,0);
        mpBeamMaskFbo->attachColorTarget(mpBeamSafeMask,0);mpBeamMaskFbo->attachDepthStencilTarget(mpBeamStencil);
        if(mSettings.worldFootprint==2u)
        {
            auto depth=mpBeamVisibilityDepth->getRootVar();
            depth["GridFrame"]["screenDim"]=mpResources->getScreenSize();
            depth["GridFrame"]["viewProjMat"]=mpResources->getFrameState().viewProjection;
            depth["GridFrame"]["cameraPosition"]=mpScene->getCamera()->getData().posW;
            depth["receiverPosition"]=mpResources->getTexture("gDiffuseDepth");
            depth["receiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");
            depth["primaryTiles"]=mpBoundaryPrimaryTiles;
            auto depthState=mpBeamVisibilityDepth->getState();depthState->setFbo(mpBeamMaskFbo);
            if (fallbackArgs) context->drawIndirect(depthState.get(), mpBeamVisibilityDepth->getVars().get(), 1,
                fallbackArgs.get(), SurfaceFluxField::kMaskArgsOffset, nullptr, 0);
            else context->draw(depthState.get(),mpBeamVisibilityDepth->getVars().get(),3,0);
        }
        auto maskState=mpBeamMask->getState();maskState->setFbo(mpBeamMaskFbo);
        auto mask=mpBeamMask->getRootVar();mask["GridFrame"]["screenDim"]=mpResources->getScreenSize();
        mask["receiverPosition"]=mpResources->getTexture("gDiffuseDepth");
        mask["receiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");
        mask["receiverSurface"]=mpResources->getTexture("sspmReceiverSurface");
        if (fallbackArgs) context->drawIndirect(maskState.get(), mpBeamMask->getVars().get(), 1,
            fallbackArgs.get(), SurfaceFluxField::kMaskArgsOffset, nullptr, 0);
        else context->draw(maskState.get(),mpBeamMask->getVars().get(),3,0);
        if(mSettings.profile) {mBeamTimers[0]->end();mBeamTimers[1]->begin();}
    }
    mpBeamFbo->attachColorTarget(flux,0);
    mpBeamFbo->attachDepthStencilTarget(mSettings.worldFootprint?mpBeamStencil:nullptr);
    const auto colorPass=mSettings.worldFootprint==2u?mpBeamColorSplat:mpBeamSplat;
    const auto args=mSettings.worldFootprint==2u?mpBeamClassArgs:mpBeamDrawArgs;
    const uint32_t argOffset=mSettings.worldFootprint==2u?16u:0u;
    const uint32_t wideOffset=mSettings.worldFootprint==2u?48u:0u;
    auto state=colorPass->getState();
    state->setFbo(mpBeamFbo);
    auto root=colorPass->getRootVar();
    root["PerFrame"]["screenDim"]=mpResources->getScreenSize();
    if(mSettings.worldFootprint) root["PerFrame"]["viewProjMat"]=mpResources->getFrameState().viewProjection;
    root["beams"]=mpBeamRecords;
    if(mSettings.beamAggregation) bindBeamAggregation(root);
    if(mSettings.worldFootprint==2u)
    {
        root["PerFrame"]["beamCapacity"]=uint32_t(mpBeamRecords->getSize()/64u);
        root["beamDrawIndices"]=mpBeamDrawIndices;root["beamProjection"]=mpBeamProjection;
    }
    root["primaryTiles"]=mpBoundaryPrimaryTiles;
    root["receiverPosition"]=mpResources->getTexture("gDiffuseDepth");
    root["receiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");
    root["receiverSurface"]=mpResources->getTexture("sspmReceiverSurface");
    const auto drawMono=[&](uint32_t mode,const ref<Texture>& colorTarget,const ref<Texture>& monoTarget,
                           const ref<DepthStencilState>& depth)
    {
        if(mSettings.worldFootprint!=2u) return;
        mpBeamFbo->attachColorTarget(monoTarget,0);
        auto monoState=mpBeamSplat->getState();monoState->setFbo(mpBeamFbo);monoState->setDepthStencilState(depth);
        auto mono=mpBeamSplat->getRootVar();
        if(mSettings.beamAggregation) bindBeamAggregation(mono);
        mono["PerFrame"]["screenDim"]=mpResources->getScreenSize();
        mono["PerFrame"]["viewProjMat"]=mpResources->getFrameState().viewProjection;mono["PerFrame"]["drawMode"]=mode;
        mono["beams"]=mpBeamRecords;mono["primaryTiles"]=mpBoundaryPrimaryTiles;
        mono["PerFrame"]["beamCapacity"]=uint32_t(mpBeamRecords->getSize()/64u);
        mono["beamDrawIndices"]=mpBeamDrawIndices;mono["beamProjection"]=mpBeamProjection;
        mono["receiverPosition"]=mpResources->getTexture("gDiffuseDepth");
        mono["receiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");
        mono["receiverSurface"]=mpResources->getTexture("sspmReceiverSurface");
        context->drawIndirect(monoState.get(),mpBeamSplat->getVars().get(),1,mpBeamClassArgs.get(),mode==0u?0u:32u,nullptr,0);
        mpBeamFbo->attachColorTarget(colorTarget,0);
    };
    const auto fineDepth=mSettings.worldFootprint==2u?mpBeamVisibleDepth:mpBeamNoDepth;
    state->setDepthStencilState(fineDepth);
    if(mSettings.worldFootprint) root["PerFrame"]["drawMode"]=0u;
    context->drawIndirect(state.get(),colorPass->getVars().get(),1,args.get(),argOffset,nullptr,0);
    drawMono(0u,flux,mpBeamMonoFlux,fineDepth);
    if(mSettings.beamAggregation) resolveBeamAggregation(context);
    if(mSettings.worldFootprint)
    {
        // 宽核只在物体边缘执行完整分辨率；early stencil 在运行像素着色器前排除平坦内部。
        if(mSettings.profile) {mBeamTimers[1]->end();mBeamTimers[2]->begin();}
        state->setDepthStencilState(mpBeamEdgeDepth);root["PerFrame"]["drawMode"]=2u;
        context->drawIndirect(state.get(),colorPass->getVars().get(),1,args.get(),wideOffset,nullptr,0);
        drawMono(2u,flux,mpBeamMonoFlux,mpBeamEdgeDepth);
        if(mSettings.profile) {mBeamTimers[2]->end();mBeamTimers[3]->begin();}
        context->clearUAV(mpBeamCoarseFlux->getUAV().get(),float4(0.f));
        mpBeamFbo->attachDepthStencilTarget(nullptr);mpBeamFbo->attachColorTarget(mpBeamCoarseFlux,0);
        state->setFbo(mpBeamFbo);state->setDepthStencilState(mpBeamNoDepth);root["PerFrame"]["drawMode"]=1u;
        context->drawIndirect(state.get(),colorPass->getVars().get(),1,args.get(),wideOffset,nullptr,0);
        drawMono(1u,mpBeamCoarseFlux,mpBeamMonoCoarse,mpBeamNoDepth);
        auto reconstruct=mpBeamUpsample->getRootVar();
        reconstruct["GridFrame"]["screenDim"]=mpResources->getScreenSize();
        reconstruct["safeMask"]=mpBeamSafeMask;reconstruct["coarseFlux"]=mpBeamCoarseFlux;reconstruct["outputFlux"]=flux;
        if(mSettings.worldFootprint==2u)
        {reconstruct["monoFine"]=mpBeamMonoFlux;reconstruct["monoCoarse"]=mpBeamMonoCoarse;}
        if (fallbackArgs) mpBeamUpsample->executeIndirect(context, fallbackArgs.get(), SurfaceFluxField::kUpsampleArgsOffset);
        else mpBeamUpsample->execute(context,uint3(mpResources->getScreenSize(),1));
        context->uavBarrier(flux.get());
        if(mSettings.profile) mBeamTimers[3]->end();
    }
    if(mpStructuredCaustics) mpStructuredCaustics->rasterize(context,flux);
    if(mpFluxField) mpFluxField->resolve(context,flux);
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
    if (mSettings.causticFootprint && (mSettings.referenceAlignment&2u)==0u) rasterizeBeams(context);
    if (mSettings.profile) mTimers[2]->end();
}

void SSPM::splatPhotons(RenderContext* context)
{
    if (mSettings.profile) mTimers[3]->begin();
    if (canSkipLegacyScreenDensity())
    {
        if ((mSettings.referenceAlignment & 2u) != 0u) rasterizeBeams(context);
        if (mpPlanarGlobalAtlas) mpPlanarGlobalAtlas->resolve(context);
        if (mSettings.gameMode && mSettings.pureScreenGI) resolvePureScreenGI(context);
        if (mSettings.profile) mTimers[3]->end();
        return;
    }
    const bool sslpmCaustic = mSettings.causticScanline == CausticScanline::kLinePyramidMode;
    const bool deferCaustic = (mpReplayTerminalCaustics != nullptr) || (sslpmCaustic && !mSettings.photonDiagnostics && mSettings.statisticsMode == 0u);
    const bool trackNarrowDeposits = mSettings.causticScanline >= 33u && !sslpmCaustic && mSettings.splitEstimate;
    const bool skipEmpty = trackNarrowDeposits || (deferCaustic && ((mSettings.photonWorkMode & 256u) || mpPlanarGlobalAtlas));
    if (skipEmpty) context->uavBarrier(mpBeamDrawArgs.get());
    const auto bindDensityWork = [&](const ShaderVar& root)
    {
        if (mpPlanarGlobalAtlas) mpPlanarGlobalAtlas->bind(root);
        if (!skipEmpty) return;
        root["gBeamWorkArgs"] = mpBeamDrawArgs;
        if (!trackNarrowDeposits) root["PerFrame"]["gBeamCapacity"] = mpBeamRecords->getElementCount();
    };
    if (mSettings.splitEstimate)
    {
        auto horizontal=mpIndirectHorizontal->getRootVar();
        bindDensityWork(horizontal);
        horizontal["PerFrame"]["screenDim"]=mpResources->getScreenSize();
        horizontal["PerFrame"]["gIndirectRadius"]=mSettings.indirectRadius;
        if (mSettings.causticFootprint) bindCausticKernel(horizontal["PerFrame"], true);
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
    bindDensityWork(var);
    var["PerFrame"]["screenDim"] = mpResources->getScreenSize();
    if (!(mSettings.gameMode && mSettings.surfaceMode>=2u) && !mSettings.surfaceBoundary) var["gPosW"] = mpResources->getTexture("gPosW");
    if(!(mSettings.gameMode && mSettings.splitEstimate && (mSettings.fastDensity || mSettings.surfaceBoundary)))
        var["gPhotonRadiance"] = mpResources->getTexture("gPhotonRadiance");
    var["gPhotonRadianceFinal"] = mpResources->getTexture("gPhotonRadianceFinal");
    if (mSettings.gameMode && mSettings.splitEstimate)
    {
        var["PerFrame"]["gIndirectRadius"]=mSettings.indirectRadius;
        if (mSettings.causticFootprint) bindCausticKernel(var["PerFrame"], false);
        if(mSettings.densityMode==1u) var["PerFrame"]["gCameraPosition"]=mpScene->getCamera()->getPosition();
        var["gIndirectHorizontal"]=mpResources->getTexture("sspmGameIndirectHorizontal");
        if(mSettings.densityMode==2u) var["gBoundaryHorizontal"]=mpBoundaryHorizontal;
        if(mSettings.fastDensity) var["gDirectHorizontal"]=mpResources->getTexture("sspmGameDirectHorizontal");
        if(mSettings.surfaceBoundary) var["gDirectHorizontal"]=mpResources->getTexture("gPhotonImage");
        if(mSettings.surfaceBoundary==7u) var["gDirectOutput"]=mpResources->getTexture("sspmGameDirectHorizontal");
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
    if(mSettings.surfaceBoundary==7u) context->uavBarrier(mpResources->getTexture("sspmGameDirectHorizontal").get());
    if (mSettings.gameMode && mSettings.surfaceMode >= 3u) context->uavBarrier(mpResources->getTexture("sspmGameSecondaryFinal").get());
    if(mSettings.surfaceBoundary>=2u && !mSettings.terminalFluxField) estimateBoundaryDensity(context);
    // 光束已经按自己的覆盖核积分；E 直接合成照度，避免再经过点光子密度核。
    if ((mSettings.referenceAlignment&2u)!=0u) rasterizeBeams(context);
    if (mSettings.terminalFluxField) estimateBoundaryDensity(context);
    if (mpPlanarGlobalAtlas) mpPlanarGlobalAtlas->resolve(context);
    if (mSettings.gameMode && mSettings.pureScreenGI) resolvePureScreenGI(context);
    if (mSettings.profile) mTimers[3]->end();
}

void SSPM::preparePureScreenGI(RenderContext* context)
{
    if (!mpPureGiInit || !mpCausticScanline) return;
    const std::initializer_list<ref<Buffer>> clearBufs = {
        mpScreenGiFlux, mpScreenGiDirFlux, mpScreenGiSecFlux, mpScreenGiSecDirFlux, mpSheetGiFlux,
        mpPhotonEmitterCount, mpDenseBricksL456, mpFineBrickHash, mpVoxelHash, mpClusterKeys, mpClusterData, mpClusterReps, mpCoarseL7Count
    };
    for (const auto& buf : clearBufs)
        context->clearUAV(buf->getUAV().get(), uint4(0u));
    for (const auto& buf : clearBufs)
        context->uavBarrier(buf.get());

    const auto size = mpResources->getScreenSize();
    auto var = mpPureGiInit->getRootVar();
    var["PureGiCB"]["gScreenDim"] = size;
    var["PureGiCB"]["gGiDim"] = mPureGiDim;
    var["gTerminalPos"] = mpResources->getTexture("gPosW");
    var["gTerminalNorm"] = mpResources->getTexture("sspmTerminalNormal");
    var["gTerminalSurf"] = mpResources->getTexture("sspmTerminalSurface");
    var["gCameraPath"] = mpResources->getTexture("gPathInfo");
    var["gSslpmLeafArea"] = mpCausticScanline->sslpmArea();
    var["gCompactMat"] = mpResources->getTexture("gNormalWRoughnessMaterialID");
    var["gScreenGiPosAreaOut"] = mpScreenGiPosArea;
    var["gScreenGiNormInstOut"] = mpScreenGiNormInst;
    var["gScreenGiSecPosAreaOut"] = mpScreenGiSecPosArea;
    var["gScreenGiSecNormInstOut"] = mpScreenGiSecNormInst;
    mpPureGiInit->execute(context, uint3(mPureGiDim.x * 4u, mPureGiDim.y * 4u, 1u));
    context->uavBarrier(mpScreenGiPosArea.get());
    context->uavBarrier(mpScreenGiNormInst.get());
    context->uavBarrier(mpScreenGiSecPosArea.get());
    context->uavBarrier(mpScreenGiSecNormInst.get());
}

void SSPM::resolvePureScreenGI(RenderContext* context)
{
    if (!mpPureGiSelect || !mpPureGiTrace || !mpPureGiBinEmitters || !mpPureGiMipClusters || !mpPureGiBakeClusters || !mpCausticScanline) return;
    if (mSettings.profile) mpPureGiTimer->begin();

    for (const auto& buf : {mpPhotonEmitters, mpPhotonEmitterCount, mpScreenGiFlux, mpScreenGiDirFlux, mpScreenGiSecFlux, mpScreenGiSecDirFlux, mpSheetGiFlux})
        if (buf) context->uavBarrier(buf.get());

    const auto size = mpResources->getScreenSize();
    const auto& camData = mpScene->getCamera()->getData();
    const float lenU = std::sqrt(camData.cameraU.x * camData.cameraU.x + camData.cameraU.y * camData.cameraU.y + camData.cameraU.z * camData.cameraU.z);
    const float lenW = std::max(1e-6f, std::sqrt(camData.cameraW.x * camData.cameraW.x + camData.cameraW.y * camData.cameraW.y + camData.cameraW.z * camData.cameraW.z));
    const float pixelWorldScale = (2.f * lenU) / (lenW * float(std::max(1u, size.x)));

    const auto& bounds = mpScene->getSceneBounds();
    const float3 sceneCenter = bounds.center();
    const float3 extent = bounds.extent();
    const float gridH0 = std::max({0.008f, extent.x * 1.08f / 1024.f, extent.y * 1.08f / 256.f, extent.z * 1.08f / 1024.f});
    const float3 gridOrigin = sceneCenter - 0.5f * float3(1024.f, 256.f, 1024.f) * gridH0;
    const float4x4 vp = mpResources->getFrameState().viewProjection;
    const float4x4 prevVp = camData.prevViewProjMatNoJitter;
    const bool giTemporalEnable = mSettings.temporalReuse && mSettings.enableGlobal;
    const bool giStaticLock = giTemporalEnable && mGiHistoryValid && !mCameraMovedThisFrame && !mSceneDynamicThisFrame && !mHasMeshDeformThisFrame && (mStaticStabilizeFrames > 6u);

    if (!mLatticeCamValid || length(camData.posW - mLatticeCamAnchor) > 8.0f)
    {
        mLatticeCamAnchor = float3(
            std::round(camData.posW.x / 4.f) * 4.f,
            std::round(camData.posW.y / 4.f) * 4.f,
            std::round(camData.posW.z / 4.f) * 4.f);
        mLatticeCamValid = true;
    }

    auto bindGiCB = [&](const ShaderVar& root, uint32_t step = 1u)
    {
        auto cb = root["PureGiCB"];
        cb["gScreenDim"] = size;
        cb["gGiDim"] = mPureGiDim;
        cb["gViewProj"] = vp;
        cb["gPrevViewProj"] = prevVp;
        cb["gCameraPos"] = camData.posW;
        cb["gPixelWorldScale"] = pixelWorldScale;
        cb["gLatticeCamAnchor"] = mLatticeCamAnchor;
        cb["gGridH0"] = gridH0;
        cb["gGridOrigin"] = gridOrigin;
        cb["gAtrousStep"] = step;
        cb["gSceneCenter"] = sceneCenter;
        cb["gHasRefl"] = mSettings.fresnelReflection ? 1u : 0u;
        cb["gRandomSeed"] = mSettings.randomSeed;
        cb["gGiHistoryValid"] = mGiHistoryValid ? 1u : 0u;
        cb["gGiStaticLock"] = giStaticLock ? 1u : 0u;
        cb["gGiSceneDynamic"] = mSceneDynamicThisFrame ? 1u : 0u;
        cb["gGiTemporalEnable"] = giTemporalEnable ? 1u : 0u;
        cb["gGiHasMeshDeform"] = mHasMeshDeformThisFrame ? 1u : 0u;
    };

    // 1. Bin current-frame forward photon bounce vertices into 7-level 3D Emitter Tree & pre-bake 32B clusters
    if (mSettings.profile) mGiSubTimers[0]->begin();
    {
        auto v = mpPureGiBinEmitters->getRootVar();
        bindGiCB(v);
        v["gPhotonEmittersIn"] = mpPhotonEmitters;
        v["gPhotonEmitterCountIn"] = mpPhotonEmitterCount;
        v["gDenseBricksOut"] = mpDenseBricksL456;
        v["gFineBricksOut"] = mpFineBrickHash;
        v["gVoxelHashOut"] = mpVoxelHash;
        v["gClusterKeysOut"] = mpClusterKeys;
        v["gClusterDataOut"] = mpClusterData;
        v["gClusterRepsOut"] = mpClusterReps;
        const uint32_t binThreads = std::min(2097152u, std::max(65536u, mSettings.photonCount * 3u));
        mpPureGiBinEmitters->execute(context, uint3(binThreads, 1u, 1u));
        for (const auto& buf : {mpDenseBricksL456, mpFineBrickHash, mpVoxelHash, mpClusterKeys, mpClusterData, mpClusterReps})
            context->uavBarrier(buf.get());

        // Bottom-up 2x2x2 octree mip reduction from L=0 -> L=1..7 (eliminates 500k-way coarse L2 atomic contention)
        for (uint32_t srcL = 0u; srcL + 1u < 8u; ++srcL)
        {
            auto m = mpPureGiMipClusters->getRootVar();
            bindGiCB(m, srcL);
            m["gDenseBricksOut"] = mpDenseBricksL456;
            m["gFineBricksOut"]  = mpFineBrickHash;
            m["gVoxelHashOut"]   = mpVoxelHash;
            m["gClusterKeysOut"] = mpClusterKeys;
            m["gClusterDataOut"] = mpClusterData;
            m["gClusterRepsOut"] = mpClusterReps;
            mpPureGiMipClusters->execute(context, uint3(524288u >> srcL, 1u, 1u));
            context->uavBarrier(mpDenseBricksL456.get());
            if (srcL < 3u) context->uavBarrier(mpFineBrickHash.get());
            if (srcL < 6u) context->uavBarrier(mpVoxelHash.get());
            context->uavBarrier(mpClusterKeys.get());
            context->uavBarrier(mpClusterData.get());
            context->uavBarrier(mpClusterReps.get());
        }

        // Single 256-thread group reduces total L=7 scene emitter power into gClusterDataOut[kValidClusterSlotLimit]
        {
            auto s = mpPureGiMipClusters->getRootVar();
            bindGiCB(s, 7u);
            s["gClusterKeysOut"] = mpClusterKeys;
            s["gClusterDataOut"] = mpClusterData;
            mpPureGiMipClusters->execute(context, uint3(256u, 1u, 1u));
            context->uavBarrier(mpClusterData.get());
        }

        auto b = mpPureGiBakeClusters->getRootVar();
        bindGiCB(b);
        b["gPhotonEmittersIn"] = mpPhotonEmitters;
        b["gClusterKeysIn"] = mpClusterKeys;
        b["gClusterDataIn"] = mpClusterData;
        b["gClusterRepsIn"] = mpClusterReps;
        b["gBakedClustersOut"] = mpBakedClusters;
        b["gCoarseL7SlotsOut"] = mpCoarseL7Slots;
        b["gCoarseL7CountOut"] = mpCoarseL7Count;
        mpPureGiBakeClusters->execute(context, uint3(1041408u, 1u, 1u));
        context->uavBarrier(mpBakedClusters.get());
        context->uavBarrier(mpCoarseL7Slots.get());
        context->uavBarrier(mpCoarseL7Count.get());
    }
    if (mSettings.profile) { mGiSubTimers[0]->end(); mGiSubTimers[1]->begin(); }

    // 2a. Low-VGPR Multi-Scale Baked Emitter Tree Cut & Stratified Reservoir Selection
    {
        auto v = mpPureGiSelect->getRootVar();
        bindGiCB(v);
        v["gScreenGiPosArea"] = mpScreenGiPosArea;
        v["gScreenGiNormInst"] = mpScreenGiNormInst;
        v["gScreenGiSecPosArea"] = mpScreenGiSecPosArea;
        v["gScreenGiSecNormInst"] = mpScreenGiSecNormInst;
        v["gDenseBricksIn"] = mpDenseBricksL456;
        v["gFineBricksIn"] = mpFineBrickHash;
        v["gVoxelHashIn"] = mpVoxelHash;
        v["gClusterKeysIn"] = mpClusterKeys;
        v["gBakedClustersIn"] = mpBakedClusters;
        v["gCoarseL7SlotsIn"] = mpCoarseL7Slots;
        v["gCoarseL7CountIn"] = mpCoarseL7Count;
        v["gGiResPickOut"] = mpGiResPick;
        v["gGiResWeightOut"] = mpGiResWeight;
        v["gGiSecResPickOut"] = mpGiSecResPick;
        v["gGiSecResWeightOut"] = mpGiSecResWeight;
        mpPureGiSelect->execute(context, uint3(mPureGiDim, 1u));
        context->uavBarrier(mpGiResPick.get());
        context->uavBarrier(mpGiResWeight.get());
        context->uavBarrier(mpGiSecResPick.get());
        context->uavBarrier(mpGiSecResWeight.get());
    }
    if (mSettings.profile) { mGiSubTimers[1]->end(); mGiSubTimers[2]->begin(); }

    // 2a-bis. Resolve 64x64 Cross-Dielectric D-S+-D Sheet GI before reservoir trace so it enters A-Trous + Temporal stabilization
    if (mpPureGiResolveSheets)
    {
        auto vr = mpPureGiResolveSheets->getRootVar();
        bindGiCB(vr);
        vr["gSheetControl"] = mpCausticScanline->sslpmSheetControl();
        vr["gSheets"] = mpCausticScanline->sslpmSheets();
        vr["gSheetGiFluxIn"] = mpSheetGiFlux;
        vr["gSheetGiIrradOut"] = mpSheetGiIrrad;
        mpPureGiResolveSheets->execute(context, uint3(64u, 64u, 64u));
        context->uavBarrier(mpSheetGiIrrad.get());
    }

    // 2b. Slim Single-RayQuery Visibility Trace + Short-Range VCM Merge + Cross-Dielectric Sheet GI
    {
        auto v = mpPureGiTrace->getRootVar();
        bindGiCB(v);
        mpScene->bindShaderData(v["gScene"]);
        mpScene->bindShaderDataForRaytracing(context, v["gScene"]);
        v["gScreenGiPosArea"] = mpScreenGiPosArea;
        v["gScreenGiNormInst"] = mpScreenGiNormInst;
        v["gScreenGiSecPosArea"] = mpScreenGiSecPosArea;
        v["gScreenGiSecNormInst"] = mpScreenGiSecNormInst;
        v["gGiResPickIn"] = mpGiResPick;
        v["gGiResWeightIn"] = mpGiResWeight;
        v["gGiSecResPickIn"] = mpGiSecResPick;
        v["gGiSecResWeightIn"] = mpGiSecResWeight;
        v["gBakedClustersIn"] = mpBakedClusters;
        v["gScreenGiFluxIn"] = mpScreenGiFlux;
        v["gScreenGiDirFluxIn"] = mpScreenGiDirFlux;
        v["gScreenGiSecFluxIn"] = mpScreenGiSecFlux;
        v["gScreenGiSecDirFluxIn"] = mpScreenGiSecDirFlux;
        v["gSheetControl"] = mpCausticScanline->sslpmSheetControl();
        v["gSheets"] = mpCausticScanline->sslpmSheets();
        v["gSheetGiIrradIn"] = mpSheetGiIrrad;
        v["gScreenGiIrradOut"] = mpScreenGiPing;
        v["gScreenGiDirIrradOut"] = mpScreenGiDirPing;
        v["gScreenGiSecIrradOut"] = mpScreenGiSecPing;
        v["gScreenGiSecDirIrradOut"] = mpScreenGiSecDirPing;
        mpPureGiTrace->execute(context, uint3(mPureGiDim, 1u));
        context->uavBarrier(mpScreenGiPing.get());
        context->uavBarrier(mpScreenGiDirPing.get());
        context->uavBarrier(mpScreenGiSecPing.get());
        context->uavBarrier(mpScreenGiSecDirPing.get());
    }
    if (mSettings.profile) { mGiSubTimers[2]->end(); mGiSubTimers[3]->begin(); }

    // 3. Hit-distance (hitT) guided 4-pass gap-free triadic + de-grid manifold filter (even pass count keeps output in Ping)
    constexpr uint32_t steps[] = {1u, 3u, 9u, 1u};
    for (uint32_t pass = 0u; pass < uint32_t(std::size(steps)); ++pass)
    {
        const bool even = (pass & 1u) == 0u;
        const auto& src     = even ? mpScreenGiPing       : mpScreenGiPong;
        const auto& dst     = even ? mpScreenGiPong       : mpScreenGiPing;
        const auto& dSrc    = even ? mpScreenGiDirPing    : mpScreenGiDirPong;
        const auto& dDst    = even ? mpScreenGiDirPong    : mpScreenGiDirPing;
        const auto& secSrc  = even ? mpScreenGiSecPing    : mpScreenGiSecPong;
        const auto& secDst  = even ? mpScreenGiSecPong    : mpScreenGiSecPing;
        const auto& secDSrc = even ? mpScreenGiSecDirPing : mpScreenGiSecDirPong;
        const auto& secDDst = even ? mpScreenGiSecDirPong : mpScreenGiSecDirPing;

        auto v = mpPureGiAtrous->getRootVar();
        bindGiCB(v, steps[pass]);
        v["gScreenGiPosArea"] = mpScreenGiPosArea;
        v["gScreenGiNormInst"] = mpScreenGiNormInst;
        v["gScreenGiSecPosArea"] = mpScreenGiSecPosArea;
        v["gScreenGiSecNormInst"] = mpScreenGiSecNormInst;
        v["gScreenGiIrradIn"] = src;
        v["gScreenGiDirIrradIn"] = dSrc;
        v["gScreenGiSecIrradIn"] = secSrc;
        v["gScreenGiSecDirIrradIn"] = secDSrc;
        v["gScreenGiIrradOut"] = dst;
        v["gScreenGiDirIrradOut"] = dDst;
        v["gScreenGiSecIrradOut"] = secDst;
        v["gScreenGiSecDirIrradOut"] = secDDst;
        mpPureGiAtrous->execute(context, uint3(mPureGiDim, 1u));
        context->uavBarrier(dst.get());
        context->uavBarrier(dDst.get());
        context->uavBarrier(secDst.get());
        context->uavBarrier(secDDst.get());
    }

    auto finalGiIrrad    = mpScreenGiPing;
    auto finalGiDir      = mpScreenGiDirPing;
    auto finalGiSecIrrad = mpScreenGiSecPing;
    auto finalGiSecDir   = mpScreenGiSecDirPing;
    if (mpPureGiTemporal && mpGiHistIrrad[0] && mpGiHistIrrad[1])
    {
        mGiPing ^= 1u;
        const uint32_t giPrev = mGiPing ^ 1u;
        const uint32_t giCurr = mGiPing;
        auto vt = mpPureGiTemporal->getRootVar();
        bindGiCB(vt);
        vt["gMVec"]                   = mpResources->getTexture("gMVec");
        vt["gScreenGiPosArea"]        = mpScreenGiPosArea;
        vt["gScreenGiNormInst"]       = mpScreenGiNormInst;
        vt["gScreenGiSecPosArea"]     = mpScreenGiSecPosArea;
        vt["gScreenGiSecNormInst"]    = mpScreenGiSecNormInst;
        vt["gScreenGiIrradIn"]        = mpScreenGiPing;
        vt["gScreenGiDirIrradIn"]     = mpScreenGiDirPing;
        vt["gScreenGiSecIrradIn"]     = mpScreenGiSecPing;
        vt["gScreenGiSecDirIrradIn"]  = mpScreenGiSecDirPing;
        vt["gPrevGiPosArea"]          = mpGiPrevPosArea[giPrev];
        vt["gPrevGiNormInst"]         = mpGiPrevNormInst[giPrev];
        vt["gPrevGiSecPosArea"]       = mpGiPrevSecPosArea[giPrev];
        vt["gPrevGiSecNormInst"]      = mpGiPrevSecNormInst[giPrev];
        vt["gGiHistIrradIn"]          = mpGiHistIrrad[giPrev];
        vt["gGiHistDirIn"]            = mpGiHistDir[giPrev];
        vt["gGiHistSecIrradIn"]       = mpGiHistSecIrrad[giPrev];
        vt["gGiHistSecDirIn"]         = mpGiHistSecDir[giPrev];
        vt["gCurrGiPosAreaOut"]       = mpGiPrevPosArea[giCurr];
        vt["gCurrGiNormInstOut"]      = mpGiPrevNormInst[giCurr];
        vt["gCurrGiSecPosAreaOut"]    = mpGiPrevSecPosArea[giCurr];
        vt["gCurrGiSecNormInstOut"]   = mpGiPrevSecNormInst[giCurr];
        vt["gGiHistIrradOut"]         = mpGiHistIrrad[giCurr];
        vt["gGiHistDirOut"]           = mpGiHistDir[giCurr];
        vt["gGiHistSecIrradOut"]      = mpGiHistSecIrrad[giCurr];
        vt["gGiHistSecDirOut"]        = mpGiHistSecDir[giCurr];
        vt["gScreenGiIrradOut"]       = mpScreenGiPong;
        vt["gScreenGiDirIrradOut"]    = mpScreenGiDirPong;
        vt["gScreenGiSecIrradOut"]    = mpScreenGiSecPong;
        vt["gScreenGiSecDirIrradOut"] = mpScreenGiSecDirPong;
        mpPureGiTemporal->execute(context, uint3(mPureGiDim, 1u));
        for (const auto& t : {mpScreenGiPong, mpScreenGiDirPong, mpScreenGiSecPong, mpScreenGiSecDirPong,
                              mpGiPrevPosArea[giCurr], mpGiPrevNormInst[giCurr], mpGiPrevSecPosArea[giCurr], mpGiPrevSecNormInst[giCurr],
                              mpGiHistIrrad[giCurr], mpGiHistDir[giCurr], mpGiHistSecIrrad[giCurr], mpGiHistSecDir[giCurr]})
            context->uavBarrier(t.get());
        finalGiIrrad    = mpScreenGiPong;
        finalGiDir      = mpScreenGiDirPong;
        finalGiSecIrrad = mpScreenGiSecPong;
        finalGiSecDir   = mpScreenGiSecDirPong;
        mGiHistoryValid = giTemporalEnable;
    }
    else
    {
        mGiHistoryValid = false;
    }

    if (mSettings.profile) { mGiSubTimers[3]->end(); mGiSubTimers[4]->begin(); }

    // 4. Full-res dual-facet upsample + directional diffuse/metallic response + behind-glass 3D coarse baked-cluster query
    {
        auto v = mpPureGiUpsample->getRootVar();
        bindGiCB(v);
        v["gScreenGiPosArea"] = mpScreenGiPosArea;
        v["gScreenGiNormInst"] = mpScreenGiNormInst;
        v["gScreenGiSecPosArea"] = mpScreenGiSecPosArea;
        v["gScreenGiSecNormInst"] = mpScreenGiSecNormInst;
        v["gScreenGiIrradIn"] = finalGiIrrad;
        v["gScreenGiDirIrradIn"] = finalGiDir;
        v["gScreenGiSecIrradIn"] = finalGiSecIrrad;
        v["gScreenGiSecDirIrradIn"] = finalGiSecDir;
        v["gDenseBricksIn"] = mpDenseBricksL456;
        v["gFineBricksIn"] = mpFineBrickHash;
        v["gVoxelHashIn"] = mpVoxelHash;
        v["gClusterKeysIn"] = mpClusterKeys;
        v["gBakedClustersIn"] = mpBakedClusters;
        v["gCoarseL7SlotsIn"] = mpCoarseL7Slots;
        v["gCoarseL7CountIn"] = mpCoarseL7Count;
        v["gSheetControl"] = mpCausticScanline->sslpmSheetControl();
        v["gSheets"] = mpCausticScanline->sslpmSheets();
        v["gSheetGiIrradIn"] = mpSheetGiIrrad;
        v["gTerminalPos"] = mpResources->getTexture("gPosW");
        v["gTerminalNorm"] = mpResources->getTexture("sspmTerminalNormal");
        v["gTerminalSurf"] = mpResources->getTexture("sspmTerminalSurface");
        v["gCameraPath"] = mpResources->getTexture("gPathInfo");
        v["gShadingNorm"] = mpResources->getTexture("SVGF_NormalW");
        v["gViewWorld"] = mpResources->getTexture("gViewWorld");
        v["gCompactMat"] = mpResources->getTexture("gNormalWRoughnessMaterialID");
        auto pureInd = mpResources->getTexture("sspmPureIndirect");
        v["gPureIndirectOut"] = pureInd;
        ref<Texture> reflInd;
        if (mSettings.fresnelReflection)
        {
            v["gReflPos"] = mpResources->getTexture("sspmReflPosW");
            v["gReflNorm"] = mpResources->getTexture("sspmReflNormal");
            v["gReflSurf"] = mpResources->getTexture("sspmReflSurface");
            reflInd = mpResources->getTexture("sspmReflIndirect");
            v["gReflIndirectOut"] = reflInd;
        }
        mpPureGiUpsample->execute(context, uint3(size, 1u));
        context->uavBarrier(pureInd.get());
        if (reflInd) context->uavBarrier(reflInd.get());
    }

    if (mSettings.profile) { mGiSubTimers[4]->end(); mpPureGiTimer->end(); }
}

void SSPM::evaluateDirectLighting(RenderContext* context, bool sceneDynamic, bool hasAnyMotionUpdate)
{
    if (!mpDirectLighting) return;
    if (mSettings.profile) mpDirectTimer->begin();

    const bool curEnv = mpScene->useEnvLight() && mpScene->getEnvMap() != nullptr;
    const bool curEmissive = mpScene->useEmissiveLights();
    if (curEnv != mDirectLightEnvActive || curEmissive != mDirectLightEmissiveActive)
    {
        mSceneProgramsDirty = true;
        mDiHistoryValid = false;
        createPrograms();
    }
    if (mDirectLightEnvActive && (!mpEnvMapSampler || mpEnvMapSampler->getEnvMap() != mpScene->getEnvMap()))
    {
        mpEnvMapSampler = std::make_unique<EnvMapSampler>(mpResources->getDevice(), mpScene->getEnvMap());
        mDiHistoryValid = false;
    }

    uint32_t activeEmissiveTris = 0u;
    if (mDirectLightEmissiveActive)
    {
        auto lc = mpScene->getILightCollection(context);
        activeEmissiveTris = lc ? lc->getActiveLightCount(context) : 0u;
        if (activeEmissiveTris > 0u)
        {
            if (!mpEmissiveSampler)
                mpEmissiveSampler = std::make_unique<LightBVHSampler>(context, lc);
            mpEmissiveSampler->update(context, lc);
            if (mStatistics.activeEmissiveTriangles != 0u && activeEmissiveTris != mStatistics.activeEmissiveTriangles)
            {
                mLightsDirty = true;
                mDiHistoryValid = false;
            }
        }
    }

    const uint32_t analyticCount = mpScene->useAnalyticLights() ? mpScene->getLightCount() : 0u;
    uint32_t nonDirAnalyticCount = 0u;
    uint32_t dirSunCount = 0u;
    float3 singleSunDir = float3(0.f, 1.f, 0.f);
    float3 singleSunLi = float3(0.f);
    for (uint32_t i = 0u; i < analyticCount; ++i)
    {
        const auto& lgt = mpScene->getLight(i);
        if (lgt->getType() == LightType::Directional)
        {
            ++dirSunCount;
            const auto& ld = lgt->getData();
            singleSunDir = -ld.dirW;
            singleSunLi = ld.intensity;
        }
        else
        {
            ++nonDirAnalyticCount;
        }
    }
    const uint32_t hasSingleDirSun = (dirSunCount == 1u) ? 1u : 0u;
    bool deterministicOnly = !mDirectLightEnvActive && (activeEmissiveTris == 0u) && (analyticCount <= 4u);
    if (deterministicOnly)
    {
        for (uint32_t i = 0u; i < analyticCount; ++i)
        {
            const auto t = mpScene->getLight(i)->getType();
            if (t != LightType::Point && t != LightType::Directional)
            {
                deterministicOnly = false;
                break;
            }
        }
    }

    if (deterministicOnly != mLastDeterministicDirect)
    {
        mSceneProgramsDirty = true;
        mDiHistoryValid = false;
        createPrograms();
    }
    mLastDeterministicDirect = deterministicOnly;
    const uint32_t enableDirect = (mSettings.enableGlobal && mSettings.globalComponent != 2u) ? 1u : 0u;
    if (!mDiHistoryValid) mDiWarmFrames = 0u;
    const uint32_t holdWarmTarget = (mSettings.gameMode && mSettings.temporalReuse) ? 5u : 16u;
    const bool staticHold = !deterministicOnly && enableDirect != 0u && mDiHistoryValid &&
        (mDiWarmFrames >= 12u) && (mStaticStabilizeFrames >= holdWarmTarget) && !mCameraMovedThisFrame && !sceneDynamic;

    // Exact static hold: once the short N<=5 window completes on a static pose, retain the exact output (RMS = 0.0, zero 256-frame drift).
    if (staticHold && !hasAnyMotionUpdate)
    {
        if (mSettings.profile) mpDirectTimer->end();
        return;
    }

    const auto size = mpResources->getScreenSize();
    if (!staticHold)
        ++mDiSeedOrdinal;
    const uint32_t frameSeed = pathSequenceHash(mSettings.randomSeed ^ (mDiSeedOrdinal * 0x9e3779b9u));

    const auto& camData = mpScene->getCamera()->getData();
    const float lenU = std::sqrt(camData.cameraU.x * camData.cameraU.x + camData.cameraU.y * camData.cameraU.y + camData.cameraU.z * camData.cameraU.z);
    const float lenW = std::max(1e-6f, std::sqrt(camData.cameraW.x * camData.cameraW.x + camData.cameraW.y * camData.cameraW.y + camData.cameraW.z * camData.cameraW.z));
    const float pixelWorldScale = (2.f * lenU) / (lenW * float(std::max(1u, size.x)));
    const bool hasIndirectGi = !deterministicOnly && mSettings.pureScreenGI && mpScreenGiPing != nullptr;

    auto directTex = mpResources->getTexture("sspmDirectRadiance");
    auto pureIndTex = mSettings.pureScreenGI ? mpResources->getTexture("sspmPureIndirect") : nullptr;
    ref<Texture> reflDirectTex = mSettings.fresnelReflection ? mpResources->getTexture("sspmReflDirectIrrad") : nullptr;

    mDiPing ^= 1u;
    const uint32_t diPrev = mDiPing ^ 1u;
    const uint32_t diCurr = mDiPing;
    const bool diTemporalValid = !deterministicOnly && mDiHistoryValid && mpDiPrevPosW[diPrev] != nullptr && mpDiPrevNormInst[diPrev] != nullptr;

    auto bindCommonDi = [&](const ShaderVar& var)
    {
        mpScene->bindShaderData(var["gScene"]);
        mpScene->bindShaderDataForRaytracing(context, var["gScene"]);
        auto cb = var["DirectLightingCB"];
        if (mDirectLightEnvActive && mpEnvMapSampler)
            mpEnvMapSampler->bindShaderData(cb["gEnvMapSampler"]);
        if (mDirectLightEmissiveActive && mpEmissiveSampler && activeEmissiveTris > 0u)
            mpEmissiveSampler->bindShaderData(cb["gEmissiveSampler"]);
        cb["gScreenDim"] = size;
        cb["gDiDim"] = mDiReservoirDim;
        cb["gFrameSeed"] = frameSeed;
        cb["gRisCandidates"] = std::max(1u, mSettings.directRisCandidates);
        cb["gEnableDirect"] = enableDirect;
        cb["gDeterministicAnalyticOnly"] = deterministicOnly ? 1u : 0u;
        cb["gAnalyticCount"] = analyticCount;
        cb["gNonDirAnalyticCount"] = nonDirAnalyticCount;
        cb["gHasSingleDirSun"] = hasSingleDirSun;
        cb["gSingleSunDir"] = singleSunDir;
        cb["gSingleSunLi"] = singleSunLi;
        cb["gEmissiveScale"] = mSettings.emissiveScale;
        cb["gTemporalValid"] = diTemporalValid ? 1u : 0u;
        cb["gCameraMoved"] = mCameraMovedThisFrame ? 1u : 0u;
        cb["gSceneDynamic"] = sceneDynamic ? 1u : 0u;
        cb["gStaticHold"] = staticHold ? 1u : 0u;
        cb["gPixelWorldScale"] = pixelWorldScale;
        cb["gViewProj"] = mpResources->getFrameState().viewProjection;
        cb["gPrevViewProj"] = camData.prevViewProjMatNoJitter;
        cb["gCameraPos"] = camData.posW;
        if (deterministicOnly)
            var["gVBuffer"] = mpResources->getTexture("gVBuffer");
        var["gPosW"] = mpResources->getTexture("gPosW");
        var["gViewWorld"] = mpResources->getTexture("gViewWorld");
        var["gShadingNormRough"] = mpResources->getTexture("SVGF_NormalW");
        var["gCompactMat"] = mpResources->getTexture("gNormalWRoughnessMaterialID");
        var["gCameraPath"] = mpResources->getTexture("gPathInfo");
    };

    if (deterministicOnly || !mpDirectSpatialShade || !mpDirectFilterStoch || !mpDirectComposite || !mpDiReservoirs[0] || !mpDiMidReservoirs || !mpDiPrevPosW[0] || !mpDiStochPing || !mpDiStochPong)
    {
        auto v1 = mpDirectLighting->getRootVar();
        bindCommonDi(v1);
        v1["gDirectOut"] = directTex;
        if (mSettings.fresnelReflection)
        {
            v1["gReflPosW"] = mpResources->getTexture("sspmReflPosW");
            v1["gReflNormal"] = mpResources->getTexture("sspmReflNormal");
            v1["gReflDirectOut"] = reflDirectTex;
        }
        mpDirectLighting->execute(context, uint3(size, 1u));
        context->uavBarrier(directTex.get());
        if (reflDirectTex) context->uavBarrier(reflDirectTex.get());
        mDiHistoryValid = false;
    }
    else
    {
        // Pass 1 (1/2-res 960x540): Disocclusion-Boosted Initial Canonical MIS + Surface-Validated Temporal Reservoir Reuse
        if (mSettings.profile) mDiSubTimers[0]->begin();
        {
            auto v1 = mpDirectLighting->getRootVar();
            bindCommonDi(v1);
            v1["gTerminalNorm"]     = mpResources->getTexture("sspmTerminalNormal");
            v1["gTerminalSurf"]     = mpResources->getTexture("sspmTerminalSurface");
            v1["gCameraPath"]       = mpResources->getTexture("gPathInfo");
            v1["gMVec"]             = mpResources->getTexture("gMVec");
            v1["gPrevPosW"]         = diTemporalValid ? mpDiPrevPosW[diPrev] : mpDiPrevPosW[diCurr];
            v1["gPrevNormInst"]     = diTemporalValid ? mpDiPrevNormInst[diPrev] : mpDiPrevNormInst[diCurr];
            v1["gPrevReservoirs"]   = mpDiReservoirs[diPrev];
            v1["gMidReservoirsOut"] = mpDiMidReservoirs;
            mpDirectLighting->execute(context, uint3(mDiReservoirDim, 1u));
            context->uavBarrier(mpDiMidReservoirs.get());
        }
        if (mSettings.profile) { mDiSubTimers[0]->end(); mDiSubTimers[1]->begin(); }

        // Pass 2 (1/2-res 960x540): Inward-Reflected Spatial Reservoir Reuse + Demodulated Stochastic Sky/Emissive Shading
        {
            auto v2 = mpDirectSpatialShade->getRootVar();
            bindCommonDi(v2);
            v2["gTerminalNorm"]      = mpResources->getTexture("sspmTerminalNormal");
            v2["gTerminalSurf"]      = mpResources->getTexture("sspmTerminalSurface");
            v2["gMVec"]              = mpResources->getTexture("gMVec");
            v2["gMidReservoirsIn"]   = mpDiMidReservoirs;
            v2["gCurrReservoirsOut"] = mpDiReservoirs[diCurr];
            v2["gCurrPosOut"]        = mpDiPrevPosW[diCurr];
            v2["gCurrNormInstOut"]   = mpDiPrevNormInst[diCurr];
            v2["gStochDiOut"]        = mpDiStochPing;
            mpDirectSpatialShade->execute(context, uint3(mDiReservoirDim, 1u));
            context->uavBarrier(mpDiReservoirs[diCurr].get());
            context->uavBarrier(mpDiPrevPosW[diCurr].get());
            context->uavBarrier(mpDiPrevNormInst[diCurr].get());
            context->uavBarrier(mpDiStochPing.get());
        }
        if (mSettings.profile) { mDiSubTimers[1]->end(); mDiSubTimers[2]->begin(); }

        // Pass 3 (1/2-res 960x540): 3-pass (steps = 1 -> 3 -> 8 half-res) Demodulated Coplanar Manifold Filter
        {
            const auto texTermNorm = mpResources->getTexture("sspmTerminalNormal");
            const auto texTermSurf = mpResources->getTexture("sspmTerminalSurface");
            constexpr uint32_t kDiSteps[] = {1u, 3u, 8u};
            for (uint32_t fp = 0u; fp < 3u; ++fp)
            {
                const bool even = (fp & 1u) == 0u;
                const auto& sIn  = even ? mpDiStochPing : mpDiStochPong;
                const auto& sOut = even ? mpDiStochPong : mpDiStochPing;

                auto vf = mpDirectFilterStoch->getRootVar();
                auto fcb = vf["DirectLightingCB"];
                fcb["gScreenDim"]       = size;
                fcb["gDiDim"]           = mDiReservoirDim;
                fcb["gEnableDirect"]    = enableDirect;
                fcb["gPixelWorldScale"] = pixelWorldScale;
                fcb["gCameraPos"]       = camData.posW;
                fcb["gDiFilterStep"]    = kDiSteps[fp];
                fcb["gDiFilterFinal"]   = (fp == 2u) ? 1u : 0u;
                vf["gCurrPosIn"]        = mpDiPrevPosW[diCurr];
                vf["gCurrNormInstIn"]   = mpDiPrevNormInst[diCurr];
                vf["gStochDiIn"]        = sIn;
                vf["gStochDiOut"]       = sOut;
                mpDirectFilterStoch->execute(context, uint3(mDiReservoirDim, 1u));
                context->uavBarrier(sOut.get());
            }

            auto finalStochDi = mpDiStochPong;
            if (mpDirectTemporalStoch && mpDiStochHist[0] && mpDiStochHist[1])
            {
                const bool stochTemporalOk = diTemporalValid && mSettings.temporalReuse;
                auto vt = mpDirectTemporalStoch->getRootVar();
                auto tcb = vt["DirectLightingCB"];
                tcb["gScreenDim"]       = size;
                tcb["gDiDim"]           = mDiReservoirDim;
                tcb["gEnableDirect"]    = enableDirect;
                tcb["gTemporalValid"]   = stochTemporalOk ? 1u : 0u;
                tcb["gSceneDynamic"]    = sceneDynamic ? 1u : 0u;
                tcb["gPixelWorldScale"] = pixelWorldScale;
                tcb["gViewProj"]        = mpResources->getFrameState().viewProjection;
                tcb["gPrevViewProj"]    = camData.prevViewProjMatNoJitter;
                tcb["gCameraPos"]       = camData.posW;
                vt["gStochDiIn"]        = mpDiStochPong;
                vt["gCurrPosIn"]        = mpDiPrevPosW[diCurr];
                vt["gCurrNormInstIn"]   = mpDiPrevNormInst[diCurr];
                vt["gPrevPosW"]         = stochTemporalOk ? mpDiPrevPosW[diPrev] : mpDiPrevPosW[diCurr];
                vt["gPrevNormInst"]     = stochTemporalOk ? mpDiPrevNormInst[diPrev] : mpDiPrevNormInst[diCurr];
                vt["gDiStochHistIn"]    = stochTemporalOk ? mpDiStochHist[diPrev] : mpDiStochHist[diCurr];
                vt["gTerminalSurf"]     = texTermSurf;
                vt["gMVec"]             = mpResources->getTexture("gMVec");
                vt["gStochDiOut"]       = mpDiStochPing;
                vt["gDiStochHistOut"]   = mpDiStochHist[diCurr];
                mpDirectTemporalStoch->execute(context, uint3(mDiReservoirDim, 1u));
                context->uavBarrier(mpDiStochPing.get());
                context->uavBarrier(mpDiStochHist[diCurr].get());
                finalStochDi = mpDiStochPing;
            }

            // Pass 4 (Full-res 1920x1080): Exact Per-Pixel Sun Shadow + Normal-Mapped GGX/Frostbite + Coplanar Bilateral Stochastic DI Upsample
            auto vc = mpDirectComposite->getRootVar();
            bindCommonDi(vc);
            vc["gTerminalNorm"]    = texTermNorm;
            vc["gTerminalSurf"]    = texTermSurf;
            vc["gCurrPosIn"]       = mpDiPrevPosW[diCurr];
            vc["gCurrNormInstIn"]  = mpDiPrevNormInst[diCurr];
            vc["gMidReservoirsIn"] = mpDiMidReservoirs;
            vc["gStochDiIn"]       = finalStochDi;
            vc["gDirectOut"]       = directTex;
            if (mSettings.fresnelReflection)
            {
                vc["gReflPosW"]      = mpResources->getTexture("sspmReflPosW");
                vc["gReflNormal"]    = mpResources->getTexture("sspmReflNormal");
                vc["gReflDirectOut"] = reflDirectTex;
            }
            mpDirectComposite->execute(context, uint3(size, 1u));
            context->uavBarrier(directTex.get());
            if (reflDirectTex) context->uavBarrier(reflDirectTex.get());
            if (hasIndirectGi && pureIndTex) context->uavBarrier(pureIndTex.get());
        }
        if (mSettings.profile) mDiSubTimers[2]->end();
        mDiHistoryValid = (enableDirect != 0u);
        if (mDiHistoryValid && mDiWarmFrames < 1000u) ++mDiWarmFrames;
    }

    if (mSettings.profile) mpDirectTimer->end();
}

void SSPM::postProcess(RenderContext* context)
{
    if (mSettings.profile) mTimers[4]->begin();
    auto var = mpPost->getRootVar();
    if (mpPlanarGlobalAtlas) mpPlanarGlobalAtlas->bind(var);
    const bool skipLegacyPostDensity = canSkipLegacyScreenDensity();
    var["PerFrame"]["screenDim"] = mpResources->getScreenSize();
    var["PerFrame"]["viewProjMat"] = mpResources->getFrameState().viewProjection;
    var["PerFrame"]["wGlobal"] = 1.f / (3.14159265358979323846f * mSettings.globalRadius * mSettings.globalRadius);
    var["gPosW"] = mpResources->getTexture("gPosW");
    var["gThp"] = mpResources->getTexture("gThp");
    var["gDiffuseRadianceHitDist"] = mpResources->getTexture("gDiffuseRadianceHitDist");
    var["gEmissive"] = mpResources->getTexture("gEmissive");
    var["gSpecularRadianceHitDist"] = mpResources->getTexture("gSpecularRadianceHitDist");
    var["gPhotonImage"] = mpResources->getTexture("gPhotonImage");
    var["PerFrame"]["gSurfaceMode"] = mSettings.gameMode ? mSettings.surfaceMode : 0u;
    if(mSettings.surfaceBoundary>=6u) var["gCameraPath"]=mpResources->getTexture("gPathInfo");
    if((mSettings.referenceAlignment&2u)!=0u)
        var["gBeamFlux"] = mpResources->getTexture("sspmGameIndirectHorizontal");
    if (mSettings.terminalFluxField) var["gTerminalCausticFlux"] = mpFluxField->terminalFlux();
    if (mSettings.fluxFieldMode >= SurfaceFluxField::kPartialTerminalMode)
        var["gCausticFieldArgs"] = mpFluxField->fallbackArgs();
    var["PerFrame"]["gFuseGame"] = uint32_t(mSettings.gameMode && (mSettings.surfaceMode>=3u || mSettings.splitEstimate));
    if (!skipLegacyPostDensity)
    {
        var["gPhotonRadianceFinal"] = mpResources->getTexture("gPhotonRadianceFinal");
        var["gSampler"] = mpSampler;
        var["gReceiverPosition"] = mpResources->getTexture("gDiffuseDepth");
        var["gReceiverNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
        var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
        var["gTerminalNormal"] = mpResources->getTexture("sspmTerminalNormal");
        var["gTerminalSurface"] = mpResources->getTexture("sspmTerminalSurface");
        var["gSurfaceStatus"] = mpResources->getTexture("sspmGameSurfaceStatus");
        if(mSettings.surfaceBoundary==7u) var["gNearNarrowFinal"]=mpResources->getTexture("sspmGameDirectHorizontal");
        var["gReceiverOwners"] = mpResources->getTexture("sspmGameReceiverOwners");
        var["gSecondaryFinal"] = mpResources->getTexture("sspmGameSecondaryFinal");
        var["gSecondaryPosition"] = mpResources->getTexture("sspmReceiverPosition");
        var["gPhotonRadiance"] = mpResources->getTexture("gPhotonRadiance");
        var["gSecondaryFlux"] = mpResources->getTexture("sspmGameSecondaryFlux");
        var["gRareOwners"]=mpResources->getTexture("sspmGameRareOwners");var["gRareReceivers"]=mpRareReceivers;
        var["gRareTiles"]=mpRareTiles;
        if(mSettings.surfaceBoundary>=2u)
        {
            var["gBoundaryPageIDs"]=mpBoundaryPageIDs;var["gBoundaryPatches"]=mpBoundaryPatches;
            var["gBoundaryFinal"]=mpBoundaryFinal;
            var["gBoundaryPrimaryTiles"]=mpBoundaryPrimaryTiles;
            if (mSettings.globalRefractedSupport) var["gBoundaryAllocator"] = mpBoundaryAllocator;
            if(mSettings.surfaceBoundary>=3u) bindBoundaryChart(var["PerFrame"]);
        }
    }
    else if (mSettings.fresnelReflection && !mSettings.pureScreenGI && !mpPlanarGlobalAtlas)
    {
        var["gPhotonRadianceFinal"] = mpResources->getTexture("gPhotonRadianceFinal");
        var["gReceiverPosition"] = mpResources->getTexture("gDiffuseDepth");
        var["gReceiverNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
        var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    }
    if (mSettings.gameMode && mSettings.pureScreenGI)
        var["gPureIndirect"] = mpResources->getTexture("sspmPureIndirect");
    if (mSettings.gameMode && mSettings.decoupledDirect)
        var["gDirectRadiance"] = mpResources->getTexture("sspmDirectRadiance");
    const bool runShortStabilize = mSettings.gameMode && mSettings.pureScreenGI && mSettings.temporalReuse &&
                                   mpShortStabilize != nullptr && mpStabilizeInput != nullptr && mpStabilizeHist[0] != nullptr;
    const bool runReflTemporal = mSettings.gameMode && mSettings.fresnelReflection && runShortStabilize &&
                                 mpReflHist[0] != nullptr && mpReflHist[1] != nullptr;
    var["PerFrame"]["gHasMeshDeform"] = mHasMeshDeformThisFrame ? 1u : 0u;
    if (mSettings.gameMode && mSettings.fresnelReflection)
    {
        var["gReflPosW"] = mpResources->getTexture("sspmReflPosW");
        var["gReflNormal"] = mpResources->getTexture("sspmReflNormal");
        var["gReflSurface"] = mpResources->getTexture("sspmReflSurface");
        var["gReflThroughput"] = mpResources->getTexture("sspmReflThroughput");
        if (mSettings.pureScreenGI)
            var["gReflIndirect"] = mpResources->getTexture("sspmReflIndirect");
        if (mSettings.causticScanline == CausticScanline::kLinePyramidMode)
            var["gReflCaustic"] = mpResources->getTexture("sspmReflCaustic");
        if (mSettings.decoupledDirect)
            var["gReflDirectIrrad"] = mpResources->getTexture("sspmReflDirectIrrad");
        if (runReflTemporal)
        {
            mReflPing ^= 1u;
            const uint32_t rPrev = mReflPing ^ 1u;
            const uint32_t rCurr = mReflPing;
            var["PerFrame"]["gReflTemporalActive"] = 1u;
            var["PerFrame"]["gReflHistoryValid"] = mReflHistoryValid ? 1u : 0u;
            var["gMVec"] = mpResources->getTexture("gMVec");
            var["gReflHistIn"] = mpReflHist[rPrev];
            var["gReflHistOut"] = mpReflHist[rCurr];
        }
        else
        {
            var["PerFrame"]["gReflTemporalActive"] = 0u;
            var["PerFrame"]["gReflHistoryValid"] = 0u;
            mReflHistoryValid = false;
        }
    }
    else
    {
        var["PerFrame"]["gReflTemporalActive"] = 0u;
        var["PerFrame"]["gReflHistoryValid"] = 0u;
        mReflHistoryValid = false;
    }
    const bool writeLegacyOutputs = !skipLegacyPostDensity || mSettings.useBilateralFilter || !runShortStabilize;
    var["PerFrame"]["gWeightedCamera"] = uint32_t(mSettings.weightedCamera);
    var["PerFrame"]["gWriteStabilizeGuide"] = uint32_t(runShortStabilize);
    var["PerFrame"]["gWriteLegacyOutputs"] = uint32_t(writeLegacyOutputs);
    var["finalOutput"] = runShortStabilize ? mpStabilizeInput : mpResources->getTexture("finalOutput");
    mpPost->execute(context, uint3(mpResources->getScreenSize(), 1));
    if (runReflTemporal)
    {
        context->uavBarrier(mpReflHist[mReflPing].get());
        mReflHistoryValid = true;
    }
    if (runShortStabilize)
    {
        context->uavBarrier(mpStabilizeInput.get());
        if (mCameraMovedThisFrame || mSceneDynamicThisFrame || mHasMeshDeformThisFrame || !mStabilizeHistoryValid)
            mStaticStabilizeFrames = 0u;
        else if (mStaticStabilizeFrames < 100u)
            ++mStaticStabilizeFrames;

        mStabilizePing ^= 1u;
        const uint32_t sPrev = mStabilizePing ^ 1u;
        const uint32_t sCurr = mStabilizePing;
        const auto size = mpResources->getScreenSize();
        const bool hasStochasticPhotons = mSettings.enableGlobal || mSettings.enableCaustic;
        auto sv = mpShortStabilize->getRootVar();
        auto scb = sv["ShortStabilizeCB"];
        scb["gScreenDim"] = size;
        scb["gHistoryValid"] = mStabilizeHistoryValid ? 1u : 0u;
        scb["gActive"] = (!mLastDeterministicDirect || hasStochasticPhotons) ? 1u : 0u;
        scb["gStaticLock"] = (!mCameraMovedThisFrame && !mSceneDynamicThisFrame && !mHasMeshDeformThisFrame && mStaticStabilizeFrames > 5u) ? 1u : 0u;
        scb["gMaxWindow"] = 5.0f;
        scb["gCameraJitter"] = mpResources->getCameraJitter();
        scb["gMotionJitter"] = mpResources->isMotionJitterActive() ? 1u : 0u;
        scb["gHasMeshDeform"] = mHasMeshDeformThisFrame ? 1u : 0u;
        const auto camData = mpScene->getCamera() ? mpScene->getCamera()->getData() : CameraData{};
        scb["gPrevViewProj"] = mpScene->getCamera() ? camData.prevViewProjMatNoJitter : mpResources->getFrameState().viewProjection;
        scb["gViewProj"] = mpResources->getFrameState().viewProjection;
        scb["gCameraPos"] = camData.posW;
        scb["gCameraU"] = camData.cameraU;
        scb["gCameraV"] = camData.cameraV;
        scb["gCameraW"] = camData.cameraW;
        sv["gCurrIn"] = mpStabilizeInput;
        sv["gMVec"] = mpResources->getTexture("gMVec");
        sv["gPosW"] = mpResources->getTexture("gPosW");
        sv["gThp"] = mpResources->getTexture("gThp");
        sv["gTerminalNorm"] = mpResources->getTexture("sspmTerminalNormal");
        sv["gTerminalSurf"] = mpResources->getTexture("sspmTerminalSurface");
        sv["gCameraPath"] = mpResources->getTexture("gPathInfo");
        sv["gHistIn"] = mpStabilizeHist[sPrev];
        sv["gHistOut"] = mpStabilizeHist[sCurr];
        sv["gFinalOut"] = mpResources->getTexture("finalOutput");
        mpShortStabilize->execute(context, uint3(size, 1u));
        context->uavBarrier(mpStabilizeHist[sCurr].get());
        context->uavBarrier(mpResources->getTexture("finalOutput").get());
        mStabilizeHistoryValid = true;
    }
    else if (mSettings.gameMode && (mSettings.surfaceMode>=3u || mSettings.splitEstimate))
    {
        context->uavBarrier(mpResources->getTexture("finalOutput").get());
    }
    if (writeLegacyOutputs)
    {
        context->uavBarrier(mpResources->getTexture("gSpecularRadianceHitDist").get());
        context->uavBarrier(mpResources->getTexture("gPhotonImage").get());
    }
    if (mSettings.useBilateralFilter)
    {
        if (!mpBilateral)
            mpBilateral = ComputePass::create(mpResources->getDevice(), std::string(kShaderRoot) + "Bilateral.cs.slang");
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
    mPendingSceneUpdates |= updates;
    if (is_set(updates, kReceiverGeometryChanges))
    {
        mPhotonPrefixReady = false;
        mOpticalGeometryDirty = true;
        mGuideHistoryValid = false;
        if (mpPlanarGlobalAtlas) mpPlanarGlobalAtlas->invalidate();
    }
    if (mSettings.independentDeposit && is_set(updates, IScene::UpdateFlags::MaterialsChanged)) mProgramsDirty=true;
    const auto structuralLightUpdates = IScene::UpdateFlags::LightIntensityChanged | IScene::UpdateFlags::LightPropertiesChanged |
        IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::EmissiveMaterialsChanged |
        IScene::UpdateFlags::EnvMapChanged | IScene::UpdateFlags::RenderSettingsChanged;
    if (is_set(updates, structuralLightUpdates))
        mLightsDirty = true;
    const auto anyLightUpdates = structuralLightUpdates | IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightCollectionChanged;
    if (is_set(updates, anyLightUpdates)) { mGuideHistoryValid = false; refresh(); }
}

void SSPM::execute(RenderContext* context)
{
    if (!mpScene || !mpResources->getWidth() || !mpResources->getHeight()) return;
    updateSurfaceResources();
    const auto updates = mpScene->getUpdates() | mPendingSceneUpdates;
    mPendingSceneUpdates = IScene::UpdateFlags::None;
    const auto curVp = mpResources->getFrameState().viewProjection;
    bool vpChanged = false;
    if (mPrevViewProjValid)
    {
        for (uint32_t r = 0u; r < 4u && !vpChanged; ++r)
            for (uint32_t c = 0u; c < 4u; ++c)
                if (std::abs(curVp[r][c] - mPrevViewProj[r][c]) > 1e-6f)
                    vpChanged = true;
    }
    mPrevViewProj = curVp;
    mPrevViewProjValid = true;
    const auto structuralDynamicFlags = IScene::UpdateFlags::MaterialsChanged | IScene::UpdateFlags::GeometryChanged |
        IScene::UpdateFlags::LightIntensityChanged | IScene::UpdateFlags::LightPropertiesChanged |
        IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::EmissiveMaterialsChanged |
        IScene::UpdateFlags::EnvMapChanged | IScene::UpdateFlags::RenderSettingsChanged;
    const bool hasMeshDeform = is_set(updates, IScene::UpdateFlags::MeshesChanged | IScene::UpdateFlags::DisplacementChanged);
    mHasMeshDeformThisFrame = hasMeshDeform;
    const bool hasAnyMotionUpdate = is_set(updates, kReceiverGeometryChanges | IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightCollectionChanged);
    if (is_set(updates, structuralDynamicFlags) || hasMeshDeform || hasAnyMotionUpdate)
        mGuideHistoryValid = false;
    // In generalPbrGI + pureScreenGI mode, localized node/prop animations (GeometryMoved / LightsMoved) and dynamic water/mesh deformations
    // (MeshesChanged / DisplacementChanged) preserve temporal GI/DI accumulation on static walls while clamping dynamic/refracted history responsively.
    const bool sceneDynamic = is_set(updates, structuralDynamicFlags) ||
        (!(mSettings.gameMode && mSettings.generalPbrGI && mSettings.pureScreenGI) && hasMeshDeform) ||
        (!(mSettings.gameMode && mSettings.generalPbrGI) && hasAnyMotionUpdate);
    const bool cameraMoved = vpChanged || is_set(updates, IScene::UpdateFlags::CameraMoved | IScene::UpdateFlags::CameraSwitched);
    mCameraMovedThisFrame = cameraMoved;
    mSceneDynamicThisFrame = sceneDynamic;
    if (is_set(updates, IScene::UpdateFlags::CameraSwitched))
    {
        mDiHistoryValid = false;
        mGiHistoryValid = false;
        mStabilizeHistoryValid = false;
        mStaticStabilizeFrames = 0u;
        mQuotaFocusValid = false;
        mAnchoredTargetValid = false;
        mLatticeCamValid = false;
        mLightsDirty = true;
    }
    if (mSettings.gameMode && mSettings.generalPbrGI && mQuotaFocusValid && mpScene->getCamera())
    {
        const auto& camData = mpScene->getCamera()->getData();
        const auto& bnd = mpScene->getSceneBounds();
        const float3 curAnchor = clamp(camData.posW, bnd.minPoint, bnd.maxPoint);
        if (length(curAnchor - mLastQuotaFocusPos) > 16.0f)
            mLightsDirty = true;
    }
    if (is_set(updates, kReceiverGeometryChanges))
    {
        mPhotonPrefixReady = false;
        mOpticalGeometryDirty = true;
        if (mpPlanarGlobalAtlas) mpPlanarGlobalAtlas->invalidate();
    }
    if (is_set(updates, IScene::UpdateFlags::RecompileNeeded)) mProgramsDirty = true;
    if (mSettings.gameMode && mSettings.independentDeposit && is_set(updates, IScene::UpdateFlags::MaterialsChanged)) mProgramsDirty = true;
    const auto structuralLightUpdates = IScene::UpdateFlags::LightIntensityChanged | IScene::UpdateFlags::LightPropertiesChanged |
        IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::EmissiveMaterialsChanged |
        IScene::UpdateFlags::EnvMapChanged | IScene::UpdateFlags::RenderSettingsChanged;
    if (is_set(updates, structuralLightUpdates))
        mLightsDirty = true;
    const auto anyLightUpdates = structuralLightUpdates | IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightCollectionChanged;
    if (is_set(updates, anyLightUpdates)) { mGuideHistoryValid = false; refresh(); }
    const auto imageUpdates = IScene::UpdateFlags::CameraMoved | IScene::UpdateFlags::CameraSwitched |
        IScene::UpdateFlags::MaterialsChanged | IScene::UpdateFlags::GeometryMoved | IScene::UpdateFlags::MeshesChanged;
    mStatistics.cameraRefresh=is_set(updates,IScene::UpdateFlags::CameraMoved | IScene::UpdateFlags::CameraSwitched);
    if (is_set(updates, imageUpdates) || !mpResources->getFrameState().historyValid) refresh();
    if (mLightsDirty)
    {
        createLightSamples(context);
        mPhotonPrefixReady = false;
        mGuideHistoryValid = false;
    }
    if (mSettings.gameMode && mSettings.generalPbrGI)
    {
        const bool curEnv = mpScene->useEnvLight() && mpScene->getEnvMap() != nullptr;
        if (curEnv != mGenerateEnvActive) mSceneProgramsDirty = true;
    }
    if (mProgramsDirty || mSceneProgramsDirty) { createPrograms(); mDiHistoryValid = false; mGiHistoryValid = false; mStabilizeHistoryValid = false; mReflHistoryValid = false; refresh(); }
    const bool skipLegacyDensity = canSkipLegacyScreenDensity();
    if (mSettings.profile) mTimers[6]->begin();
    if (mSettings.gameMode && mSettings.pureScreenGI && mpCausticScanline)
    {
        mpCausticScanline->prepareLinePyramid(context, mSettings.profile, mSettings.fresnelReflection);
        preparePureScreenGI(context);
    }
    else if (mpPlanarGlobalAtlas)
    {
        mpPlanarGlobalAtlas->prepare(context);
    }
    if (mSettings.gameMode && mSettings.surfaceMode >= 3u && !skipLegacyDensity) buildReceiverLayer(context);
    if(mSettings.surfaceBoundary>=2u && !skipLegacyDensity) buildBoundaryReceivers(context);
    if(mSettings.worldFootprint==2u && !mSettings.terminalFluxField && mSettings.causticScanline != CausticScanline::kLinePyramidMode)
    {
        const auto size=mpResources->getScreenSize();
        const uint32_t count=uint32_t(mpBeamReceiverBounds->getSize()/16u);
        auto clear=mpClearBeamBounds->getRootVar();
        clear["GridFrame"]["screenDim"]=size;clear["GridFrame"]["receiverCount"]=count;
        clear["receiverBounds"]=mpBeamReceiverBounds;
        mpClearBeamBounds->execute(context,uint3(count,1,1));context->uavBarrier(mpBeamReceiverBounds.get());
        auto gather=mpGatherBeamBounds->getRootVar();
        gather["GridFrame"]["screenDim"]=size;gather["GridFrame"]["receiverCount"]=count;
        gather["receiverBounds"]=mpBeamReceiverBounds;gather["primaryTiles"]=mpBoundaryPrimaryTiles;
        gather["receiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");
        gather["receiverSurface"]=mpResources->getTexture("sspmReceiverSurface");
        mpGatherBeamBounds->execute(context,uint3((size+uint2(7u))/8u,1));context->uavBarrier(mpBeamReceiverBounds.get());
    }
    if (mSettings.profile) mTimers[6]->end();
    mGeneratedThisFrame = mGeneratePending || mSettings.regenerateEveryFrame;
    if (mGeneratedThisFrame) generatePhotons(context);
    splatPhotons(context);
    if (mSettings.gameMode && mSettings.decoupledDirect) evaluateDirectLighting(context, sceneDynamic, hasAnyMotionUpdate);
    postProcess(context);
    if (mSettings.profile) mTimers[5]->begin();
    if (mSettings.gameMode && mSettings.surfaceMode<3u && !mSettings.splitEstimate)
    {
        if (!mpGameCompose)
            mpGameCompose = ComputePass::create(mpResources->getDevice(), std::string(kShaderRoot) + "GameCompose.cs.slang");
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
        for (auto& timer : mPhotonTimers) timer->resolve();
        if (mSettings.gameMode && mSettings.decoupledDirect && mpDirectTimer)
        {
            mpDirectTimer->resolve();
            for (auto& t : mDiSubTimers) if (t) t->resolve();
        }
        if (mSettings.gameMode && mSettings.pureScreenGI && mpPureGiTimer)
        {
            mpPureGiTimer->resolve();
            for (auto& t : mGiSubTimers) if (t) t->resolve();
        }
        if (mpCausticScanline) mpCausticScanline->resolveTimers();
        else if(mSettings.worldFootprint) for(auto& timer:mBeamTimers) timer->resolve();
        if(mpStructuredCaustics) mpStructuredCaustics->resolveTimers();
        if(mpFluxField) mpFluxField->resolveTimers();
    }
    ++mExecutedFrames;
    ++mStatistics.frameSinceReset;
    acknowledgeRefresh();
}

nlohmann::ordered_json SSPM::writeSurfaceReplayInputs(RenderContext* context, const std::filesystem::path& directory) const
{
    const auto terminalFlux = mpFluxField ? mpFluxField->terminalFlux() : nullptr;
    if (mSettings.worldFootprint != 2u || !mpBeamDrawArgs || !mpBeamRecords || (!terminalFlux && !mpCausticScanline))
        throw std::runtime_error("Surface replay requires world-space beams and a terminal field or screen caustic mode.");

    const auto drawArgs = context->readBuffer<uint32_t>(mpBeamDrawArgs.get());
    const auto stride = beamRecordSize(mSettings.worldFootprint);
    const auto write = [&](const char* name, const void* data, size_t size)
    {
        std::ofstream file(directory / name, std::ios::binary);
        if (size) file.write(static_cast<const char*>(data), size);
        if (!file) throw std::runtime_error(std::string("Could not write surface replay capture: ") + name);
    };
    // 从同一帧的原始光束缓冲读取，保留实际写入顺序与完整 RGB 通量。
    const size_t beamBytes = size_t(drawArgs.at(1)) * stride;
    if (beamBytes > mpBeamRecords->getSize()) throw std::runtime_error("Surface replay beam count exceeds capacity.");
    std::vector<uint8_t> beamData(beamBytes);
    if (beamBytes) context->readBuffer(mpBeamRecords.get(), beamData.data(), 0, beamBytes);
    write("surface-replay-beams.bin", beamData.data(), beamData.size());
    if (!terminalFlux)
        return {{"requestedRecords", drawArgs.at(4)}, {"recordCount", drawArgs.at(1)}, {"recordStride", stride},
                {"terminalFormat", nullptr}, {"terminalBytes", 0}};
    const auto fieldData = mpResources->readTexture(context, terminalFlux);
    write("surface-replay-terminal.bin", fieldData.data(), fieldData.size());
    return {{"requestedRecords", drawArgs.at(4)}, {"recordCount", drawArgs.at(1)}, {"recordStride", stride},
        {"terminalFormat", to_string(terminalFlux->getFormat())}, {"terminalBytes", fieldData.size()}};
}

nlohmann::ordered_json SSPM::writeGlobalReplayInputs(RenderContext* context, const std::filesystem::path& directory) const
{
    if (!mpGlobalReplayRecords || !mpGlobalReplayCount || mSettings.globalReplayInstance >= mpScene->getGeometryInstanceCount())
        throw std::runtime_error("Invalid Global replay receiver instance.");
    const auto count = context->readBuffer<uint32_t>(mpGlobalReplayCount.get()).at(0);
    if (count > kGlobalReplayCapacity) throw std::runtime_error("Global replay record capacity exceeded.");
    std::vector<uint8_t> records(size_t(count) * kGlobalReplayStride);
    if (!records.empty()) context->readBuffer(mpGlobalReplayRecords.get(), records.data(), 0, records.size());
    std::ofstream file(directory / "global-replay-deposits.bin", std::ios::binary);
    if (!records.empty()) file.write(reinterpret_cast<const char*>(records.data()), records.size());
    if (!file) throw std::runtime_error("Could not write the Global replay deposits.");
    return {{"instance", mSettings.globalReplayInstance}, {"records", count}, {"stride", kGlobalReplayStride}};
}

void SSPM::readbackStats(RenderContext* context)
{
    mGuideStats={{"enabled",mSettings.surfaceBoundary==7u}};
    if(mSettings.surfaceBoundary==7u)
    {
        mGuideStats["pilotRays"]=mGuidePilotCount;
        mGuideStats["mainRays"]=mStatistics.allocatedPhotons;
        mGuideStats["requestedTotalRays"]=mSettings.photonCount;
        mGuideStats["actualTotalRays"]=mStatistics.allocatedPhotons+mGuidePilotCount;
        mGuideStats["directionBinsPerLight"]=kNearGuideBins;
        mGuideStats["adaptiveMixture"]=mSettings.adaptiveGuide;
        mGuideStats["viewIndependentProposal"]=mSettings.causticFootprint;
        mGuideStats["guideMixtureWeight"]=nullptr; // 多灯时各自的比例在 lights 数组内。
        mGuideStats["scope"]="Independent current-frame pilot, no deposits; main photons divide by complete mixture PDF; no lighting history.";
        const auto histogram=context->readBuffer<uint32_t>(mpGuideHistogram.get());
        const auto cdf=context->readBuffer<float>(mpGuideCdf.get());
        mGuideStats["lights"]=nlohmann::ordered_json::array();
        for(uint32_t light=0;light<mGuideLightCount;++light)
        {
            uint32_t specularHits=0,directHits=0;
            const uint32_t base=light*2u*kNearGuideBins;
            for(uint32_t bin=0;bin<kNearGuideBins;++bin)
            {
                specularHits+=histogram.at(base+bin);
                directHits+=histogram.at(base+kNearGuideBins+bin);
            }
            const uint32_t offset=base+(specularHits?0u:kNearGuideBins);
            const uint32_t hits=specularHits?specularHits:directHits;
            const uint32_t cdfBase=light*kNearGuideStride;
            const float mixture=cdf.at(cdfBase+kNearGuideBins+1u);
            if(!std::isfinite(mixture) || mixture<0.f || mixture>.75f || (!hits && mixture!=0.f))
                throw std::runtime_error("Invalid near-field guiding mixture.");
            if(mGuideLightCount==1u) mGuideStats["guideMixtureWeight"]=mixture;
            uint32_t occupied=0;bool valid=true;
            uint64_t cdfFingerprint=14695981039346656037ull;
            // 验收回读中记录整份分布和混合比例，检查镜头运动是否改变光源采样。
            for(uint32_t entry=0;entry<kNearGuideStride;++entry)
            {
                uint32_t bits;
                std::memcpy(&bits,&cdf.at(cdfBase+entry),sizeof(bits));
                cdfFingerprint=(cdfFingerprint ^ bits)*1099511628211ull;
            }
            for(uint32_t bin=0;bin<kNearGuideBins;++bin)
            {
                occupied+=uint32_t(histogram.at(offset+bin)!=0u);
                const float a=cdf.at(cdfBase+bin),b=cdf.at(cdfBase+bin+1u);
                valid=valid && std::isfinite(a) && std::isfinite(b) && a>=0.f && b>=a && b<=1.f;
            }
            valid=valid && cdf.at(cdfBase)==0.f && cdf.at(cdfBase+kNearGuideBins)==(hits?1.f:0.f);
            if(!valid) throw std::runtime_error("Invalid near-field guiding CDF: light="+std::to_string(light)+
                ", hits="+std::to_string(hits)+", first="+std::to_string(cdf.at(cdfBase))+
                ", last="+std::to_string(cdf.at(cdfBase+kNearGuideBins)));
            mGuideStats["lights"].push_back({{"lightID",light},{"pilotHits",hits},{"occupiedBins",occupied},{"validCdf",valid},
                {"cdfFingerprint",std::to_string(cdfFingerprint)},
                {"specularPrefixHits",specularHits},{"directHits",directHits},{"guideMixtureWeight",mixture},{"model",specularHits?"specular prefix":"direct fallback"}});
        }
    }
    mBoundaryStats={{"mode",mSettings.surfaceBoundary},{"capacityPatches",mSettings.surfaceBoundary>=2u?boundaryCapacity(mSettings):0u},
        {"scope","Current-frame geometry-selected 8x8 receiver patches; real photon packets, no radiance history or image denoising."}};
    mBoundaryStats["projection"]=mSettings.surfaceBoundary>=3u?"six orthographic surface charts, sparse geometry only":"original pinhole";
    mBoundaryStats["matchedWorldBandwidth"]=mSettings.surfaceBoundary>=4u;
    mBoundaryStats["matchedWorldIndirectBandwidth"]=mSettings.surfaceBoundary==5u;
    mBoundaryStats["separableWorldGlobalDensity"]=mSettings.surfaceBoundary==4u || mSettings.surfaceBoundary>=6u;
    mBoundaryStats["nearFieldSurfaceSupport"]=mSettings.surfaceBoundary>=6u;
    mBoundaryStats["surfaceGlobal"] = mSettings.surfaceGlobal;
    mBoundaryStats["globalRefractedSupport"] = mSettings.globalRefractedSupport;
    mBoundaryStats["globalPageHalo"] = mSettings.globalPageHalo;
    mBoundaryStats["geometryValidatedGlobalSupport"] = mSettings.surfaceGlobal && mSettings.causticFootprint;
    mBoundaryStats["causticFootprint"] = mSettings.causticFootprint;
    mBoundaryStats["referenceAlignment"] = mSettings.referenceAlignment;
    mBoundaryStats["worldFootprint"] = mSettings.worldFootprint;
    if (mpBoundaryCacheCounters)
    {
        const auto counts = context->readBuffer<uint32_t>(mpBoundaryCacheCounters.get());
        mBoundaryStats["receiverGeometryCache"] = {{"reusedPages", counts.at(0)}, {"rebuiltPages", counts.at(1)},
            {"generation", mBoundaryCacheGeneration}};
    }
    const auto& traceDefines = mpGenerateProgram->getDefines();
    mBoundaryStats["photonInlineTrace"] = traceDefines.at("HRENDER_INLINE_PHOTON_TRACE") == "1";
    mBoundaryStats["photonReordering"] = traceDefines.at("HRENDER_PHOTON_SER") == "1";
    mBoundaryStats["planarGlobalNativeAtomic"] = traceDefines.at("HRENDER_PLANAR_GLOBAL_NATIVE_ATOMIC") == "1";
    if (mpPhotonPrefixHits)
    {
        mBoundaryStats["photonPrefixGeometry"] = {{"depth", mPhotonPrefixDepth}, {"storageBytes", mpPhotonPrefixHits->getSize()}};
        if (mSettings.profile)
        {
            const auto counts = context->readBuffer<uint32_t>(mpPhotonPrefixCounters.get());
            uint2 reused(0u), traced(0u);
            for (uint32_t shard = 0; shard < kPhotonPrefixCounterShards; ++shard)
                for (uint32_t depth = 0; depth < mPhotonPrefixDepth; ++depth)
                {
                    traced[depth] += counts[4u * shard + 2u * depth];
                    reused[depth] += counts[4u * shard + 2u * depth + 1u];
                }
            mBoundaryStats["photonPrefixGeometry"]["reused"] = {reused.x, reused.y};
            mBoundaryStats["photonPrefixGeometry"]["traced"] = {traced.x, traced.y};
        }
    }
    if (mpPhotonContinuationCount)
    {
        const auto requested = context->readBuffer<uint32_t>(mpPhotonContinuationCount.get()).at(0);
        const auto capacity = mpPhotonContinuations->getElementCount();
        mBoundaryStats["photonContinuation"] = {{"queued", std::min(requested, capacity)},
            {"continuedInPlace", requested > capacity ? requested - capacity : 0u}, {"capacity", capacity}};
    }
    if (mpPhotonPathCounts)
    {
        const auto counts = context->readBuffer<uint32_t>(mpPhotonPathCounts.get());
        const char* countNames[] = {"pilotSegments", "prefixSegments", "suffixSegments", "shadingHits",
            "directArrivals", "causticArrivals", "indirectArrivals", "tailCandidates", "retainedTails"};
        const char* fluxNames[] = {"directIncidentY", "causticIncidentY", "indirectIncidentY"};
        auto rows = nlohmann::ordered_json::array();
        for (uint32_t bounce = 0; bounce < mSettings.maxBounces; ++bounce)
        {
            nlohmann::ordered_json row = {{"bounce", bounce + 1u}};
            for (uint32_t event = 0; event < kPhotonPathStatValues; ++event)
            {
                const size_t start = (bounce * kPhotonPathStatValues + event) * kPhotonPathStatShards;
                if (event < std::size(countNames))
                {
                    uint64_t sum = 0;
                    for (uint32_t shard = 0; shard < kPhotonPathStatShards; ++shard) sum += counts.at(start + shard);
                    row[countNames[event]] = sum;
                }
                else
                {
                    double sum = 0.;
                    for (uint32_t shard = 0; shard < kPhotonPathStatShards; ++shard)
                    {
                        float value;
                        std::memcpy(&value, &counts.at(start + shard), sizeof(value));
                        sum += value;
                    }
                    row[fluxNames[event - std::size(countNames)]] = sum;
                }
            }
            rows.push_back(std::move(row));
        }
        mBoundaryStats["photonPathStats"] = std::move(rows);
    }
    if (mpBuildOpticalGeometry)
        mBoundaryStats["opticalGeometry"] = {{"triangles", mOpticalTriangleCount}, {"builds", mOpticalBuilds}};
    if (mpPlanarGlobalAtlas)
        mBoundaryStats["planarGlobal"] = mpPlanarGlobalAtlas->statistics(context);
    if (mpReplayTerminalCaustics && (mSettings.photonWorkMode & 256u))
    {
        const auto tiles = context->readBuffer<uint32_t>(mpBoundaryPrimaryTiles.get());
        uint32_t empty = 0u;
        for (size_t i = 7u; i < tiles.size(); i += 8u) empty += tiles[i] == 0u;
        mBoundaryStats["densityWork"] = {{"primaryTiles", tiles.size() / 8u}, {"emptyPrimaryTiles", empty}};
    }
    if(mpStructuredCaustics) mBoundaryStats["structuredCaustics"]=mpStructuredCaustics->statistics(context);
    if(mpFluxField) mBoundaryStats["fluxField"]=mpFluxField->statistics(context);
    if (mpCausticScanline) mBoundaryStats["causticScanline"] = mpCausticScanline->statistics(context);
    mBoundaryStats["beamReconstruction"] = mpCausticScanline ? mBoundaryStats["causticScanline"]["kernel"].get<std::string>() :
        !mSettings.causticFootprint ? "Disabled" : mSettings.worldFootprint ?
        "World-surface normalized optical kernel; perspective-correct rasterization; no screen-space axis cap or point/beam blend" : (mSettings.referenceAlignment&2u)!=0u ?
        "Single surface-normalized beam; geometry-only smooth flux split with point kernel" : "D beam followed by point density kernel";
    if (mSettings.causticFootprint)
    {
        mBoundaryStats["beamStorageBytes"]=mpBeamRecords->getSize()+mpBeamDrawArgs->getSize();
        const auto drawArgs=context->readBuffer<uint32_t>(mpBeamDrawArgs.get());
        mBoundaryStats["beamRecordsRequested"]=drawArgs.at(4);
        mBoundaryStats["beamRecordsDrawn"]=drawArgs.at(1);
        mBoundaryStats["beamRecordsOverflow"]=drawArgs.at(4)-drawArgs.at(1);
        if (mSettings.causticScanline >= 33u && mSettings.splitEstimate)
            mBoundaryStats["narrowScreenDepositsThisFrame"] = drawArgs.at(5) != 0u;
        if(mSettings.beamAggregation)
        {
            const auto counters=context->readBuffer<uint32_t>(mpAggregateArgs.get());
            mBoundaryStats["kernelAggregation"]={{"enabled",true},{"boundaryTiles",counters.at(4)},
                {"interiorTiles",counters.at(5)},{"visitedTiles",counters.at(6)},{"overflowFallback",counters.at(7)!=0u},
                {"tileSide",4u},{"boundaryCapacity",mSettings.beamAggregationLimit},{"allocatedBoundaryCapacity",kAggregateCapacity},
                {"extraBytes",mpAggregateTiles->getSize()+mpAggregateBoundary->getSize()+32u+
                    size_t(mpAggregateC0->getWidth())*mpAggregateC0->getHeight()*32u}};
        }
        if(mSettings.worldFootprint==2u && !mpCausticScanline)
        {
            const auto classes=context->readBuffer<uint32_t>(mpBeamClassArgs.get());
            const bool monochrome=classes.at(16)==0u;
            mBoundaryStats["exactMonochromeFlux"]={{"enabled",monochrome},
                {"scalarRecords",monochrome?drawArgs.at(1):0u},{"colorRecords",monochrome?0u:drawArgs.at(1)},
                {"fineDrawRecords",classes.at(17)},{"wideDrawRecords",classes.at(18)},
                {"extraBytes",mpBeamMonoFlux->getWidth()*size_t(mpBeamMonoFlux->getHeight())*4u+
                    mpBeamMonoCoarse->getWidth()*size_t(mpBeamMonoCoarse->getHeight())*4u+mpBeamClassArgs->getSize()+
                    mpBeamDrawIndices->getSize()+mpBeamProjection->getSize()+mpBeamReceiverBounds->getSize()}};
        }
        if(mSettings.worldFootprint && mSettings.statisticsMode==2u)
        {
            const auto raw=context->readBuffer<float>(mpBeamRecords.get());
            const auto vp=mpResources->getFrameState().viewProjection;
            const auto dim=mpResources->getScreenSize();
            std::array<uint32_t,6> counts={};
            std::array<double,6> areas={};
            uint32_t crossing=0;
            for(uint32_t i=0;i<drawArgs.at(1);++i)
            {
                const auto v=[&](uint32_t o){return float3(raw[i*16+o],raw[i*16+o+1],raw[i*16+o+2]);};
                const auto c=math::mul(vp,float4(v(0),1.f)),a=math::mul(vp,float4(v(3),0.f)),b=math::mul(vp,float4(v(6),0.f));
                if(c.w<=0.f) {++crossing;continue;}
                const float2 u=(a.xy()-c.xy()*(a.w/c.w))*(float2(dim)*.5f/c.w);
                const float2 w=(b.xy()-c.xy()*(b.w/c.w))*(float2(dim)*.5f/c.w);
                const double det=std::abs(u.x*w.y-u.y*w.x);
                const double tr=dot(u,u)+dot(w,w);
                const double big=std::sqrt(.5*(tr+std::sqrt(std::max(0.,tr*tr-4.*det*det))));
                const double small=det/std::max(1e-12,big);
                const uint32_t bin=small<1?0:small<2?1:small<4?2:small<8?3:small<16?4:5;
                ++counts[bin];areas[bin]+=3.141592653589793*det;
                if(c.w<std::abs(a.w)+std::abs(b.w)) ++crossing;
            }
            mBoundaryStats["projectedMinorBins"]=counts;
            mBoundaryStats["projectedEllipseAreaBins"]=areas;
            mBoundaryStats["nearPlaneCrossingBeams"]=crossing;
        }
        mBoundaryStats["beamVisibility"]="Footprint overlap with per-pixel surface validation, independent of center visibility";
    }
    if (mSettings.surfaceGlobal) mBoundaryStats["surfaceGlobalPageBytes"] = mpGlobalPageFluxArea->getSize();
    if(mSettings.surfaceBoundary>=6u)
    {
        mBoundaryStats["nearDirectionResolution"]=kBoundaryNearCubeSide;
        mBoundaryStats["minimumNearNarrowHalfCells"]=mSettings.surfaceBoundary==7u?0.f:1.f;
        mBoundaryStats["nearNarrowPolicy"]=mSettings.worldFootprint?"World-space minimum support on compatible primary receivers; screen-space point fallback only on record overflow":
            mSettings.causticFootprint?"Projected caustic beam on compatible primary receivers, subpixel deposition for narrow or unsupported arrivals":
            mSettings.surfaceBoundary==7u?"Caustic only: original screen kernel; all Global events use surface support":"world support control";
        mBoundaryStats["nearFieldCameraPolicy"] = mSettings.globalRefractedSupport
            ? "First diffuse hit and coherent transmitted terminals with matching primary receiver support"
            : "first diffuse camera hit only; refracted and reflected paths retain V2";
    }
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
        if(mSettings.adaptiveGuide)
        {
            mGuideStats["validReceiverSamples"]=allocator.at(5);
            mGuideStats["weightedNearDemand"]=double(allocator.at(6))/(255.*std::max(1u,allocator.at(5)));
        }
        if(mSettings.surfaceBoundary>=3u) mBoundaryStats["worldChartsActive"]=allocator.at(2)!=0u;
        mBoundaryStats["requestedPatches"]=allocator.at(0);mBoundaryStats["planeSlotCollisions"]=allocator.at(1);
        mBoundaryStats["affectedTerminalPixels"]=allocator.at(3);mBoundaryStats["capacityOverflow"]=allocator.at(4);
        // 仅保存最后验收报告时读取，不在正常帧内同步或据此改变算法。
        const auto cells=context->readBuffer<uint32_t>(mpBoundaryCells.get());
        uint32_t valid=0,nonzero=0;
        const uint32_t count=std::min(allocator.at(0),boundaryCapacity(mSettings))*64u;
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
    if (mSettings.causticFootprint)
    {
        mBoundaryStats["differentialArrivals"]=values[13];
        mBoundaryStats["integratedBeamArrivals"]=values[14];
        if(!mSettings.worldFootprint) mBoundaryStats["clampedBeamArrivals"]=values[15];
    }
    mStatistics.gpuCountersRead = true;
}

void SSPM::resetEpisodeState(bool clearTimings)
{
    if (clearTimings) mTimings = nlohmann::ordered_json::array();
    mExecutedFrames = 0;
    mStaticPhotonOrdinal = 0;
    mDiSeedOrdinal = 0;
    mDiWarmFrames = 0;
    mStaticStabilizeFrames = 0;
    mStatistics.frameSinceReset = 0;
    mDiHistoryValid = false;
    mGiHistoryValid = false;
    mStabilizeHistoryValid = false;
    mReflHistoryValid = false;
    mHasMeshDeformThisFrame = false;
    mPrevViewProjValid = false;
    mGuideHistoryValid = false;
    mPhotonPrefixReady = false;
    mQuotaFocusValid = false;
    mAnchoredTargetValid = false;
    mLatticeCamValid = false;
    mLightsDirty = true;
    refresh();
}

void SSPM::recordTimings()
{
    if (!mSettings.profile || mTimings.size() >= 10000) return;
    nlohmann::ordered_json row = {{"frame", mExecutedFrames}};
    const char* names[] = {"clearMs", "traceDepositMs", "resolveMs", "densityMs", "projectionMs", "composeMs", "receiverCoverageMs"};
    for (size_t i = 0; i < mTimers.size(); ++i)
        row[names[i]] = i < 3 && !mGeneratedThisFrame ? 0. : mTimers[i]->getElapsedTime();
    if (mSettings.gameMode && mSettings.decoupledDirect && mpDirectTimer)
    {
        row["directLightingMs"] = mpDirectTimer->getElapsedTime();
        row["diInitTempMs"] = mDiSubTimers[0]->getElapsedTime();
        row["diSpatialMs"]  = mDiSubTimers[1]->getElapsedTime();
        row["diFilterMs"]   = mDiSubTimers[2]->getElapsedTime();
    }
    if (mSettings.gameMode && mSettings.pureScreenGI && mpPureGiTimer)
    {
        row["pureScreenGiMs"] = mpPureGiTimer->getElapsedTime();
        row["giBinMipBakeMs"] = mGiSubTimers[0]->getElapsedTime();
        row["giSelectMs"]     = mGiSubTimers[1]->getElapsedTime();
        row["giTraceMs"]      = mGiSubTimers[2]->getElapsedTime();
        row["giAtrousMs"]     = mGiSubTimers[3]->getElapsedTime();
        row["giUpsampleMs"]   = mGiSubTimers[4]->getElapsedTime();
    }
    row["temporalMs"] = 0.0;
    if (mGeneratedThisFrame)
    {
        auto& stages = row["photonSubstages"];
        stages["receiverDemandMs"] = mpCountTailReceivers ? mPhotonTimers[0]->getElapsedTime() : 0.;
        stages["pilotTraceMs"] = mSettings.surfaceBoundary == 7u ? mPhotonTimers[1]->getElapsedTime() : 0.;
        stages["guideBuildMs"] = mSettings.surfaceBoundary == 7u ? mPhotonTimers[2]->getElapsedTime() : 0.;
        stages["mainTraceDepositMs"] = mPhotonTimers[3]->getElapsedTime();
        stages["continuationTraceDepositMs"] = mSettings.photonSplitDepth &&
            mSettings.maxBounces > mSettings.photonSplitDepth && mStatistics.allocatedPhotons ? mPhotonTimers[4]->getElapsedTime() : 0.;
    }
    if (mpCausticScanline) row["causticScanlineSubstages"] = mpCausticScanline->timings();
    else if(mSettings.worldFootprint)
    {
        const char* beamNames[]={"maskMs","fineMs","edgeMs","coarseMs"};
        for(size_t i=0;i<std::size(beamNames);++i) row["worldBeamSubstages"][beamNames[i]]=mBeamTimers[i]->getElapsedTime();
        if (mpReplayTerminalCaustics) row["worldBeamSubstages"]["terminalReplayMs"] = mBeamTimers[4]->getElapsedTime();
    }
    if(mpStructuredCaustics) row["structuredCausticsSubstages"]=mpStructuredCaustics->timings();
    if(mpFluxField) row["fluxFieldSubstages"]=mpFluxField->timings();
    mTimings.push_back(std::move(row));
}

void SSPM::renderUI(Gui::Widgets& widget)
{
    if (mSettings.gameMode)
    {
        if (mSettings.causticScanline)
            widget.text(mSettings.causticScanline == CausticScanline::kLinePyramidMode ? "SSPM / SS-LPM (scale-space line pyramid)" :
                mSettings.causticScanline == 40u ? "SSPM / real-time screen caustics" :
                mSettings.causticScanline == 41u || mSettings.causticScanline == 42u ? "SSPM / optical path fold" :
                mSettings.causticScanline == 43u ? "SSPM / paired optical probes" :
                mSettings.causticScanline >= 44u ? "SSPM / directional sharing study" :
                mSettings.causticScanline == 37u ? "SSPM / optical footprints (cached hits)" :
                mSettings.causticScanline >= 33u ? "SSPM / shared receiver irradiance" :
                mSettings.causticScanline >= 28u ? "SSPM / directional optical spans" :
                        mSettings.causticScanline == 27u ? "SSPM / conservative tent reconstruction" :
                        mSettings.causticScanline == 26u ? "SSPM / residual impact pyramid" :
                        mSettings.causticScanline == 25u ? "SSPM / visible impact pyramid" :
                mSettings.causticScanline >= 19u ? "SSPM / complementary impact density" :
                mSettings.causticScanline == 18u ? "SSPM / visible impacts" :
                mSettings.causticScanline == 1u ? "SSPM / same-kernel pixel caustics" :
                mSettings.causticScanline >= 11u ? "SSPM / density-adaptive screen caustics" :
                mSettings.causticScanline >= 9u ? "SSPM / multiresolution screen caustics" :
                mSettings.causticScanline == 8u ? "SSPM / tiled caustic gather" :
                mSettings.causticScanline >= 6u ? "SSPM / screen footprint groups" :
                mSettings.causticScanline == 5u ? "SSPM / joined receiver runs" : "SSPM / scanline caustics");
        else if (mSettings.fluxFieldMode == SurfaceFluxField::kRgbTerminalMode)
            widget.text("SSPM / RGB caustic field (experimental)");
        else if (mSettings.photonWorkMode & 1024u)
            widget.text("SSPM O" + std::to_string(mSettings.fluxField) + " / planar Global");
        else widget.text(mSettings.fluxField ? (mSettings.fluxField == 1024u ? "SSPM J1024 / finer surface field" : "SSPM J512 / surface flux field") : mSettings.structuredCaustics ? "SSPM I / source mesh (experimental)" : mSettings.beamAggregation ? "SSPM H / interior aggregation (experimental)" : mSettings.worldFootprint==3u ? "Capacity control / no G acceleration" : mSettings.worldFootprint==2u ? "SSPM G / full-capacity caustics" : mSettings.worldFootprint ? "SSPM F / world caustics" : mSettings.referenceAlignment == 3u ? "SSPM E / reference alignment" :
            mSettings.referenceAlignment ? "SSPM E / diagnostic variant" :
            mSettings.causticFootprint ? "SSPM D / caustic footprint" :
            mSettings.surfaceGlobal ? "SSPM C / surface Global" :
            mSettings.adaptiveGuide ? "SSPM B / adaptive photon guiding" :
            mSettings.consistentTransport ? "SSPM Transport A / fixed guiding" :
            mSettings.surfaceBoundary == 7u ? "SSPM V3 / current-frame photon guiding" :
            mSettings.surfaceBoundary == 4u ? "SSPM V2 / comparison" : "SSPM / historical configuration");
    }
    auto settings = mSettings;
    bool changed = widget.checkbox("Global photons", settings.enableGlobal);
    changed |= widget.checkbox("Caustic photons", settings.enableCaustic);
    changed |= widget.var("Photon count", settings.photonCount, 1u, 16000000u, 10000u);
    changed |= widget.var("Max bounces", settings.maxBounces, 1u, 64u);
    if (!settings.gameMode)
    {
        changed |= widget.checkbox("Regenerate every frame", settings.regenerateEveryFrame);
        changed |= widget.checkbox("Bilateral filter", settings.useBilateralFilter);
        if (widget.button("Regenerate photons")) refresh();
    }
    else
    {
        if (settings.pureScreenGI)
        {
            widget.text("Pure Screen + Tangent-Sheet Photon GI (Unified N<=5 Stabilizer)");
            bool singleFrame = !settings.temporalReuse;
            if (widget.checkbox("Single-Frame Ablation (Disable Short-Window Stabilizer)", singleFrame))
            {
                settings.temporalReuse = !singleFrame;
                changed = true;
            }
            if (settings.decoupledDirect)
                changed |= widget.var("Direct RIS Candidates (M)", settings.directRisCandidates, 1u, 32u, 1u);
        }
        else
        {
            widget.text("Fresh photons; NRD / lighting history off");
        }
        if (settings.globalComponent != 0u)
            widget.text(settings.globalComponent == 1u ? "Global diagnostic: first bounce only" : "Global diagnostic: indirect only");

        // 历史采样和接收面实验由独立入口复现，主面板不再拼接单个实验开关。
        if (auto diagnostics = widget.group("Photon diagnostics"))
        {
            const Gui::DropdownList components = {{0, "All Global"}, {1, "First bounce only"}, {2, "Indirect only"}};
            changed |= diagnostics.dropdown("Global component", components, settings.globalComponent);
            if ((settings.photonWorkMode & 1024u) == 0u)
            {
                const Gui::DropdownList counters = {{0, "Off"}, {1, "Basic counters"}, {2, "Wave counters"}};
                changed |= diagnostics.dropdown("GPU counters", counters, settings.statisticsMode);
                changed |= diagnostics.checkbox("Path diagnostics (slow)", settings.photonDiagnostics);
            }
        }
    }
    if (changed) setSettings(settings);
}
} // namespace hrender
