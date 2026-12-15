#include "CausticScanline.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>

using namespace Falcor;

namespace hrender
{
namespace
{
constexpr char kShader[] = "HRender/Shaders/SSPM/CausticScanline.slang";
constexpr uint32_t kBeamStride = 64u;
constexpr uint32_t kReceiverStride = 24u;
constexpr uint32_t kCoefficientStride = 36u;
constexpr uint32_t kStatsStride = 7u;
constexpr uint32_t kTileWidth = 32u;
constexpr uint32_t kBandTiles = 16u;
}

CausticScanline::CausticScanline(const ResourceManager::SharedPtr& resources, uint32_t mode, uint32_t statisticsMode)
    : mpResources(resources), mMode(mode), mDiagnostics(statisticsMode != 0u),
      mFragmentMap(statisticsMode == 2u && (mode == 19u || mode == 34u || mode >= 40u))
{
    const auto device = resources->getDevice();
    const bool linePyramid = mode == kLinePyramidMode;
    const bool grouped = mode == 6u || mode == 7u;
    const bool tiled = mode == 8u;
    const bool bands = mode >= 9u && !linePyramid;
    const bool directional = mode >= 44u && !linePyramid;
    const bool impactDensity = mode >= 11u && mode != 47u && !linePyramid;
    const bool pyramid = mode >= 25u && mode <= 27u;
    if (mode == 33u || mode == 36u || mode == 38u) mFieldPitch = 4u;
    else if (mode == 34u || mode == 35u || mode == 39u || mode == 40u || mode == 43u) mFieldPitch = 8u;
    mSpanDirections = mode == 28u ? 1u : mode == 30u ? 4u : mode == 29u || mode == 31u || mode == 32u ? 2u : 0u;
    const bool ranges = mode >= 2u && mode <= 5u, computeRows = ranges && mode >= 3u, joinRuns = mode == 5u;
#if FALCOR_NVAPI_AVAILABLE
    mNativeAtomic = mode >= 4u && !tiled && (!bands || mode >= 11u) && device->getType() == Device::Type::D3D12 &&
        device->getInfo().adapterName.find("NVIDIA") != std::string::npos;
#endif
    DefineList defines;
    defines.add("HRENDER_WORLD_FOOTPRINT", "2");
    defines.add("SCANLINE_RANGES", ranges ? "1" : "0");
    defines.add("SCREEN_GROUPS", grouped ? "1" : "0");
    defines.add("SCREEN_TILED", tiled ? "1" : "0");
    defines.add("SCREEN_BANDS", bands ? "1" : "0");
    defines.add("SCREEN_DENSE_HITS", impactDensity ? "1" : "0");
    defines.add("SCREEN_FILTERED_BANDS", mode >= 12u && !directional ? "1" : "0");
    defines.add("DIRECTIONAL_SHARING", directional ? std::to_string(mode) : "0");
    defines.add("SCREEN_CACHED_PROJECTION", mode == 13u ? "1" : "0");
    defines.add("SCREEN_DISK_CLIP", mode == 16u ? "1" : "0");
    defines.add("SCREEN_VISIBLE_CELLS", mode == 17u ? "1" : "0");
    defines.add("SCREEN_RECEIVER_HITS", mode >= 18u && impactDensity ? "1" : "0");
    defines.add("SCREEN_HITS_ONLY", mode == 18u ? "1" : "0");
    defines.add("SCREEN_PATH_FOLDS", mode >= 19u && impactDensity ? "1" : "0");
    defines.add("SCREEN_AREA_GRID", mode == 20u || mode == 23u || mode == 24u ? "1" : mode == 21u ? "2" : "0");
    defines.add("SCREEN_SAMPLE_LEVEL", mode == 22u || mode == 23u ? "1" : "0");
    defines.add("SCREEN_CACHE_HIT_PIXEL", (mode >= 22u && mode <= 27u) || mFieldPitch || mode == 37u ? "1" : "0");
    defines.add("RECEIVER_FIELD_PITCH", std::to_string(mFieldPitch));
    defines.add("RECEIVER_FIELD_PROJECTED_SUPPORT", mode == 36u ? "1" : mode == 38u || mode == 39u ? "2" : "0");
    defines.add("RECEIVER_FIELD_MIN_SUPPORT", mode == 34u || mode == 40u ? "8.0" : "2.0");
    defines.add("RECEIVER_FIELD_ACTIVE_TILES", mode == 40u || mode == 43u ? "1" : "0");
    defines.add("RECEIVER_FIELD_PROBES", mode == 43u ? "1" : "0");
    defines.add("BAND_FRAGMENT_MAP", mFragmentMap ? "1" : "0");
    defines.add("OPTICAL_CAPTURE_FOLD", mode == 41u ? "1" : mode == 42u ? "2" : "0");
    defines.add("SCREEN_LOCAL_GRID", mode == 24u ? "1" : "0");
    defines.add("SCREEN_IMPACT_PYRAMID", pyramid ? "1" : "0");
    defines.add("SCREEN_LINE_PYRAMID", linePyramid ? "1" : "0");
    defines.add("SCREEN_RESIDUAL_PYRAMID", mode == 26u || mode == 27u ? "1" : "0");
    defines.add("SCREEN_TENT_PYRAMID", mode == 27u ? "1" : "0");
    defines.add("SCREEN_SPAN_DIRECTIONS", std::to_string(mSpanDirections));
    defines.add("SPAN_MIN_CHORD", mode == 31u ? "32" : mode == 32u ? "96" : "0");
    defines.add("SHARED_LINE_SAMPLES", mode == 14u ? "4" : mode == 15u ? "8" : "0");
    defines.add("BAND_SAMPLES", mode == 9u ? "3.0" : "1.5");
    defines.add("SCREEN_GROUP_FINE", mode == 6u ? "1" : "0");
    defines.add("SCANLINE_COMPUTE", computeRows ? "1" : "0");
    defines.add("SCANLINE_JOIN", joinRuns ? "1" : "0");
    defines.add("SCANLINE_BAND_TILES", std::to_string(kBandTiles));
    defines.add("SCANLINE_NATIVE", "0");
    defines.add("SCANLINE_STATS", mDiagnostics ? "1" : "0");
    auto compute = [&](const char* entry, bool nativeAtomic = false)
    {
        ProgramDesc desc;
        desc.addShaderLibrary(kShader).csEntry(entry).setShaderModel(ShaderModel::SM6_6);
        auto flags = defines;
        if (nativeAtomic) flags.add("SCANLINE_NATIVE", "1");
        return ComputePass::create(device, desc, flags);
    };
    if (linePyramid)
    {
        mpPrepareDispatch = compute("prepareSslpmDispatch");
        mpInitSslpmLeaves = compute("initSslpmLeaves");
        mpBuildSslpmCoarse = compute("buildSslpmCoarseMeta");
        mpMarkSslpmHomog = compute("markSslpmHomogQuads");
        mpClearSslpmSheets = compute("clearSslpmSheets");
        mpClearSslpmDirtyRgb = compute("clearSslpmDirtyRgb");
        mpClearSslpmDirtySheets = compute("clearSslpmDirtySheets");
        mpDiscoverSslpmSheets = compute("discoverSslpmSheets");
        mpFinalizeSslpmSheets = compute("finalizeSslpmSheets");
        mpMarkSslpmSheetBlocks = compute("markSslpmSheetBlocks");
        mpCountSslpmPilot = compute("countSslpmPilotHits", mNativeAtomic);
        mpSmoothSslpmPilot = compute("smoothSslpmPilot");
        mpSmoothSslpmSheetPilot = compute("smoothSslpmSheetPilot");
        mpScatterSslpmBeams = compute("scatterSslpmBeams", mNativeAtomic);
        mpSmoothSslpmCoarse = compute("smoothSslpmCoarseLevel");
        mpSmoothSslpmSheets = compute("smoothSslpmSheetCoarse");
        mpResolveSslpm = compute("resolveSslpm");
        mpDispatchArgs = resources->createBuffer(192u,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess | ResourceBindFlags::IndirectArg);
        mpSslpmAuxArgs = resources->createBuffer(128u,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess | ResourceBindFlags::IndirectArg);
        mpSslpmDummyFloat4 = device->createTexture2D(1u, 1u, ResourceFormat::RGBA32Float, 1, 1, nullptr,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        mpSslpmDummyUint2 = device->createTexture2D(1u, 1u, ResourceFormat::RG32Uint, 1, 1, nullptr,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        if (mDiagnostics) mpImpactCounters = resources->createBuffer(16u);
        Sampler::Desc sDesc;
        sDesc.setFilterMode(TextureFilteringMode::Linear, TextureFilteringMode::Linear, TextureFilteringMode::Point);
        sDesc.setAddressingMode(TextureAddressingMode::Clamp, TextureAddressingMode::Clamp, TextureAddressingMode::Clamp);
        mpBandSampler = device->createSampler(sDesc);
        for (auto& timer : mTimers) timer = GpuTimer::create(device);
        return;
    }
    if (pyramid)
    {
        mpPrepareDispatch = compute("prepareImpacts");
        mpInitImpactCells = compute("initImpactCells");
        mpBinImpacts = compute("binImpacts", mNativeAtomic);
        mpMergeImpactCells = compute("mergeImpactCells");
        mpResolveImpactCells = compute("resolveImpactCells");
        mpDispatchArgs = resources->createBuffer(12u,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess | ResourceBindFlags::IndirectArg);
        if (mDiagnostics) mpImpactCounters = resources->createBuffer(28u);
        for (auto& timer : mTimers) timer = GpuTimer::create(device);
        return;
    }
    mpBuildReceivers = compute("buildReceivers");
    if (ranges) mpResolve = compute(joinRuns ? "resolveJoinedRows" : "resolveRows");
    if (joinRuns) mpJoinRuns = compute("joinReceiverRuns");
    if (computeRows || grouped || tiled || bands)
    {
        mpPrepareDispatch = compute(bands ? "prepareBandDispatch" : computeRows ? "prepareRowDispatch" : "prepareGroups");
        mpDispatchArgs = resources->createBuffer(12u * (1u + mSpanDirections),
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess | ResourceBindFlags::IndirectArg);
    }
    if (computeRows) mpScatter = compute("scatterRows", mNativeAtomic);
    if (grouped || tiled)
    {
        mpClassifyGroups = compute(tiled ? "countTilePhotons" : "classifyGroups");
        if (grouped) mpCombineGroups = compute("combineGroups", mNativeAtomic);
        mpGroupDrawArgs = resources->createBuffer(32u,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess | ResourceBindFlags::IndirectArg);
    }
    if (tiled)
    {
        mpAllocateTiles = compute("allocateTileLists");
        mpFillTiles = compute("fillTileLists");
        mpGatherTiles = compute("gatherTiles");
    }

    BlendState::Desc blend;
    blend.setRtBlend(0, true).setRtParams(0, BlendState::BlendOp::Add, BlendState::BlendOp::Add,
        BlendState::BlendFunc::One, BlendState::BlendFunc::One, BlendState::BlendFunc::Zero, BlendState::BlendFunc::One);
    blend.setRenderTargetWriteMask(0, true, true, true, false);
    auto raster = [&](const char* vs, const char* ps)
    {
        ProgramDesc desc;
        desc.addShaderLibrary(kShader).vsEntry(vs).psEntry(ps).setShaderModel(ShaderModel::SM6_6);
        auto pass = RasterPass::create(device, desc, defines);
        auto state = pass->getState();
        state->setVao(Vao::create(Vao::Topology::TriangleStrip, VertexLayout::create()));
        state->setRasterizerState(RasterizerState::create(RasterizerState::Desc().setCullMode(RasterizerState::CullMode::None)));
        state->setDepthStencilState(DepthStencilState::create(DepthStencilState::Desc().setDepthEnabled(false).setDepthWriteMask(false)));
        state->setBlendState(BlendState::create(blend));
        return pass;
    };
    mpRaster = raster(bands ? "vsBandFull" : "vsMain", bands ? "psBandFull" : "psMain");
    if (bands)
    {
        mpBandRaster = raster("vsBandAtlas", "psBandAtlas");
        if (mode == 14u || mode == 15u) mpSharedRaster = raster("vsSharedLine", "psSharedLine");
        if (mode == 17u)
        {
            mpBuildCellMasks = compute("buildCellMasks");
            mpAccumulateCells = compute("accumulateVisibleCells", mNativeAtomic);
        }
        mpIdentifyReceivers = compute("identifyBandReceivers");
        mpSelectPlanes = compute("selectBandPlanes");
        if (mSpanDirections)
        {
            mpPrepareSpanCharts = compute("prepareSpanCharts");
            mpScatterSpans = compute("scatterOpticalSpans", mNativeAtomic);
            mpScheduleRows = compute("scheduleSpanRows");
            mpFinishSpanSchedule = compute("finishSpanSchedule");
            mpScanSpans = compute("scanOpticalRows");
            mpSpanPlaneKeys = resources->createStructuredBuffer(4u, 16u);
            mpSpanControl = resources->createBuffer(36u);
            for (auto& timer : mSpanTimers) timer = GpuTimer::create(device);
        }
        mpClassifyBands = compute("classifyBands", mNativeAtomic);
        mpFinishBands = compute("finishBandDraws");
        mpResolveBands = compute("resolveBands");
        if (impactDensity && mode != 18u) mpCountHits = compute("countFilmHits", mNativeAtomic);
        if (mode == 24u) mpPoolPilot = compute("poolPilot");
        if (mFieldPitch)
        {
            mpPoolField = compute("poolFieldSupport");
            mpSplitField = compute("splitFieldFlux");
            mpGatherField = compute("gatherFieldNodes");
            if (mode == 40u || mode == 43u) mpMarkFieldTiles = compute("markFieldTiles");
            if (mode == 43u)
            {
                mpFieldProbe = raster("vsReceiverProbe", "psReceiverProbe");
                auto pairedBlend = blend;
                pairedBlend.setIndependentBlend(true).setRtBlend(1, true).setRtParams(1,
                    BlendState::BlendOp::Add, BlendState::BlendOp::Add, BlendState::BlendFunc::One,
                    BlendState::BlendFunc::One, BlendState::BlendFunc::Zero, BlendState::BlendFunc::One);
                pairedBlend.setRenderTargetWriteMask(1, true, true, true, false);
                mpFieldProbe->getState()->setBlendState(BlendState::create(pairedBlend));
                mpFieldProbeFbo = Fbo::create(device);
            }
        }
        mpPlaneVotes = resources->createStructuredBuffer(8u, 256u);
        mpPlaneTable = resources->createStructuredBuffer(8u, 256u);
        mpPlaneBounds = resources->createStructuredBuffer(16u, 4096u);
        mpGroupDrawArgs = resources->createBuffer(mpSharedRaster ? 112u : 80u, ResourceBindFlags::ShaderResource |
            ResourceBindFlags::UnorderedAccess | ResourceBindFlags::IndirectArg);
        Sampler::Desc desc;
        desc.setFilterMode(TextureFilteringMode::Linear, TextureFilteringMode::Linear, TextureFilteringMode::Point);
        mpBandSampler = device->createSampler(desc);
    }
    mpFbo = Fbo::create(device);
    for (auto& timer : mTimers) timer = GpuTimer::create(device);
}

void CausticScanline::bindFrame(const ShaderVar& root) const
{
    const auto scene = mpResources->getScene();
    const auto bounds = scene->getSceneBounds();
    const auto extent = bounds.extent();
    const auto& camera = scene->getCamera()->getData();
    auto frame = root.findMember("ScanFrame");
    const auto set = [&](const char* name, const auto& value) { if (frame.isValid() && frame.hasMember(name)) frame[name] = value; };
    set("screenDim", mDimensions);
    set("planeCellScale", 1.f / (2e-5f * std::max({extent.x, extent.y, extent.z, .05f})));
    set("sceneCenter", bounds.center());
    set("viewProj", camera.viewProjMatNoJitter);
    set("cameraPosition", camera.posW);
    set("cameraU", camera.cameraU);
    set("cameraV", camera.cameraV);
    set("cameraW", camera.cameraW);
    if (mFieldPitch && root.hasMember("FieldLayout"))
        root["FieldLayout"]["fieldDim"] = (mDimensions + uint2(mFieldPitch - 1u)) / mFieldPitch;
    if (root.hasMember("BandLayout"))
    {
        auto layout = root["BandLayout"];
        if (layout.hasMember("pageDim")) layout["pageDim"] = mPageSize;
        if (layout.hasMember("atlasDim")) layout["atlasDim"] = mAtlasSize;
        if (layout.hasMember("atlasColumns")) layout["atlasColumns"] = mAtlasColumns;
        if (layout.hasMember("planeCapacity")) layout["planeCapacity"] = mPlaneCapacity;
        if (layout.hasMember("beamCapacity")) layout["beamCapacity"] = mBeamCapacity;
        if (layout.hasMember("cachedBeamScale")) layout["cachedBeamScale"] = mBeamScale;
        if (layout.hasMember("spanCapacity")) layout["spanCapacity"] = mSpanCapacity;
        if (layout.hasMember("spanRowCapacity")) layout["spanRowCapacity"] = mSpanRowCapacity;
    }
}

void CausticScanline::allocateBands(uint32_t capacity)
{
    const auto device = mpResources->getDevice();
    if (!mpReceiverSlots || mpReceiverSlots->getWidth() != mDimensions.x || mpReceiverSlots->getHeight() != mDimensions.y)
    {
        // Two columns per film page: stride two on the left, all coarser grids on the right.
        auto nodes = [&](uint32_t stride) { return (mDimensions + uint2(stride - 1u)) / stride + uint2(1u); };
        const auto first = nodes(2u);
        uint32_t stackedHeight = 0;
        for (uint32_t stride = 4; stride <= 64; stride *= 2) stackedHeight += nodes(stride).y;
        mPageSize = {first.x + nodes(4u).x, std::max(first.y, stackedHeight)};
        if (mMode >= 44u)
            mPageSize = {nodes(4u).x + nodes(4u).y, std::max(mDimensions.x, mDimensions.y)};
        // Limit working storage at large resolutions. Additional surfaces always use the exact full-resolution draw.
        const uint32_t pages = std::clamp(uint32_t((16ull << 20) / (uint64_t(mPageSize.x) * mPageSize.y)), 1u, 16u);
        mAtlasColumns = std::min({4u, pages, 16384u / mPageSize.x});
        const uint32_t rows = std::min(std::max(1u, pages / mAtlasColumns), 16384u / mPageSize.y);
        mPlaneCapacity = rows * mAtlasColumns;
        mAtlasSize = mPageSize * uint2(mAtlasColumns, rows);
        auto atlasFlags = ResourceBindFlags::RenderTarget | ResourceBindFlags::ShaderResource;
        if (mSpanDirections) atlasFlags |= ResourceBindFlags::UnorderedAccess;
        mpBandAtlas = device->createTexture2D(mAtlasSize.x, mAtlasSize.y, ResourceFormat::RGBA32Float, 1, 1, nullptr,
            atlasFlags);
        mpMonoAtlas = device->createTexture2D(mAtlasSize.x, mAtlasSize.y, ResourceFormat::R32Float, 1, 1, nullptr,
            atlasFlags);
        mpMonoFull = device->createTexture2D(mDimensions.x, mDimensions.y, ResourceFormat::R32Float, 1, 1, nullptr,
            ResourceBindFlags::RenderTarget | ResourceBindFlags::ShaderResource);
        mpReceiverSlots = device->createTexture2D(mDimensions.x, mDimensions.y, ResourceFormat::R32Uint, 1, 1, nullptr,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        if (mSpanDirections)
        {
            const uint32_t chartCount = 7u * mPlaneCapacity;
            mSpanCapacity = uint32_t(std::min<uint64_t>(4u << 20u, 2ull * mDimensions.x * mDimensions.y));
            mSpanRowCapacity = mPlaneCapacity * (mDimensions.x + mDimensions.y);
            for (uint32_t level = 1; level <= 6; ++level)
            {
                const auto extent = nodes(1u << level);
                mSpanRowCapacity += mPlaneCapacity * (extent.x + extent.y);
            }
            mpSpanCharts = mpResources->createStructuredBuffer(36u, chartCount);
            mpSpanRowBounds = mpResources->createStructuredBuffer(8u, mSpanRowCapacity * mSpanDirections);
            mpSpanRows = mpResources->createStructuredBuffer(16u, mSpanRowCapacity * mSpanDirections);
            mpSpanCoefficients = mpResources->createBuffer(size_t(mSpanCapacity) * 40u * mSpanDirections);
            mResetSpanCoefficients = true;
        }
        if (mpAccumulateCells)
        {
            const uint2 fine = (mDimensions + uint2(7u)) / 8u, root = (mDimensions + uint2(31u)) / 32u;
            const uint32_t cells = fine.x * fine.y + root.x * root.y;
            mpCellMasks = mpResources->createStructuredBuffer(4u, cells);
            mpCellFlux = mpResources->createBuffer(72ull * cells + 12ull * mDimensions.x * mDimensions.y);
        }
        if (mMode >= 11u && mMode != 47u)
        {
            const uint2 cells = (mDimensions + uint2(3u)) / 4u;
            if (mpCountHits)
                mpHitMoments = mpResources->createBuffer(mMode >= 19u ? size_t(mDimensions.x)*mDimensions.y*(mFieldPitch ? 32u : 16u) :
                                                         size_t(cells.x)*cells.y*12u);
            mpHitFlux = mpResources->createBuffer(size_t(mDimensions.x) * mDimensions.y * 12u);
        }
        if (mpPoolPilot)
        {
            const uint2 extent = (mDimensions+uint2(7u))/8u;
            mpPilotTrust = device->createTexture2D(extent.x,extent.y,ResourceFormat::RG32Float,1,1,nullptr,
                ResourceBindFlags::UnorderedAccess | ResourceBindFlags::ShaderResource);
        }
        if (mFieldPitch)
        {
            const uint2 extent = (mDimensions + uint2(mFieldPitch - 1u)) / mFieldPitch;
            const auto flags = ResourceBindFlags::UnorderedAccess | ResourceBindFlags::ShaderResource;
            auto texture = [&](uint2 size, ResourceFormat format) {
                return device->createTexture2D(size.x, size.y, format, 1, 1, nullptr, flags);
            };
            mpFieldSupport = texture(extent, ResourceFormat::RGBA32Float);
            mpFieldNodes = texture(extent, ResourceFormat::RGBA32Float);
            mpFieldPixels = texture(mDimensions, ResourceFormat::RGBA32Float);
            mpFieldWeights = texture(mDimensions, ResourceFormat::R32Uint);
            if (mpMarkFieldTiles) mpFieldTiles = texture(extent, ResourceFormat::R32Uint);
            if (mpFieldProbe)
                for (uint32_t fold = 0; fold < 2u; ++fold)
                {
                    mpFieldProbeFlux[fold] = device->createTexture2D(2u*extent.x, 2u*extent.y, ResourceFormat::RGBA32Float,
                        1, 1, nullptr, ResourceBindFlags::RenderTarget | ResourceBindFlags::ShaderResource);
                    mpFieldProbeFbo->attachColorTarget(mpFieldProbeFlux[fold], fold);
                }
        }
    }
    if (!mpBandOrder || capacity != mBeamCapacity)
    {
        mBeamCapacity = capacity;
        mpBandOrder = mpResources->createStructuredBuffer(8u, 3u * capacity);
        if ((mMode >= 22u && mMode <= 24u) || mFieldPitch || mMode == 37u) mpImpactPixels = mpResources->createStructuredBuffer(4u, capacity);
        if (mpSharedRaster) mpSharedBeams = mpResources->createStructuredBuffer(44u, capacity);
    }
}

void CausticScanline::renderBands(RenderContext* context, const ref<Texture>& flux, bool profile)
{
    // Plane selection reads the representatives only after every visible receiver was written.
    context->uavBarrier(mpPlaneVotes.get());
    context->uavBarrier(mpPlaneBounds.get());
    auto select = mpSelectPlanes->getRootVar();
    bindFrame(select);
    select["planeVotes"] = mpPlaneVotes;
    select["planeTable"] = mpPlaneTable;
    if (mSpanDirections) select["spanPlaneKeys"] = mpSpanPlaneKeys;
    mpSelectPlanes->execute(context, uint3(256, 1, 1));
    context->uavBarrier(mpPlaneTable.get());
    if (mSpanDirections)
    {
        context->uavBarrier(mpSpanPlaneKeys.get());
        auto charts = mpPrepareSpanCharts->getRootVar();
        bindFrame(charts);
        charts["spanPlaneKeys"] = mpSpanPlaneKeys;
        charts["planeTable"] = mpPlaneTable;
        charts["planeBounds"] = mpPlaneBounds;
        charts["receivers"] = mpReceivers;
        charts["spanCharts"] = mpSpanCharts;
        charts["spanControl"] = mpSpanControl;
        mpPrepareSpanCharts->execute(context, uint3(1));
        context->uavBarrier(mpSpanCharts.get());
        context->uavBarrier(mpSpanControl.get());
    }
    auto identify = mpIdentifyReceivers->getRootVar();
    bindFrame(identify);
    identify["planeTable"] = mpPlaneTable;
    identify["receivers"] = mpReceivers;
    identify["outSlots"] = mpReceiverSlots;
    mpIdentifyReceivers->execute(context, uint3(mDimensions, 1));
    context->uavBarrier(mpReceiverSlots.get());
    if (mpBuildCellMasks)
    {
        auto mask = mpBuildCellMasks->getRootVar();
        bindFrame(mask);
        mask["receiverSlots"] = mpReceiverSlots;
        mask["cellMasks"] = mpCellMasks;
        mpBuildCellMasks->execute(context, uint3(mDimensions, 1));
        context->uavBarrier(mpCellMasks.get());
    }
    if (profile) { mTimers[1]->end(); mTimers[4]->begin(); }
    auto prep = mpPrepareDispatch->getRootVar();
    prep["bandInputArgs"] = mpDrawArgs;
    prep["bandDrawArgs"] = mpGroupDrawArgs;
    prep["bandDispatchArgs"] = mpDispatchArgs;
    mpPrepareDispatch->execute(context, uint3(1));
    context->uavBarrier(mpGroupDrawArgs.get());
    context->uavBarrier(mpDispatchArgs.get());
    if (mpCountHits)
    {
        auto count = mpCountHits->getRootVar();
        bindFrame(count);
        count["beams"] = mpBeams;
        if (mpFilmBeams) count["filmBeams"] = mpFilmBeams;
        count["bandInputArgs"] = mpDrawArgs;
        count["planeTable"] = mpPlaneTable;
        count["receivers"] = mpReceivers;
        count["receiverSlots"] = mpReceiverSlots;
        if (mpPathFolds)
        {
            count["pathFolds"] = mpPathFolds;
            count["receiverPosition"] = mpResources->getTexture("gDiffuseDepth");
            if (mpImpactPixels) count["impactPixels"] = mpImpactPixels;
        }
        count["hitMoments"] = mpHitMoments;
        mpCountHits->executeIndirect(context, mpDispatchArgs.get());
        context->uavBarrier(mpHitMoments.get());
        if (mpImpactPixels) context->uavBarrier(mpImpactPixels.get());
    }
    if (mpPoolPilot)
    {
        auto pool = mpPoolPilot->getRootVar();
        bindFrame(pool);
        pool["hitMoments"] = mpHitMoments;
        pool["receivers"] = mpReceivers;
        pool["outPilotTrust"] = mpPilotTrust;
        mpPoolPilot->execute(context,uint3(mDimensions,1));
        context->uavBarrier(mpPilotTrust.get());
    }
    if (mFieldPitch)
    {
        const uint2 grid = (mDimensions + uint2(mFieldPitch - 1u)) / mFieldPitch;
        auto pool = mpPoolField->getRootVar();
        if (mpFieldProbe)
        {
            for (const auto& target : mpFieldProbeFlux) context->clearRtv(target->getRTV().get(), float4(0.f));
            auto probes = mpFieldProbe->getRootVar();
            bindFrame(probes);
            probes["beams"] = mpBeams;
            probes["pathFolds"] = mpPathFolds;
            probes["receiverSlots"] = mpReceiverSlots;
            probes["planeTable"] = mpPlaneTable;
            probes["receivers"] = mpReceivers;
            mpFieldProbe->getState()->setFbo(mpFieldProbeFbo);
            context->drawIndirect(mpFieldProbe->getState().get(), mpFieldProbe->getVars().get(), 1, mpDrawArgs.get(), 0u, nullptr, 0);
            pool["probeFluxA"] = mpFieldProbeFlux[0];
            pool["probeFluxB"] = mpFieldProbeFlux[1];
            pool["receiverPosition"] = mpResources->getTexture("gDiffuseDepth");
        }
        bindFrame(pool);
        pool["hitMoments"] = mpHitMoments;
        pool["receiverSlots"] = mpReceiverSlots;
        if (mMode == 36u || mMode == 38u || mMode == 39u || mpFieldProbe) pool["receivers"] = mpReceivers;
        pool["outFieldSupport"] = mpFieldSupport;
        mpPoolField->execute(context, uint3(grid * 8u, 1u));
        context->uavBarrier(mpFieldSupport.get());
        if (mpMarkFieldTiles)
        {
            auto mark = mpMarkFieldTiles->getRootVar();
            bindFrame(mark);
            mark["fieldSupport"] = mpFieldSupport;
            mark["outFieldTiles"] = mpFieldTiles;
            mpMarkFieldTiles->execute(context, uint3(grid, 1u));
            context->uavBarrier(mpFieldTiles.get());
        }
        auto split = mpSplitField->getRootVar();
        bindFrame(split);
        split["hitMoments"] = mpHitMoments;
        split["hitFlux"] = mpHitFlux;
        split["receiverSlots"] = mpReceiverSlots;
        split["receivers"] = mpReceivers;
        split["receiverPosition"] = mpResources->getTexture("gDiffuseDepth");
        split["fieldSupport"] = mpFieldSupport;
        split["outFieldPixels"] = mpFieldPixels;
        split["outFieldWeights"] = mpFieldWeights;
        if (mpFieldTiles) split["fieldTiles"] = mpFieldTiles;
        mpSplitField->execute(context, uint3(mDimensions, 1u));
        context->uavBarrier(mpFieldPixels.get());
        context->uavBarrier(mpFieldWeights.get());
        auto gather = mpGatherField->getRootVar();
        bindFrame(gather);
        gather["receiverSlots"] = mpReceiverSlots;
        gather["fieldSupport"] = mpFieldSupport;
        gather["fieldPixels"] = mpFieldPixels;
        gather["outFieldNodes"] = mpFieldNodes;
        if (mpFieldTiles) gather["fieldTiles"] = mpFieldTiles;
        mpGatherField->execute(context, uint3(grid * 8u, 1u));
        context->uavBarrier(mpFieldNodes.get());
    }
    auto classify = mpClassifyBands->getRootVar();
    bindFrame(classify);
    classify["beams"] = mpBeams;
    if (mpFilmBeams) classify["filmBeams"] = mpFilmBeams;
    classify["bandInputArgs"] = mpDrawArgs;
    classify["bandDrawArgs"] = mpGroupDrawArgs;
    classify["bandOrder"] = mpBandOrder;
    if (mSpanDirections) classify["spanCharts"] = mpSpanCharts;
    if (mpSharedBeams) classify["sharedBeams"] = mpSharedBeams;
    classify["planeTable"] = mpPlaneTable;
    classify["receivers"] = mpReceivers;
    classify["planeBounds"] = mpPlaneBounds;
    if (mpHitFlux)
    {
        classify["receiverSlots"] = mpReceiverSlots;
        if (mpHitMoments) classify["hitMoments"] = mpHitMoments;
        if (mpPathFolds) classify["pathFolds"] = mpPathFolds;
        if (mpImpactPixels) classify["impactPixels"] = mpImpactPixels;
        if (mFieldPitch) classify["fieldWeights"] = mpFieldWeights;
        if (mpFieldTiles) classify["fieldTiles"] = mpFieldTiles;
        if (mpPilotTrust)
        {
            classify["pilotTrust"] = mpPilotTrust;
            classify["bandSampler"] = mpBandSampler;
        }
        if (mMode >= 18u) classify["receiverPosition"] = mpResources->getTexture("gDiffuseDepth");
        classify["hitFlux"] = mpHitFlux;
    }
    mpClassifyBands->executeIndirect(context, mpDispatchArgs.get());
    context->uavBarrier(mpGroupDrawArgs.get());
    context->uavBarrier(mpBandOrder.get());
    if (mpSharedBeams) context->uavBarrier(mpSharedBeams.get());
    auto finish = mpFinishBands->getRootVar();
    finish["bandDrawArgs"] = mpGroupDrawArgs;
    if (mpAccumulateCells || mSpanDirections) finish["bandDispatchArgs"] = mpDispatchArgs;
    mpFinishBands->execute(context, uint3(1));
    context->uavBarrier(mpGroupDrawArgs.get());
    if (profile) { mTimers[4]->end(); mTimers[2]->begin(); }
    if (mpAccumulateCells)
    {
        // The shader reads the job count and color flag from mpGroupDrawArgs. Keep
        // the indirect command in its own resource so both D3D12 states are legal.
        context->uavBarrier(mpDispatchArgs.get());
        auto cells = mpAccumulateCells->getRootVar();
        bindFrame(cells);
        cells["beams"] = mpBeams;
        cells["bandOrder"] = mpBandOrder;
        cells["planeBounds"] = mpPlaneBounds;
        cells["bandInputArgs"] = mpGroupDrawArgs;
        cells["receiverSlots"] = mpReceiverSlots;
        cells["cellMasks"] = mpCellMasks;
        cells["cellFlux"] = mpCellFlux;
        if (mDiagnostics) cells["bandWork"] = mpStats;
        mpAccumulateCells->executeIndirect(context, mpDispatchArgs.get());
        context->uavBarrier(mpCellFlux.get());
    }
    auto draw = [&](const ref<RasterPass>& pass, bool atlas, bool mono)
    {
        auto root = pass->getRootVar();
        bindFrame(root);
        root["beams"] = mpBeams;
        root["bandOrder"] = mpBandOrder;
        if (mpFilmBeams) root["filmBeams"] = mpFilmBeams;
        root["planeBounds"] = mpPlaneBounds;
        if (!atlas)
        {
            root["receivers"] = mpReceivers;
            root["receiverSlots"] = mpReceiverSlots;
        }
        if (mDiagnostics) root["bandWork"] = mpStats;
        mpFbo->attachColorTarget(atlas ? (mono ? mpMonoAtlas : mpBandAtlas) : (mono ? mpMonoFull : flux), 0);
        pass->getState()->setFbo(mpFbo);
        context->drawIndirect(pass->getState().get(), pass->getVars().get(), 1, mpGroupDrawArgs.get(),
            (mono ? 48u : 0u) + (atlas ? 16u : 0u), nullptr, 0);
    };
    for (bool mono : {false, true})
    {
        draw(mpRaster, false, mono);
        draw(mpBandRaster, true, mono);
        if (mpSharedRaster)
        {
            auto root = mpSharedRaster->getRootVar();
            bindFrame(root);
            root["sharedBeams"] = mpSharedBeams;
            if (mDiagnostics) root["bandWork"] = mpStats;
            mpSharedRaster->getState()->setFbo(mpFbo);
            context->drawIndirect(mpSharedRaster->getState().get(), mpSharedRaster->getVars().get(), 1,
                                  mpGroupDrawArgs.get(), mono ? 96u : 80u, nullptr, 0);
        }
    }
    if (profile) { mTimers[2]->end(); mTimers[3]->begin(); }
    if (mSpanDirections) scanOpticalSpans(context, flux, profile);
    auto resolve = mpResolveBands->getRootVar();
    bindFrame(resolve);
    resolve["bandAtlas"] = mpBandAtlas;
    resolve["monoAtlas"] = mpMonoAtlas;
    resolve["monoFull"] = mpMonoFull;
    resolve["bandInputArgs"] = mpGroupDrawArgs;
    resolve["bandSampler"] = mpBandSampler;
    resolve["outputFlux"] = flux;
    resolve["receiverSlots"] = mpReceiverSlots;
    if (mFieldPitch)
    {
        resolve["fieldNodes"] = mpFieldNodes;
        resolve["fieldPixels"] = mpFieldPixels;
        if (mpFieldTiles) resolve["fieldTiles"] = mpFieldTiles;
    }
    if (mpCellFlux) resolve["cellFlux"] = mpCellFlux;
    if (mpHitFlux)
    {
        context->uavBarrier(mpHitFlux.get());
        resolve["hitFlux"] = mpHitFlux;
        resolve["receivers"] = mpReceivers;
        resolve["receiverPosition"] = mpResources->getTexture("gDiffuseDepth");
    }
    mpResolveBands->execute(context, uint3(mDimensions, 1u));
    context->uavBarrier(flux.get());
    if (profile) { mTimers[3]->end(); mTimers[0]->end(); }
}

void CausticScanline::scanOpticalSpans(RenderContext* context, const ref<Texture>& flux, bool profile)
{
    if (profile) mSpanTimers[0]->begin();
    if (mResetSpanCoefficients)
    {
        context->clearUAV(mpSpanCoefficients->getUAV().get(), uint4(0u));
        context->uavBarrier(mpSpanCoefficients.get());
        mResetSpanCoefficients = false;
    }
    context->clearUAV(mpSpanRowBounds->getUAV().get(), uint4(0u));
    context->uavBarrier(mpSpanRowBounds.get());
    context->uavBarrier(mpDispatchArgs.get());
    auto scatter = mpScatterSpans->getRootVar();
    bindFrame(scatter);
    scatter["beams"] = mpBeams;
    scatter["bandOrder"] = mpBandOrder;
    scatter["bandInputArgs"] = mpGroupDrawArgs;
    scatter["spanCharts"] = mpSpanCharts;
    scatter["spanRowBounds"] = mpSpanRowBounds;
    scatter["spanCoefficients"] = mpSpanCoefficients;
    if (mDiagnostics) scatter["bandWork"] = mpStats;
    mpScatterSpans->executeIndirect(context, mpDispatchArgs.get());
    context->uavBarrier(mpSpanRowBounds.get());
    context->uavBarrier(mpSpanCoefficients.get());
    if (profile) { mSpanTimers[0]->end(); mSpanTimers[1]->begin(); }
    auto rows = mpScheduleRows->getRootVar();
    bindFrame(rows);
    rows["spanCharts"] = mpSpanCharts;
    rows["spanRowBounds"] = mpSpanRowBounds;
    rows["spanRows"] = mpSpanRows;
    rows["spanControl"] = mpSpanControl;
    mpScheduleRows->execute(context, uint3(64u * 7u * mPlaneCapacity, mSpanDirections, 1u));
    context->uavBarrier(mpSpanRows.get());
    context->uavBarrier(mpSpanControl.get());
    auto schedule = mpFinishSpanSchedule->getRootVar();
    schedule["spanControl"] = mpSpanControl;
    schedule["bandDispatchArgs"] = mpDispatchArgs;
    mpFinishSpanSchedule->execute(context, uint3(1));
    context->uavBarrier(mpDispatchArgs.get());
    if (profile) { mSpanTimers[1]->end(); mSpanTimers[2]->begin(); }
    auto scan = mpScanSpans->getRootVar();
    bindFrame(scan);
    scan["spanRows"] = mpSpanRows;
    scan["spanControl"] = mpSpanControl;
    scan["spanCharts"] = mpSpanCharts;
    scan["spanCoefficients"] = mpSpanCoefficients;
    scan["bandInputArgs"] = mpGroupDrawArgs;
    scan["receiverSlots"] = mpReceiverSlots;
    scan["spanAtlasOut"] = mpBandAtlas;
    scan["spanMonoAtlasOut"] = mpMonoAtlas;
    scan["outputFlux"] = flux;
    for (uint32_t d = 0; d < mSpanDirections; ++d)
    {
        scan["SpanScan"]["scanDirection"] = d;
        mpScanSpans->executeIndirect(context, mpDispatchArgs.get(), 12u * (1u + d));
        context->uavBarrier(mpBandAtlas.get());
        context->uavBarrier(mpMonoAtlas.get());
        context->uavBarrier(flux.get());
    }
    context->uavBarrier(mpSpanCoefficients.get());
    if (profile) mSpanTimers[2]->end();
}

void CausticScanline::renderImpactPyramid(RenderContext* context, const ref<Texture>& flux, bool profile)
{
    const auto size = mpResources->getScreenSize();
    if (any(size != mDimensions) || !mpImpactCells)
    {
        mDimensions = size;
        mImpactLevels.clear();
        uint32_t cells = 0;
        for (auto extent = size; ; extent = (extent + uint2(1u)) / 2u)
        {
            mImpactLevels.push_back({extent, cells});
            cells += extent.x * extent.y;
            if (all(extent == uint2(1u))) break;
        }
        mpImpactCells = mpResources->createStructuredBuffer(36u, cells);
        mpPyramidMoments = mpResources->createBuffer(size_t(cells) * 32u);
    }
    if (profile) { mTimers[0]->begin(); mTimers[1]->begin(); }
    context->clearUAV(mpPyramidMoments->getUAV().get(), uint4(0u));
    context->uavBarrier(mpPyramidMoments.get());
    if (mDiagnostics)
    {
        context->clearUAV(mpImpactCounters->getUAV().get(), uint4(0u));
        context->uavBarrier(mpImpactCounters.get());
    }
    auto init = mpInitImpactCells->getRootVar();
    bindFrame(init);
    init["impactCells"] = mpImpactCells;
    init["receiverPosition"] = mpResources->getTexture("gDiffuseDepth");
    init["receiverNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
    init["receiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    mpInitImpactCells->execute(context, uint3(size, 1u));
    context->uavBarrier(mpImpactCells.get());
    auto prepare = mpPrepareDispatch->getRootVar();
    prepare["bandInputArgs"] = mpDrawArgs;
    prepare["bandDispatchArgs"] = mpDispatchArgs;
    mpPrepareDispatch->execute(context, uint3(1u));
    context->uavBarrier(mpDispatchArgs.get());
    if (profile) { mTimers[1]->end(); mTimers[2]->begin(); }
    auto bin = mpBinImpacts->getRootVar();
    bindFrame(bin);
    bin["bandInputArgs"] = mpDrawArgs;
    bin["beams"] = mpBeams;
    bin["pathFolds"] = mpPathFolds;
    bin["impactCells"] = mpImpactCells;
    bin["pyramidMoments"] = mpPyramidMoments;
    if (mDiagnostics) bin["impactCounters"] = mpImpactCounters;
    mpBinImpacts->executeIndirect(context, mpDispatchArgs.get());
    context->uavBarrier(mpPyramidMoments.get());
    if (profile) { mTimers[2]->end(); mTimers[3]->begin(); }

    auto dispatch = [&](const ref<ComputePass>& pass, size_t level, size_t neighbor, bool resolving)
    {
        auto root = pass->getRootVar();
        bindFrame(root);
        auto layout = root["ImpactLayout"];
        layout["selfDim"] = mImpactLevels[level].dimensions;
        layout["selfOffset"] = mImpactLevels[level].offset;
        layout["neighborDim"] = mImpactLevels[neighbor].dimensions;
        layout["neighborOffset"] = mImpactLevels[neighbor].offset;
        root["impactCells"] = mpImpactCells;
        root["pyramidMoments"] = mpPyramidMoments;
        if (resolving)
        {
            layout["hasParent"] = uint32_t(level != neighbor);
            layout["isFilm"] = uint32_t(level == 0);
            root["outputFlux"] = flux;
            if (mDiagnostics) root["impactCounters"] = mpImpactCounters;
        }
        pass->execute(context, uint3(mImpactLevels[level].dimensions, 1u));
        context->uavBarrier(mpPyramidMoments.get());
        if (!resolving) context->uavBarrier(mpImpactCells.get());
    };
    const size_t last = mImpactLevels.size() - 1;
    for (size_t i = 1; i <= last; ++i) dispatch(mpMergeImpactCells, i, i - 1, false);
    for (size_t i = last + 1; i-- > 0;) dispatch(mpResolveImpactCells, i, std::min(i + 1, last), true);
    context->uavBarrier(flux.get());
    if (profile) { mTimers[3]->end(); mTimers[0]->end(); }
}

void CausticScanline::bindSslpm(const ShaderVar& root, uint32_t currentLevel) const
{
    bindFrame(root);
    auto cb = root.findMember("SslpmCB");
    if (!cb.isValid()) return;
    const auto& camera = mpResources->getScene()->getCamera()->getData();
    const float lenU = std::sqrt(camera.cameraU.x * camera.cameraU.x + camera.cameraU.y * camera.cameraU.y + camera.cameraU.z * camera.cameraU.z);
    const float lenW = std::max(1e-6f, std::sqrt(camera.cameraW.x * camera.cameraW.x + camera.cameraW.y * camera.cameraW.y + camera.cameraW.z * camera.cameraW.z));
    const float pixelWorldScale = (2.f * lenU) / (lenW * float(std::max(1u, mDimensions.x)));
    cb["sslpmOffsets0"] = uint4(mSslpmOffsets[0], mSslpmOffsets[1], mSslpmOffsets[2], mSslpmOffsets[3]);
    cb["sslpmOffsets1"] = uint4(mSslpmOffsets[4], mSslpmOffsets[5], mSslpmOffsets[6], mSslpmOffsets[1]);
    cb["sslpmDims01"] = uint4(mSslpmDims[0].x, mSslpmDims[0].y, mSslpmDims[1].x, mSslpmDims[1].y);
    cb["sslpmDims23"] = uint4(mSslpmDims[2].x, mSslpmDims[2].y, mSslpmDims[3].x, mSslpmDims[3].y);
    cb["sslpmDims45"] = uint4(mSslpmDims[4].x, mSslpmDims[4].y, mSslpmDims[5].x, mSslpmDims[5].y);
    cb["sslpmDim6"] = mSslpmDims[6];
    cb["sslpmPilotDim"] = mSslpmPilotDim;
    cb["sslpmTileDim"] = mSslpmTileDim;
    cb["sslpmBeamScale"] = mBeamScale;
    cb["sslpmPixelWorldScale"] = pixelWorldScale;
    cb["sslpmCurrentLevel"] = currentLevel;
    cb["sslpmTotalCells"] = mSslpmTotalCells;
    cb["sslpmHasRefl"] = mSslpmFresnelReflection ? 1u : 0u;
}

void CausticScanline::prepareLinePyramid(RenderContext* context, bool profile, bool fresnelReflection)
{
    if (!mpScatterSslpmBeams) return;
    mSslpmFresnelReflection = fresnelReflection;
    mSslpmPreparedSplit = true;
    constexpr uint32_t kMaxSheets = 64u;
    constexpr uint32_t kSheetCells = 349440u;
    constexpr uint32_t kSheetCoarseCells = 87296u;
    const auto size = mpResources->getScreenSize();
    const auto device = mpResources->getDevice();
    if (any(size != mDimensions) || !mpSslpmMeta)
    {
        mDimensions = size;
        mSslpmPilotDim = uint2((size.x + 1u) / 2u, (size.y + 1u) / 2u);
        mSslpmTileDim = uint2((size.x + 15u) / 16u, (size.y + 15u) / 16u);
        uint32_t totalCells = 0u;
        for (uint32_t l = 0u; l < 7u; ++l)
        {
            const uint32_t s = 1u << l;
            mSslpmDims[l] = uint2((size.x + s - 1u) / s, (size.y + s - 1u) / s);
            mSslpmOffsets[l] = totalCells;
            totalCells += mSslpmDims[l].x * mSslpmDims[l].y;
        }
        mSslpmTotalCells = totalCells;
        const uint32_t coarseCells = std::max(1u, totalCells - mSslpmOffsets[1]);
        mpSslpmMeta = mpResources->createStructuredBuffer(8u, totalCells);
        mpSslpmArea = mpResources->createStructuredBuffer(4u, totalCells);
        mpSslpmMonoFlux = mpResources->createBuffer(size_t(totalCells) * 4u);
        mpSslpmFlux = mpResources->createBuffer(size_t(totalCells) * 12u);
        mpSslpmActiveTiles = mpResources->createBuffer(size_t(mSslpmTileDim.x) * mSslpmTileDim.y * 4u);
        mpSslpmPilotMoments = mpResources->createBuffer(size_t(mSslpmPilotDim.x) * mSslpmPilotDim.y * 16u);
        mpSslpmPilotSmooth = device->createTexture2D(mSslpmPilotDim.x, mSslpmPilotDim.y, ResourceFormat::RGBA32Float, 1, 1, nullptr,
            ResourceBindFlags::UnorderedAccess | ResourceBindFlags::ShaderResource);
        mpSslpmCoarseIrrad = mpResources->createStructuredBuffer(16u, coarseCells);
        mpSslpmSheetControl = mpResources->createStructuredBuffer(4u, 928u);
        mpSslpmSheets = mpResources->createStructuredBuffer(64u, kMaxSheets);
        mpSslpmSheetMonoFlux = mpResources->createBuffer(size_t(kMaxSheets) * kSheetCells * 4u);
        mpSslpmSheetFlux = mpResources->createBuffer(size_t(kMaxSheets) * kSheetCells * 12u);
        mpSslpmSheetCoarseIrrad = mpResources->createStructuredBuffer(16u, kMaxSheets * kSheetCoarseCells);
        mpSslpmSheetPilotMoments = mpResources->createBuffer(size_t(kMaxSheets) * 16384u * 16u);
        mpSslpmSheetPilotSmooth = mpResources->createStructuredBuffer(16u, kMaxSheets * 16384u);

        // One-time initial zeroing; subsequent frames conditionally clear screen & sheet buffers on GPU only when touched!
        context->clearUAV(mpDispatchArgs->getUAV().get(), uint4(0u));
        context->clearUAV(mpSslpmAuxArgs->getUAV().get(), uint4(0u));
        context->clearUAV(mpSslpmMonoFlux->getUAV().get(), uint4(0u));
        context->clearUAV(mpSslpmFlux->getUAV().get(), uint4(0u));
        context->clearUAV(mpSslpmPilotMoments->getUAV().get(), uint4(0u));
        context->clearUAV(mpSslpmActiveTiles->getUAV().get(), uint4(0u));
        context->clearUAV(mpSslpmSheetControl->getUAV().get(), uint4(0u));
        context->clearUAV(mpSslpmSheetMonoFlux->getUAV().get(), uint4(0u));
        context->clearUAV(mpSslpmSheetFlux->getUAV().get(), uint4(0u));
        context->clearUAV(mpSslpmSheetPilotMoments->getUAV().get(), uint4(0u));
        context->uavBarrier(mpDispatchArgs.get());
        context->uavBarrier(mpSslpmMonoFlux.get());
        context->uavBarrier(mpSslpmFlux.get());
        context->uavBarrier(mpSslpmPilotMoments.get());
        context->uavBarrier(mpSslpmActiveTiles.get());
        context->uavBarrier(mpSslpmSheetControl.get());
        context->uavBarrier(mpSslpmSheetMonoFlux.get());
        context->uavBarrier(mpSslpmSheetFlux.get());
        context->uavBarrier(mpSslpmSheetPilotMoments.get());
        if (auto beamTex = mpResources->getTexture("sspmGameIndirectHorizontal"))
            mpResources->clearTexture(context, beamTex, float4(0.f));
        if (auto reflCausticTex = mpResources->getTexture("sspmReflCaustic"))
            mpResources->clearTexture(context, reflCausticTex, float4(0.f));
    }

    const auto termPos = mpResources->getTexture("gPosW");
    const auto termNorm = mpResources->getTexture("sspmTerminalNormal");
    const auto termSurf = mpResources->getTexture("sspmTerminalSurface");
    const auto camPath = mpResources->getTexture("gPathInfo");
    const auto reflPos = mSslpmFresnelReflection ? mpResources->getTexture("sspmReflPosW") : mpSslpmDummyFloat4;
    const auto reflNorm = mSslpmFresnelReflection ? mpResources->getTexture("sspmReflNormal") : mpSslpmDummyFloat4;
    const auto reflSurf = mSslpmFresnelReflection ? mpResources->getTexture("sspmReflSurface") : mpSslpmDummyUint2;

    if (profile) mTimers[1]->begin();
    if (mDiagnostics)
    {
        context->clearUAV(mpImpactCounters->getUAV().get(), uint4(0u));
        context->uavBarrier(mpImpactCounters.get());
    }

    auto clrSh = mpClearSslpmSheets->getRootVar();
    bindSslpm(clrSh);
    clrSh["sslpmDispatchArgs"] = mpDispatchArgs;
    clrSh["sslpmAuxArgs"] = mpSslpmAuxArgs;
    clrSh["sslpmSheetControl"] = mpSslpmSheetControl;
    mpClearSslpmSheets->execute(context, uint3(64u, 1u, 1u));
    context->uavBarrier(mpSslpmSheetControl.get());
    context->uavBarrier(mpSslpmAuxArgs.get());

    auto clrRgb = mpClearSslpmDirtyRgb->getRootVar();
    bindSslpm(clrRgb);
    clrRgb["sslpmSheetControl"] = mpSslpmSheetControl;
    clrRgb["sslpmMonoFlux"] = mpSslpmMonoFlux;
    clrRgb["sslpmFlux"] = mpSslpmFlux;
    clrRgb["sslpmPilotMoments"] = mpSslpmPilotMoments;
    clrRgb["sslpmActiveTiles"] = mpSslpmActiveTiles;
    mpClearSslpmDirtyRgb->executeIndirect(context, mpSslpmAuxArgs.get(), 0u);
    context->uavBarrier(mpSslpmMonoFlux.get());
    context->uavBarrier(mpSslpmPilotMoments.get());
    context->uavBarrier(mpSslpmActiveTiles.get());

    auto clrSheets = mpClearSslpmDirtySheets->getRootVar();
    bindSslpm(clrSheets);
    clrSheets["sslpmSheetControl"] = mpSslpmSheetControl;
    clrSheets["sslpmSheetMonoFlux"] = mpSslpmSheetMonoFlux;
    clrSheets["sslpmSheetFlux"] = mpSslpmSheetFlux;
    clrSheets["sslpmSheetPilotMoments"] = mpSslpmSheetPilotMoments;
    mpClearSslpmDirtySheets->executeIndirect(context, mpSslpmAuxArgs.get(), 16u);

    auto init = mpInitSslpmLeaves->getRootVar();
    bindSslpm(init);
    init["sslpmMeta"] = mpSslpmMeta;
    init["sslpmArea"] = mpSslpmArea;
    init["receiverPosition"] = mpResources->getTexture("gDiffuseDepth");
    init["receiverNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
    init["receiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    mpInitSslpmLeaves->execute(context, uint3(size, 1u));
    context->uavBarrier(mpSslpmMeta.get());
    context->uavBarrier(mpSslpmArea.get());

    auto disc = mpDiscoverSslpmSheets->getRootVar();
    bindSslpm(disc);
    disc["sslpmMeta"] = mpSslpmMeta;
    disc["terminalPosition"] = termPos;
    disc["terminalNormal"] = termNorm;
    disc["terminalSurface"] = termSurf;
    disc["cameraPath"] = camPath;
    disc["reflPosition"] = reflPos;
    disc["reflNormal"] = reflNorm;
    disc["reflSurface"] = reflSurf;
    disc["sslpmSheetControl"] = mpSslpmSheetControl;
    mpDiscoverSslpmSheets->execute(context, uint3((size + uint2(1u)) / 2u, 1u));
    context->uavBarrier(mpSslpmSheetControl.get());

    auto fin = mpFinalizeSslpmSheets->getRootVar();
    bindSslpm(fin);
    fin["terminalPosition"] = termPos;
    fin["terminalNormal"] = termNorm;
    fin["terminalSurface"] = termSurf;
    fin["reflPosition"] = reflPos;
    fin["reflNormal"] = reflNorm;
    fin["reflSurface"] = reflSurf;
    fin["sslpmSheetControl"] = mpSslpmSheetControl;
    fin["sslpmSheets"] = mpSslpmSheets;
    fin["sslpmAuxArgs"] = mpSslpmAuxArgs;
    mpFinalizeSslpmSheets->execute(context, uint3(1u));
    context->uavBarrier(mpSslpmSheetControl.get());
    context->uavBarrier(mpSslpmSheets.get());
    context->uavBarrier(mpSslpmAuxArgs.get());
    context->uavBarrier(mpSslpmFlux.get());
    context->uavBarrier(mpSslpmSheetMonoFlux.get());
    context->uavBarrier(mpSslpmSheetFlux.get());
    context->uavBarrier(mpSslpmSheetPilotMoments.get());
    if (profile) mTimers[1]->end();
    mSslpmGeometryPrepared = true;
}

void CausticScanline::renderLinePyramid(RenderContext* context, const ref<Texture>& flux, bool profile)
{
    if (!mSslpmGeometryPrepared)
    {
        prepareLinePyramid(context, profile, mSslpmFresnelReflection);
    }
    const auto size = mpResources->getScreenSize();
    const auto termPos = mpResources->getTexture("gPosW");
    const auto termNorm = mpResources->getTexture("sspmTerminalNormal");
    const auto termSurf = mpResources->getTexture("sspmTerminalSurface");
    const auto camPath = mpResources->getTexture("gPathInfo");
    const auto reflPos = mSslpmFresnelReflection ? mpResources->getTexture("sspmReflPosW") : mpSslpmDummyFloat4;
    const auto reflNorm = mSslpmFresnelReflection ? mpResources->getTexture("sspmReflNormal") : mpSslpmDummyFloat4;
    const auto reflSurf = mSslpmFresnelReflection ? mpResources->getTexture("sspmReflSurface") : mpSslpmDummyUint2;
    const auto reflFlux = mSslpmFresnelReflection ? mpResources->getTexture("sspmReflCaustic") : mpSslpmDummyFloat4;

    if (profile) { mTimers[0]->begin(); mTimers[2]->begin(); }
    {
        auto prep = mpPrepareDispatch->getRootVar();
        bindSslpm(prep);
        prep["sslpmInputArgs"] = mpDrawArgs;
        prep["sslpmDispatchArgs"] = mpDispatchArgs;
        mpPrepareDispatch->execute(context, uint3(1u));
        context->uavBarrier(mpDispatchArgs.get());
        context->uavBarrier(mpSslpmFlux.get());
        context->uavBarrier(mpSslpmSheetMonoFlux.get());
        context->uavBarrier(mpSslpmSheetFlux.get());

        {
            auto hm0 = mpMarkSslpmHomog->getRootVar();
            bindSslpm(hm0, 0u);
            hm0["sslpmInputArgs"] = mpDrawArgs;
            hm0["sslpmMeta"] = mpSslpmMeta;
            mpMarkSslpmHomog->executeIndirect(context, mpDispatchArgs.get(), 48u);
            context->uavBarrier(mpSslpmMeta.get());
        }

        {
            auto mark = mpMarkSslpmSheetBlocks->getRootVar();
            bindSslpm(mark);
            mark["sslpmInputArgs"] = mpDrawArgs;
            mark["sslpmMeta"] = mpSslpmMeta;
            mark["terminalPosition"] = termPos;
            mark["terminalNormal"] = termNorm;
            mark["terminalSurface"] = termSurf;
            mark["cameraPath"] = camPath;
            mark["reflPosition"] = reflPos;
            mark["reflNormal"] = reflNorm;
            mark["reflSurface"] = reflSurf;
            mark["sslpmSheetControl"] = mpSslpmSheetControl;
            mark["sslpmSheets"] = mpSslpmSheets;
            mpMarkSslpmSheetBlocks->executeIndirect(context, mpDispatchArgs.get(), 64u);
            context->uavBarrier(mpSslpmSheetControl.get());
        }

        for (uint32_t l = 1u; l < 7u; ++l)
        {
            const uint64_t lvlArgOffset = 80ull + uint64_t(l - 1u) * 16ull;
            auto coarse = mpBuildSslpmCoarse->getRootVar();
            bindSslpm(coarse, l);
            coarse["sslpmInputArgs"] = mpDrawArgs;
            coarse["sslpmMeta"] = mpSslpmMeta;
            coarse["sslpmArea"] = mpSslpmArea;
            mpBuildSslpmCoarse->executeIndirect(context, mpDispatchArgs.get(), lvlArgOffset);
            context->uavBarrier(mpSslpmMeta.get());
            context->uavBarrier(mpSslpmArea.get());
            auto hml = mpMarkSslpmHomog->getRootVar();
            bindSslpm(hml, l);
            hml["sslpmInputArgs"] = mpDrawArgs;
            hml["sslpmMeta"] = mpSslpmMeta;
            mpMarkSslpmHomog->executeIndirect(context, mpDispatchArgs.get(), lvlArgOffset);
            context->uavBarrier(mpSslpmMeta.get());
        }
    }

    {
        auto pilot = mpCountSslpmPilot->getRootVar();
        bindSslpm(pilot);
        pilot["sslpmInputArgs"] = mpDrawArgs;
        pilot["beams"] = mpBeams;
        pilot["sslpmMeta"] = mpSslpmMeta;
        pilot["sslpmPilotMoments"] = mpSslpmPilotMoments;
        pilot["sslpmSheetControl"] = mpSslpmSheetControl;
        pilot["sslpmSheets"] = mpSslpmSheets;
        pilot["sslpmSheetPilotMoments"] = mpSslpmSheetPilotMoments;
        mpCountSslpmPilot->executeIndirect(context, mpDispatchArgs.get(), 16u);
        context->uavBarrier(mpSslpmPilotMoments.get());
        context->uavBarrier(mpSslpmSheetPilotMoments.get());

        auto smPilot = mpSmoothSslpmPilot->getRootVar();
        bindSslpm(smPilot);
        smPilot["sslpmInputArgs"] = mpDrawArgs;
        smPilot["sslpmPilotMoments"] = mpSslpmPilotMoments;
        smPilot["sslpmPilotSmoothOut"] = mpSslpmPilotSmooth;
        mpSmoothSslpmPilot->executeIndirect(context, mpDispatchArgs.get(), 176u);

        auto smShPilot = mpSmoothSslpmSheetPilot->getRootVar();
        bindSslpm(smShPilot);
        smShPilot["sslpmInputArgs"] = mpDrawArgs;
        smShPilot["sslpmSheetControl"] = mpSslpmSheetControl;
        smShPilot["sslpmSheetPilotMoments"] = mpSslpmSheetPilotMoments;
        smShPilot["sslpmSheetPilotSmoothOut"] = mpSslpmSheetPilotSmooth;
        mpSmoothSslpmSheetPilot->executeIndirect(context, mpSslpmAuxArgs.get(), 112u);
        context->uavBarrier(mpSslpmPilotSmooth.get());
        context->uavBarrier(mpSslpmSheetPilotSmooth.get());

        auto scatter = mpScatterSslpmBeams->getRootVar();
        bindSslpm(scatter);
        scatter["sslpmInputArgs"] = mpDrawArgs;
        scatter["sslpmDispatchArgs"] = mpDispatchArgs;
        scatter["sslpmActiveTiles"] = mpSslpmActiveTiles;
        scatter["beams"] = mpBeams;
        scatter["sslpmMeta"] = mpSslpmMeta;
        scatter["sslpmMonoFlux"] = mpSslpmMonoFlux;
        scatter["sslpmFlux"] = mpSslpmFlux;
        scatter["sslpmPilotSmooth"] = mpSslpmPilotSmooth;
        scatter["sslpmLinearSampler"] = mpBandSampler;
        scatter["sslpmSheetControl"] = mpSslpmSheetControl;
        scatter["sslpmSheets"] = mpSslpmSheets;
        scatter["sslpmSheetMonoFlux"] = mpSslpmSheetMonoFlux;
        scatter["sslpmSheetFlux"] = mpSslpmSheetFlux;
        scatter["sslpmSheetPilotSmooth"] = mpSslpmSheetPilotSmooth;
        if (mDiagnostics) scatter["sslpmCounters"] = mpImpactCounters;
        mpScatterSslpmBeams->executeIndirect(context, mpDispatchArgs.get());
        context->uavBarrier(mpSslpmMonoFlux.get());
        context->uavBarrier(mpSslpmFlux.get());
        context->uavBarrier(mpSslpmSheetMonoFlux.get());
        context->uavBarrier(mpSslpmSheetFlux.get());
        context->uavBarrier(mpDispatchArgs.get());
        context->uavBarrier(mpSslpmActiveTiles.get());
    }
    if (profile) { mTimers[2]->end(); mTimers[3]->begin(); }

    {
        for (uint32_t l = 1u; l < 7u; ++l)
        {
            auto sm = mpSmoothSslpmCoarse->getRootVar();
            bindSslpm(sm, l);
            sm["sslpmDispatchArgs"] = mpDispatchArgs;
            sm["sslpmActiveTiles"] = mpSslpmActiveTiles;
            sm["sslpmMeta"] = mpSslpmMeta;
            sm["sslpmArea"] = mpSslpmArea;
            sm["sslpmMonoFlux"] = mpSslpmMonoFlux;
            sm["sslpmFlux"] = mpSslpmFlux;
            sm["sslpmCoarseIrrad"] = mpSslpmCoarseIrrad;
            mpSmoothSslpmCoarse->executeIndirect(context, mpDispatchArgs.get(), 80ull + uint64_t(l - 1u) * 16ull);
        }
        for (uint32_t l = 1u; l < 6u; ++l)
        {
            auto smSh = mpSmoothSslpmSheets->getRootVar();
            bindSslpm(smSh, l);
            smSh["sslpmDispatchArgs"] = mpDispatchArgs;
            smSh["sslpmSheetControl"] = mpSslpmSheetControl;
            smSh["sslpmSheets"] = mpSslpmSheets;
            smSh["sslpmSheetMonoFlux"] = mpSslpmSheetMonoFlux;
            smSh["sslpmSheetFlux"] = mpSslpmSheetFlux;
            smSh["sslpmSheetCoarseIrrad"] = mpSslpmSheetCoarseIrrad;
            mpSmoothSslpmSheets->executeIndirect(context, mpSslpmAuxArgs.get(), 32u + (l - 1u) * 16u);
        }
        context->uavBarrier(mpSslpmCoarseIrrad.get());
        context->uavBarrier(mpSslpmSheetCoarseIrrad.get());

        auto res = mpResolveSslpm->getRootVar();
        bindSslpm(res);
        res["sslpmDispatchArgs"] = mpDispatchArgs;
        res["sslpmActiveTiles"] = mpSslpmActiveTiles;
        res["sslpmMeta"] = mpSslpmMeta;
        res["sslpmArea"] = mpSslpmArea;
        res["sslpmMonoFlux"] = mpSslpmMonoFlux;
        res["sslpmFlux"] = mpSslpmFlux;
        res["sslpmCoarseIrrad"] = mpSslpmCoarseIrrad;
        res["sslpmPilotSmooth"] = mpSslpmPilotSmooth;
        res["sslpmLinearSampler"] = mpBandSampler;
        res["terminalPosition"] = termPos;
        res["terminalNormal"] = termNorm;
        res["terminalSurface"] = termSurf;
        res["cameraPath"] = camPath;
        res["reflPosition"] = reflPos;
        res["reflNormal"] = reflNorm;
        res["reflSurface"] = reflSurf;
        res["outputReflFlux"] = reflFlux;
        res["sslpmSheetControl"] = mpSslpmSheetControl;
        res["sslpmSheets"] = mpSslpmSheets;
        res["sslpmSheetMonoFlux"] = mpSslpmSheetMonoFlux;
        res["sslpmSheetFlux"] = mpSslpmSheetFlux;
        res["sslpmSheetCoarseIrrad"] = mpSslpmSheetCoarseIrrad;
        res["outputFlux"] = flux;
        mpResolveSslpm->execute(context, uint3(size, 1u));
        context->uavBarrier(flux.get());
        if (mSslpmFresnelReflection) context->uavBarrier(reflFlux.get());
    }
    mSslpmGeometryPrepared = false;
    if (profile) { mTimers[3]->end(); mTimers[0]->end(); }
}

void CausticScanline::execute(RenderContext* context, const ref<Buffer>& beams, const ref<Buffer>& drawArgs,
                             const ref<Texture>& flux, bool profile, const ref<Buffer>& filmBeams,
                             const ref<Buffer>& pathFolds, float beamScale, bool fresnelReflection)
{
    if (mpScatterSslpmBeams)
    {
        mpBeams = beams;
        mpDrawArgs = drawArgs;
        mBeamScale = beamScale;
        mSslpmFresnelReflection = fresnelReflection;
        renderLinePyramid(context, flux, profile);
        return;
    }
    if (mpBinImpacts)
    {
        mpBeams = beams;
        mpDrawArgs = drawArgs;
        mpPathFolds = pathFolds;
        renderImpactPyramid(context, flux, profile);
        return;
    }
    const auto size = mpResources->getScreenSize();
    const uint32_t capacity = uint32_t(beams->getSize() / kBeamStride);
    const uint32_t tiles = (size.x + kTileWidth - 1u) / kTileWidth;
    if (!mpReceivers || size.x != mDimensions.x || size.y != mDimensions.y)
    {
        mDimensions = size;
        const uint32_t pixels = size.x * size.y;
        mpReceivers = mpResources->createStructuredBuffer(kReceiverStride, pixels);
        if (mpGatherTiles)
        {
            const uint32_t count = ((size.x + 7u) / 8u) * ((size.y + 7u) / 8u);
            mpTileCounts = mpResources->createStructuredBuffer(4u, count);
            mpTileStarts = mpResources->createStructuredBuffer(4u, count);
            mpTileCursors = mpResources->createStructuredBuffer(4u, count);
        }
        if (mpResolve) mpDifferences = mpResources->createBuffer(size_t(pixels) * kCoefficientStride);
        if (mpJoinRuns) mpRunBounds = mpResources->createStructuredBuffer(8u, tiles * size.y);
        if (mDiagnostics)
        {
            const uint2 mapSize = (size + uint2(7u)) / 8u;
            const uint32_t mapWords = mFragmentMap ? 7u * mapSize.x * mapSize.y + 1u : 0u;
            mpStats = mpResources->createStructuredBuffer(4u, size.y *
                (kStatsStride + (mpBandRaster ? 8u : 0u) + (mpAccumulateCells ? 6u : 0u)) + mapWords);
        }
    }
    if (mDiagnostics && !mpBandRaster && (!mpBeamFlags || mpBeamFlags->getElementCount() != capacity))
        mpBeamFlags = mpResources->createStructuredBuffer(4u, capacity);
    if (mpClassifyGroups && (!mpGroupKeys || mpGroupKeys->getElementCount() != capacity))
    {
        mpGroupKeys = mpResources->createStructuredBuffer(16u, capacity);
        mpGroupOrder = mpResources->createStructuredBuffer(4u, capacity);
        if (mpCombineGroups)
        {
            uint32_t slots = 1u;
            while (slots < capacity) slots *= 2u;
            mpGroupOwners = mpResources->createStructuredBuffer(4u, slots);
            mpGroupMoments = mpResources->createBuffer(size_t(capacity) * 32u);
        }
        else mpTileList = mpResources->createStructuredBuffer(4u, std::min(capacity * 16u, 32u << 20u));
    }
    mpBeams = beams;
    mpFilmBeams = filmBeams;
    mpPathFolds = pathFolds;
    mBeamScale = beamScale;
    mpDrawArgs = drawArgs;
    if (mpBandRaster) allocateBands(capacity);

    if (profile) { mTimers[0]->begin(); mTimers[1]->begin(); }
    context->clearUAV(flux->getUAV().get(), float4(0.f));
    if (mpBandRaster)
    {
        context->clearUAV(mpPlaneVotes->getUAV().get(), uint4(0u));
        context->uavBarrier(mpPlaneVotes.get());
        context->clearUAV(mpPlaneBounds->getUAV().get(), uint4(0u));
        if (mpCellFlux)
        {
            context->clearUAV(mpCellMasks->getUAV().get(), uint4(0u));
            context->clearUAV(mpCellFlux->getUAV().get(), uint4(0u));
            context->uavBarrier(mpCellMasks.get());
            context->uavBarrier(mpCellFlux.get());
        }
        context->uavBarrier(mpPlaneBounds.get());
        context->clearRtv(mpBandAtlas->getRTV().get(), float4(0.f));
        context->clearRtv(mpMonoAtlas->getRTV().get(), float4(0.f));
        context->clearRtv(mpMonoFull->getRTV().get(), float4(0.f));
        if (mpCountHits)
        {
            context->clearUAV(mpHitMoments->getUAV().get(), uint4(0u));
            context->uavBarrier(mpHitMoments.get());
        }
        if (mpHitFlux && !mFieldPitch) // Field modes write every hit-flux value their resolve can read.
        {
            context->clearUAV(mpHitFlux->getUAV().get(), uint4(0u));
            context->uavBarrier(mpHitFlux.get());
        }
    }
    if (mpCombineGroups)
    {
        context->clearUAV(mpGroupOwners->getUAV().get(), uint4(0u));
        context->clearUAV(mpGroupMoments->getUAV().get(), uint4(0u));
        context->uavBarrier(mpGroupOwners.get());
        context->uavBarrier(mpGroupMoments.get());
    }
    if (mpGatherTiles)
    {
        context->clearUAV(mpTileCounts->getUAV().get(), uint4(0u));
        context->uavBarrier(mpTileCounts.get());
    }
    if (mpDifferences)
    {
        context->clearUAV(mpDifferences->getUAV().get(), uint4(0u));
        context->uavBarrier(mpDifferences.get());
    }
    if (mDiagnostics)
    {
        context->clearUAV(mpStats->getUAV().get(), uint4(0u));
        context->uavBarrier(mpStats.get());
        if (mpBeamFlags)
        {
            context->clearUAV(mpBeamFlags->getUAV().get(), uint4(0u));
            context->uavBarrier(mpBeamFlags.get());
        }
    }
    auto build = mpBuildReceivers->getRootVar();
    bindFrame(build);
    build["receiverPosition"] = mpResources->getTexture("gDiffuseDepth");
    build["receiverNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
    build["receiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    build["receivers"] = mpReceivers;
    if (mpBandRaster)
    {
        build["planeVotes"] = mpPlaneVotes;
        build["planeBounds"] = mpPlaneBounds;
    }
    mpBuildReceivers->execute(context, uint3(size, 1u));
    context->uavBarrier(mpReceivers.get());
    if (mpBandRaster)
    {
        renderBands(context, flux, profile);
        return;
    }
    if (mpJoinRuns)
    {
        auto join = mpJoinRuns->getRootVar();
        bindFrame(join);
        join["receivers"] = mpReceivers;
        join["runBounds"] = mpRunBounds;
        mpJoinRuns->execute(context, uint3(tiles, size.y, 1u));
        context->uavBarrier(mpRunBounds.get());
    }
    if (profile) { mTimers[1]->end(); mTimers[2]->begin(); }

    if (mpClassifyGroups)
    {
        if (profile) mTimers[4]->begin();
        auto prepare = mpPrepareDispatch->getRootVar();
        prepare["groupInputArgs"] = drawArgs;
        prepare["groupDrawArgs"] = mpGroupDrawArgs;
        prepare["groupDispatchArgs"] = mpDispatchArgs;
        mpPrepareDispatch->execute(context, uint3(1u));
        context->uavBarrier(mpDispatchArgs.get());
        context->uavBarrier(mpGroupDrawArgs.get());
        auto classify = mpClassifyGroups->getRootVar();
        bindFrame(classify);
        classify["groupInput"] = beams;
        classify["groupInputArgs"] = drawArgs;
        classify[mpGatherTiles ? "tileRects" : "groupKeys"] = mpGroupKeys;
        if (mpGatherTiles) classify["tileCounts"] = mpTileCounts;
        mpClassifyGroups->executeIndirect(context, mpDispatchArgs.get());
        context->uavBarrier(mpGroupKeys.get());
    }
    if (mpCombineGroups)
    {
        auto combine = mpCombineGroups->getRootVar();
        combine["groupInput"] = beams;
        combine["groupInputArgs"] = drawArgs;
        combine["groupKeys"] = mpGroupKeys;
        combine["groupOwners"] = mpGroupOwners;
        combine["groupOrder"] = mpGroupOrder;
        combine["groupMoments"] = mpGroupMoments;
        combine["groupDrawArgs"] = mpGroupDrawArgs;
        mpCombineGroups->executeIndirect(context, mpDispatchArgs.get());
        context->uavBarrier(mpGroupOrder.get());
        context->uavBarrier(mpGroupMoments.get());
        context->uavBarrier(mpGroupDrawArgs.get());
        if (profile) mTimers[4]->end();
    }
    if (mpGatherTiles)
    {
        context->uavBarrier(mpTileCounts.get());
        auto allocate = mpAllocateTiles->getRootVar();
        allocate["tileCounts"] = mpTileCounts;
        allocate["tileStarts"] = mpTileStarts;
        allocate["tileCursors"] = mpTileCursors;
        allocate["groupDrawArgs"] = mpGroupDrawArgs;
        mpAllocateTiles->execute(context, uint3(mpTileCounts->getElementCount(), 1, 1));
        context->uavBarrier(mpTileStarts.get());
        context->uavBarrier(mpTileCursors.get());
        context->uavBarrier(mpGroupDrawArgs.get());
        auto fill = mpFillTiles->getRootVar();
        bindFrame(fill);
        fill["groupInputArgs"] = drawArgs;
        fill["groupDrawArgs"] = mpGroupDrawArgs;
        fill["groupOrder"] = mpGroupOrder;
        fill["tileRects"] = mpGroupKeys;
        fill["tileStarts"] = mpTileStarts;
        fill["tileCursors"] = mpTileCursors;
        fill["tileList"] = mpTileList;
        mpFillTiles->executeIndirect(context, mpDispatchArgs.get());
        context->uavBarrier(mpTileList.get());
        context->uavBarrier(mpGroupDrawArgs.get());
        context->uavBarrier(mpGroupOrder.get());
        if (profile) mTimers[4]->end();
        auto gather = mpGatherTiles->getRootVar();
        bindFrame(gather);
        gather["groupInput"] = beams;
        gather["groupDrawArgs"] = mpGroupDrawArgs;
        gather["tileCounts"] = mpTileCounts;
        gather["tileStarts"] = mpTileStarts;
        gather["tileList"] = mpTileList;
        gather["receiverPosition"] = mpResources->getTexture("gDiffuseDepth");
        gather["receivers"] = mpReceivers;
        gather["outputFlux"] = flux;
        context->uavBarrier(flux.get());
        mpGatherTiles->execute(context, uint3(size, 1u));
        context->uavBarrier(flux.get());
        context->uavBarrier(mpGroupDrawArgs.get());
    }
    if (mpScatter)
    {
        auto prepare = mpPrepareDispatch->getRootVar();
        prepare["scanDrawArgs"] = drawArgs;
        prepare["scanDispatchArgs"] = mpDispatchArgs;
        mpPrepareDispatch->execute(context, uint3(1u));
        context->uavBarrier(mpDispatchArgs.get());
        auto scatter = mpScatter->getRootVar();
        bindFrame(scatter);
        scatter["beams"] = beams;
        scatter["receivers"] = mpReceivers;
        scatter["differences"] = mpDifferences;
        scatter["scanDrawArgs"] = drawArgs;
        if (mpRunBounds) scatter["runBounds"] = mpRunBounds;
        if (mDiagnostics)
        {
            scatter["stats"] = mpStats;
            scatter["beamFlags"] = mpBeamFlags;
        }
        if (profile) mTimers[4]->begin();
        mpScatter->executeIndirect(context, mpDispatchArgs.get());
        if (profile) mTimers[4]->end();
        if (mDiagnostics)
        {
            context->uavBarrier(mpStats.get());
            context->uavBarrier(mpBeamFlags.get());
        }
    }

    auto raster = mpRaster->getRootVar();
    bindFrame(raster);
    raster["beams"] = beams;
    raster["receivers"] = mpReceivers;
    if (mpClassifyGroups) raster["groupOrder"] = mpGroupOrder;
    if (mpCombineGroups) raster["groupMoments"] = mpGroupMoments;
    if (mMode == 2u) raster["differences"] = mpDifferences;
    if (mDiagnostics)
    {
        raster["stats"] = mpStats;
        raster["beamFlags"] = mpBeamFlags;
    }
    mpFbo->attachColorTarget(flux, 0u);
    const auto state = mpRaster->getState();
    state->setFbo(mpFbo);
    context->drawIndirect(state.get(), mpRaster->getVars().get(), 1u,
        mpClassifyGroups ? mpGroupDrawArgs.get() : drawArgs.get(), 0u, nullptr, 0u);
    if (profile) mTimers[2]->end();

    if (mpResolve)
    {
        if (profile) mTimers[3]->begin();
        context->uavBarrier(mpDifferences.get());
        auto resolve = mpResolve->getRootVar();
        bindFrame(resolve);
        resolve["differences"] = mpDifferences;
        resolve["receivers"] = mpReceivers;
        resolve["outputFlux"] = flux;
        const uint32_t bands = (tiles + kBandTiles - 1u) / kBandTiles;
        if (mpRunBounds) resolve["runBounds"] = mpRunBounds;
        const uint32_t threads = mpRunBounds ? bands * kBandTiles * kTileWidth / 2u : size.x;
        mpResolve->execute(context, uint3(threads, size.y, 1u));
        context->uavBarrier(flux.get());
        if (profile) mTimers[3]->end();
    }
    if (profile) mTimers[0]->end();
}

void CausticScanline::resolveTimers()
{
    for (size_t i = 0; i < (mpScatter || mpResolveBands ? mTimers.size() : mpResolve || mpBinImpacts || mpScatterSslpmBeams ? 4u : 3u); ++i)
        mTimers[i]->resolve();
    if (mpClassifyGroups) mTimers[4]->resolve();
    if (mSpanDirections) for (auto& timer : mSpanTimers) timer->resolve();
}

nlohmann::ordered_json CausticScanline::timings() const
{
    const double totalMs = mSslpmPreparedSplit ? (mTimers[1]->getElapsedTime() + mTimers[0]->getElapsedTime()) : mTimers[0]->getElapsedTime();
    nlohmann::ordered_json result = {{"totalMs", totalMs}, {"receiversAndClearMs", mTimers[1]->getElapsedTime()},
        {"scatterMs", mTimers[2]->getElapsedTime()}, {"scanMs", mpResolve || mpResolveBands || mpBinImpacts || mpScatterSslpmBeams ? mTimers[3]->getElapsedTime() : 0.},
        {"endpointMs", mpScatter ? mTimers[4]->getElapsedTime() : 0.},
        {"groupingMs", mpClassifyGroups || mpClassifyBands ? mTimers[4]->getElapsedTime() : 0.}};
    if (mSpanDirections)
    {
        result["spanScatterMs"] = mSpanTimers[0]->getElapsedTime();
        result["spanScheduleMs"] = mSpanTimers[1]->getElapsedTime();
        result["spanPrefixMs"] = mSpanTimers[2]->getElapsedTime();
    }
    return result;
}

nlohmann::ordered_json CausticScanline::statistics(RenderContext* context) const
{
    const uint32_t drawn = context->readBuffer<uint32_t>(mpDrawArgs.get(), 1u, 1u).at(0);
    const auto bytes = [](const ref<Buffer>& buffer) { return buffer ? buffer->getSize() : 0u; };
    nlohmann::ordered_json report = {{"mode", mMode}, {"beams", drawn}, {"nativeAtomic", mNativeAtomic},
        {"maxRunPixels", mpRunBounds ? kBandTiles * kTileWidth : mpResolve ? kTileWidth : 0u},
        {"bufferBytes", bytes(mpReceivers) + bytes(mpDifferences) + bytes(mpStats) + bytes(mpBeamFlags) +
            bytes(mpRunBounds) + bytes(mpDispatchArgs) + bytes(mpGroupKeys) + bytes(mpGroupOwners) +
            bytes(mpGroupMoments) + bytes(mpGroupOrder) + bytes(mpGroupDrawArgs) +
            bytes(mpTileCounts) + bytes(mpTileStarts) + bytes(mpTileCursors) + bytes(mpTileList)},
        {"diagnostics", mDiagnostics}, {"kernel", "projected compact parabolic ellipse at pixel centers"}};
    if (mpCombineGroups)
    {
        const auto counts = context->readBuffer<uint32_t>(mpGroupDrawArgs.get());
        report["representatives"] = counts.at(1);
        report["kernel"] = "screen-space footprint groups, RGB flux and tangent-plane second moments";
        if (mDiagnostics)
        {
            report["ungroupableOrFull"] = counts.at(4);
            report["hashProbes"] = counts.at(5);
            std::set<uint32_t> shapes;
            if (drawn)
            {
                const auto keys = context->readBuffer<uint32_t>(mpGroupKeys.get(), 0u, size_t(drawn) * 4u);
                for (size_t i = 2u; i < keys.size(); i += 4u) if (keys[i] != ~0u) shapes.insert(keys[i]);
            }
            report["shapeClasses"] = shapes.size();
        }
    }
    if (mpGatherTiles)
    {
        const auto counts = context->readBuffer<uint32_t>(mpGroupDrawArgs.get());
        report["tileReferences"] = counts.at(4);
        report["tileArenaOverflow"] = counts.at(4) > mpTileList->getElementCount();
        report["rasterFallbackBeams"] = counts.at(1);
        if (mDiagnostics) report["tilePixelVisits"] = uint64_t(counts.at(6)) + (uint64_t(counts.at(7)) << 32u);
        report["kernel"] = "8x8 tiled deferred gathering, full parabolic kernel";
    }
    if (mpBandRaster)
    {
        const auto args = context->readBuffer<uint32_t>(mpGroupDrawArgs.get());
        report["kernel"] = "projected parabolic ellipses on receiver-separated screen sampling grids";
        report["fullDraws"] = args[1] + args[13];
        report["coarseDraws"] = args[5] + args[17];
        report["coloredFootprints"] = args[10] != 0u;
        report["atlasBytes"] = uint64_t(mAtlasSize.x) * mAtlasSize.y * 20u;
        report["screenPlanesCapacity"] = mPlaneCapacity;
        report["bandSamplesPerRadius"] = mMode == 9u ? 3.0 : 1.5;
        report["prefilteredTwoPixelGrid"] = mMode >= 12u && mMode < 44u;
        report["projectionCacheBytes"] = bytes(mpFilmBeams);
        if (mMode >= 18u && mMode != 47u)
        {
            report["kernel"] = mMode == 18u ? "visible photon impacts per finite pixel" :
                "complementary path-family impact density with normalized optical residuals";
            report["pathFamilyBytes"] = bytes(mpPathFolds);
            report["impactPixelBytes"] = bytes(mpImpactPixels);
            report["residualGrid"] = mMode == 24u ? "area weighted by held-out local support" :
                (mMode == 20u || mMode == 23u) ? "projected area" :
                mMode == 21u ? "area limited to one extra octave" : "minor axis";
            report["sampleOneResidualLevel"] = mMode == 22u || mMode == 23u;
            if (mpPilotTrust) report["bufferBytes"] = report["bufferBytes"].get<uint64_t>() +
                uint64_t(mpPilotTrust->getWidth())*mpPilotTrust->getHeight()*8u;
        }
        if (mMode >= 44u)
        {
            report["kernel"] = "parabolic optical footprint, one-axis linear interpolation";
            report["residualGrid"] = mMode == 44u ? "native pixels" :
                mMode == 46u ? "both axes must qualify" : "best qualified axis";
            report["maximumErrorFractionOfBeamPeak"] = .125;
            report["oneAxisPitch"] = 4;
        }
        if (mpCellFlux)
        {
            report["routedBeams"] = args[11];
            report["cellStorageBytes"] = bytes(mpCellMasks) + bytes(mpCellFlux);
            report["bufferBytes"] = report["bufferBytes"].get<uint64_t>() + bytes(mpCellFlux) + bytes(mpCellMasks);
        }
        if (mpSharedBeams)
        {
            report["sharedBeams"] = args[11];
            report["sharedSamplesPerBeam"] = mMode == 14u ? 4u : 8u;
            report["sharedStorageBytes"] = bytes(mpSharedBeams);
        }
        if (mSpanDirections)
        {
            report["kernel"] = "continuous optical disks on directional integer film lines with held-out impact density";
            report["spanDirections"] = mSpanDirections;
            report["spanRecords"] = args[11];
            const auto words = context->readBuffer<uint32_t>(mpSpanControl.get());
            report["spanScanRows"] = std::vector<uint32_t>(words.begin(), words.begin() + mSpanDirections);
            report["spanChartNodes"] = words[4];
            if (mDiagnostics) report["spanScanSites"] = std::vector<uint32_t>(words.begin() + 5u, words.begin() + 5u + mSpanDirections);
            report["spanStorageBytes"] = bytes(mpSpanPlaneKeys) + bytes(mpSpanCharts) + bytes(mpSpanRowBounds) +
                bytes(mpSpanRows) + bytes(mpSpanControl) + bytes(mpSpanCoefficients);
            report["bufferBytes"] = report["bufferBytes"].get<uint64_t>() + report["spanStorageBytes"].get<uint64_t>();
        }
        report["bufferBytes"] = report["bufferBytes"].get<uint64_t>() + bytes(mpBandOrder) + bytes(mpPlaneTable) +
            bytes(mpPlaneVotes) + bytes(mpPlaneBounds) + bytes(mpHitMoments) + bytes(mpHitFlux) +
            bytes(mpFilmBeams) + bytes(mpSharedBeams) + bytes(mpPathFolds) + bytes(mpImpactPixels) +
            report["atlasBytes"].get<uint64_t>() + uint64_t(mDimensions.x) * mDimensions.y * 8u;
        if (mpHitFlux && mDiagnostics)
        {
            report["fullPointDeposits"] = args[8];
            report["partialPointDeposits"] = args[9];
        }
        if (mFieldPitch)
        {
            report["kernel"] = "receiver-normalized screen flux with complementary support and optical residual";
            report["receiverFieldPitch"] = mFieldPitch;
            report["projectedSupport"] = mMode == 36u ? "projected area" : mMode == 38u || mMode == 39u ? "bounded stretch" : "film cell";
            const uint64_t pixels = uint64_t(mDimensions.x) * mDimensions.y;
            const uint64_t nodes = uint64_t(mpFieldNodes->getWidth()) * mpFieldNodes->getHeight();
            report["activeTileExecution"] = bool(mpMarkFieldTiles);
            report["bufferBytes"] = report["bufferBytes"].get<uint64_t>() + 20u * pixels + (mpFieldTiles ? 36u : 32u) * nodes;
            if (mpFieldProbe)
            {
                report["pairedOpticalProbesPerTile"] = 4u;
                report["bufferBytes"] = report["bufferBytes"].get<uint64_t>() + 128u * nodes;
                if (mDiagnostics)
                {
                    for (const auto& target : mpFieldProbeFlux)
                    {
                        auto samples = context->readTextureSubresource(target.get(), 0);
                        double sum = 0.;
                        for (size_t offset = 0; offset < samples.size(); offset += sizeof(float4))
                        {
                            float4 rgb;
                            std::memcpy(&rgb, samples.data() + offset, sizeof(rgb));
                            sum += double(rgb.x) + double(rgb.y) + double(rgb.z);
                        }
                        report["probeRgbSumByFold"].push_back(sum);
                    }
                }
            }
            if (mDiagnostics)
            {
                if (mpFieldTiles)
                {
                    const auto tiles = context->readTextureSubresource(mpFieldTiles.get(), 0);
                    std::array<uint32_t, 8> histogram{};
                    for (size_t offset = 0; offset < tiles.size(); offset += sizeof(uint32_t))
                    {
                        uint32_t flags;
                        std::memcpy(&flags, tiles.data() + offset, sizeof(flags));
                        ++histogram.at(flags);
                    }
                    report["fieldTileFlagHistogram"] = histogram;
                }
                report.erase("fullPointDeposits");
                report.erase("partialPointDeposits");
                report["fullyBinnedRecords"] = args[8];
                report["partlyBinnedRecords"] = args[9];
            }
        }
    }
    if (mpBinImpacts)
    {
        report["kernel"] = mMode == 27u ? "unresolved photon flux with surface-area normalized screen tents" :
            mMode == 26u ? "unresolved photon flux partitioned over visible receiver cells" :
            "complementary photon density on a visible receiver pyramid";
        report["pyramidNodes"] = mpImpactCells->getElementCount();
        report["pyramidLevels"] = mImpactLevels.size();
        report["bufferBytes"] = bytes(mpImpactCells) + bytes(mpPyramidMoments) + bytes(mpPathFolds) +
            bytes(mpDispatchArgs) + bytes(mpImpactCounters);
        if (mDiagnostics)
        {
            report["acceptedImpacts"] = context->readBuffer<uint32_t>(mpImpactCounters.get(), 0u, 1u).at(0);
            const auto sums = context->readBuffer<float>(mpImpactCounters.get(), 1u, 6u);
            report["acceptedFluxRgb"] = {sums.at(0), sums.at(1), sums.at(2)};
            report["reconstructedFluxRgb"] = {sums.at(3), sums.at(4), sums.at(5)};
        }
    }
    if (mpScatterSslpmBeams)
    {
        report["kernel"] = "bilateral scale-space line-to-pyramid (K <= 8 Chebyshev taps, L2-resident)";
        report["pyramidNodes"] = mpSslpmMeta ? mpSslpmMeta->getElementCount() : 0u;
        report["pyramidLevels"] = 7u;
        report["maxLineTaps"] = 8u;
        const uint64_t pilotTexBytes = mpSslpmPilotSmooth ? uint64_t(mpSslpmPilotSmooth->getWidth()) * mpSslpmPilotSmooth->getHeight() * 16u : 0u;
        report["bufferBytes"] = bytes(mpSslpmMeta) + bytes(mpSslpmArea) + bytes(mpSslpmMonoFlux) + bytes(mpSslpmFlux) +
            bytes(mpSslpmPilotMoments) + bytes(mpSslpmCoarseIrrad) + bytes(mpSslpmSheetControl) + bytes(mpSslpmSheets) +
            bytes(mpSslpmSheetMonoFlux) + bytes(mpSslpmSheetFlux) + bytes(mpSslpmSheetCoarseIrrad) +
            bytes(mpSslpmSheetPilotMoments) + bytes(mpSslpmSheetPilotSmooth) +
            bytes(mpDispatchArgs) + bytes(mpImpactCounters) + pilotTexBytes;
        if (mDiagnostics)
        {
            const auto cnts = context->readBuffer<uint32_t>(mpImpactCounters.get(), 0u, 2u);
            report["acceptedBeams"] = cnts.at(0);
            report["totalLineTaps"] = cnts.at(1);
        }
    }
    if (mDiagnostics && !mpBinImpacts && !mpScatterSslpmBeams)
    {
        const auto counts = context->readBuffer<uint32_t>(mpStats.get());
        const auto flags = drawn && mpBeamFlags ? context->readBuffer<uint32_t>(mpBeamFlags.get(), 0u, drawn) : std::vector<uint32_t>{};
        uint64_t intervals = 0, endpoints = 0, covered = 0, rows = 0, rasterPixels = 0, scannedBeams = 0, rasterBeams = 0;
        const size_t rowWords = size_t(mDimensions.y) * kStatsStride;
        for (size_t i = 0; i < rowWords; i += kStatsStride)
        {
            intervals += counts[i];
            covered += (uint64_t(counts[i + 2u]) << 32u) | counts[i + 1u];
            rows += counts[i + 3u];
            rasterPixels += (uint64_t(counts[i + 5u]) << 32u) | counts[i + 4u];
            endpoints += counts[i + 6u];
        }
        for (const uint32_t flag : flags)
        {
            scannedBeams += (flag & 1u) != 0u;
            rasterBeams += (flag & 2u) != 0u;
        }
        report["intervals"] = intervals;
        report["endpoints"] = endpoints;
        report["coveredPixels"] = covered;
        report["projectedRows"] = rows;
        report["directPixels"] = rasterPixels;
        if (mpBandRaster)
        {
            const char* kinds[] = {"unassignedPlane", "residentFull", "residualGrid", "sharedGrid",
                                   "diskClip", "cornersOnlyClip", "oblique", "other"};
            if (mpCellFlux)
            {
                const char* fields[] = {"rootTests", "leafTests", "interiorRoots", "interiorLeaves",
                                        "boundaryTests", "boundaryPositive"};
                for (uint32_t i = 0; i < 6u; ++i)
                {
                    uint64_t sum = 0;
                    for (uint32_t y = 0; y < mDimensions.y; ++y)
                        sum += counts.at(rowWords + size_t(8u + i) * mDimensions.y + y);
                    report["cellWork"][fields[i]] = sum;
                }
            }
            for (uint32_t kind = 0; kind < 8u; ++kind)
            {
                uint64_t sum = 0;
                for (uint32_t y = 0; y < mDimensions.y; ++y)
                    sum += counts.at(rowWords + size_t(kind) * mDimensions.y + y);
                report[kind < 4u ? "positiveFragments" : "residentFullBreakdown"][kinds[kind]] = sum;
            }
            if (mFragmentMap)
            {
                const size_t offset = rowWords + size_t(8u) * mDimensions.y;
                report["positiveFragments8pxByLevel"] = std::vector<uint32_t>(counts.begin() + offset, counts.end() - 1);
                report["positiveFragmentsOutsideFilm"] = counts.back();
            }
        }
        report["scannedBeams"] = scannedBeams;
        if (mpBeamFlags) report["directBeams"] = rasterBeams;
    }
    if (mDiagnostics)
    {
        uint64_t hashSum = 0, hashXor = 0;
        if (drawn)
        {
            constexpr uint32_t kBeamWords = kBeamStride / sizeof(uint32_t);
            const auto words = context->readBuffer<uint32_t>(mpBeams.get(), 0u, size_t(drawn) * kBeamWords);
            for (size_t base = 0; base < words.size(); base += kBeamWords)
            {
                uint64_t hash = 14695981039346656037ull;
                for (uint32_t i = 0; i < kBeamWords; ++i) hash = (hash ^ words[base + i]) * 1099511628211ull;
                hashSum += hash;
                hashXor ^= hash;
            }
        }
        report["inputFingerprint"] = {hashSum, hashXor};
    }
    return report;
}
}
