#include "CausticScanline.h"

#include <algorithm>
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

CausticScanline::CausticScanline(const ResourceManager::SharedPtr& resources, uint32_t mode, bool diagnostics)
    : mpResources(resources), mMode(mode), mDiagnostics(diagnostics)
{
    const auto device = resources->getDevice();
    const bool grouped = mode == 6u || mode == 7u;
    const bool tiled = mode == 8u;
    const bool bands = mode >= 9u;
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
    defines.add("SCREEN_DENSE_HITS", mode >= 11u ? "1" : "0");
    defines.add("SCREEN_FILTERED_BANDS", mode == 12u ? "1" : "0");
    defines.add("BAND_SAMPLES", mode == 9u ? "3.0" : "1.5");
    defines.add("SCREEN_GROUP_FINE", mode == 6u ? "1" : "0");
    defines.add("SCANLINE_COMPUTE", computeRows ? "1" : "0");
    defines.add("SCANLINE_JOIN", joinRuns ? "1" : "0");
    defines.add("SCANLINE_BAND_TILES", std::to_string(kBandTiles));
    defines.add("SCANLINE_NATIVE", "0");
    defines.add("SCANLINE_STATS", diagnostics ? "1" : "0");
    auto compute = [&](const char* entry, bool nativeAtomic = false)
    {
        ProgramDesc desc;
        desc.addShaderLibrary(kShader).csEntry(entry).setShaderModel(ShaderModel::SM6_6);
        auto flags = defines;
        if (nativeAtomic) flags.add("SCANLINE_NATIVE", "1");
        return ComputePass::create(device, desc, flags);
    };
    mpBuildReceivers = compute("buildReceivers");
    if (ranges) mpResolve = compute(joinRuns ? "resolveJoinedRows" : "resolveRows");
    if (joinRuns) mpJoinRuns = compute("joinReceiverRuns");
    if (computeRows || grouped || tiled || bands)
    {
        mpPrepareDispatch = compute(bands ? "prepareBandDispatch" : computeRows ? "prepareRowDispatch" : "prepareGroups");
        mpDispatchArgs = resources->createBuffer(12u,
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
        mpIdentifyReceivers = compute("identifyBandReceivers");
        mpSelectPlanes = compute("selectBandPlanes");
        mpClassifyBands = compute("classifyBands", mNativeAtomic);
        mpFinishBands = compute("finishBandDraws");
        mpResolveBands = compute("resolveBands");
        if (mode >= 11u) mpCountHits = compute("countFilmHits", mNativeAtomic);
        mpPlaneVotes = resources->createStructuredBuffer(8u, 256u);
        mpPlaneTable = resources->createStructuredBuffer(8u, 256u);
        mpPlaneBounds = resources->createStructuredBuffer(16u, 4096u);
        mpGroupDrawArgs = resources->createBuffer(80u, ResourceBindFlags::ShaderResource |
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
    if (root.hasMember("BandLayout"))
    {
        auto layout = root["BandLayout"];
        if (layout.hasMember("pageDim")) layout["pageDim"] = mPageSize;
        if (layout.hasMember("atlasDim")) layout["atlasDim"] = mAtlasSize;
        if (layout.hasMember("atlasColumns")) layout["atlasColumns"] = mAtlasColumns;
        if (layout.hasMember("planeCapacity")) layout["planeCapacity"] = mPlaneCapacity;
        if (layout.hasMember("beamCapacity")) layout["beamCapacity"] = mBeamCapacity;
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
        // Limit working storage at large resolutions. Additional surfaces always use the exact full-resolution draw.
        const uint32_t pages = std::clamp(uint32_t((16ull << 20) / (uint64_t(mPageSize.x) * mPageSize.y)), 1u, 16u);
        mAtlasColumns = std::min({4u, pages, 16384u / mPageSize.x});
        const uint32_t rows = std::min(std::max(1u, pages / mAtlasColumns), 16384u / mPageSize.y);
        mPlaneCapacity = rows * mAtlasColumns;
        mAtlasSize = mPageSize * uint2(mAtlasColumns, rows);
        mpBandAtlas = device->createTexture2D(mAtlasSize.x, mAtlasSize.y, ResourceFormat::RGBA32Float, 1, 1, nullptr,
            ResourceBindFlags::RenderTarget | ResourceBindFlags::ShaderResource);
        mpMonoAtlas = device->createTexture2D(mAtlasSize.x, mAtlasSize.y, ResourceFormat::R32Float, 1, 1, nullptr,
            ResourceBindFlags::RenderTarget | ResourceBindFlags::ShaderResource);
        mpMonoFull = device->createTexture2D(mDimensions.x, mDimensions.y, ResourceFormat::R32Float, 1, 1, nullptr,
            ResourceBindFlags::RenderTarget | ResourceBindFlags::ShaderResource);
        mpReceiverSlots = device->createTexture2D(mDimensions.x, mDimensions.y, ResourceFormat::R32Uint, 1, 1, nullptr,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        if (mpCountHits)
        {
            const uint2 cells = (mDimensions + uint2(3u)) / 4u;
            mpHitMoments = mpResources->createBuffer(size_t(cells.x) * cells.y * 12u);
            mpHitFlux = mpResources->createBuffer(size_t(mDimensions.x) * mDimensions.y * 12u);
        }
    }
    if (!mpBandOrder || capacity != mBeamCapacity)
    {
        mBeamCapacity = capacity;
        mpBandOrder = mpResources->createStructuredBuffer(8u, 3u * capacity);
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
    mpSelectPlanes->execute(context, uint3(256, 1, 1));
    context->uavBarrier(mpPlaneTable.get());
    auto identify = mpIdentifyReceivers->getRootVar();
    bindFrame(identify);
    identify["planeTable"] = mpPlaneTable;
    identify["receivers"] = mpReceivers;
    identify["outSlots"] = mpReceiverSlots;
    mpIdentifyReceivers->execute(context, uint3(mDimensions, 1));
    context->uavBarrier(mpReceiverSlots.get());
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
        count["bandInputArgs"] = mpDrawArgs;
        count["planeTable"] = mpPlaneTable;
        count["receivers"] = mpReceivers;
        count["receiverSlots"] = mpReceiverSlots;
        count["hitMoments"] = mpHitMoments;
        mpCountHits->executeIndirect(context, mpDispatchArgs.get());
        context->uavBarrier(mpHitMoments.get());
    }
    auto classify = mpClassifyBands->getRootVar();
    bindFrame(classify);
    classify["beams"] = mpBeams;
    classify["bandInputArgs"] = mpDrawArgs;
    classify["bandDrawArgs"] = mpGroupDrawArgs;
    classify["bandOrder"] = mpBandOrder;
    classify["planeTable"] = mpPlaneTable;
    classify["receivers"] = mpReceivers;
    classify["planeBounds"] = mpPlaneBounds;
    if (mpCountHits)
    {
        classify["receiverSlots"] = mpReceiverSlots;
        classify["hitMoments"] = mpHitMoments;
        classify["hitFlux"] = mpHitFlux;
    }
    mpClassifyBands->executeIndirect(context, mpDispatchArgs.get());
    context->uavBarrier(mpGroupDrawArgs.get());
    context->uavBarrier(mpBandOrder.get());
    auto finish = mpFinishBands->getRootVar();
    finish["bandDrawArgs"] = mpGroupDrawArgs;
    mpFinishBands->execute(context, uint3(1));
    context->uavBarrier(mpGroupDrawArgs.get());
    if (profile) { mTimers[4]->end(); mTimers[2]->begin(); }
    auto draw = [&](const ref<RasterPass>& pass, bool atlas, bool mono)
    {
        auto root = pass->getRootVar();
        bindFrame(root);
        root["beams"] = mpBeams;
        root["bandOrder"] = mpBandOrder;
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
    }
    if (profile) { mTimers[2]->end(); mTimers[3]->begin(); }
    auto resolve = mpResolveBands->getRootVar();
    bindFrame(resolve);
    resolve["bandAtlas"] = mpBandAtlas;
    resolve["monoAtlas"] = mpMonoAtlas;
    resolve["monoFull"] = mpMonoFull;
    resolve["bandInputArgs"] = mpGroupDrawArgs;
    resolve["bandSampler"] = mpBandSampler;
    resolve["outputFlux"] = flux;
    resolve["receiverSlots"] = mpReceiverSlots;
    if (mpCountHits)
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

void CausticScanline::execute(RenderContext* context, const ref<Buffer>& beams, const ref<Buffer>& drawArgs,
                             const ref<Texture>& flux, bool profile)
{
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
        if (mDiagnostics) mpStats = mpResources->createStructuredBuffer(4u, size.y * kStatsStride);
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
    mpDrawArgs = drawArgs;
    if (mpBandRaster) allocateBands(capacity);

    if (profile) { mTimers[0]->begin(); mTimers[1]->begin(); }
    context->clearUAV(flux->getUAV().get(), float4(0.f));
    if (mpBandRaster)
    {
        context->clearUAV(mpPlaneVotes->getUAV().get(), uint4(0u));
        context->uavBarrier(mpPlaneVotes.get());
        context->clearUAV(mpPlaneBounds->getUAV().get(), uint4(0u));
        context->uavBarrier(mpPlaneBounds.get());
        context->clearRtv(mpBandAtlas->getRTV().get(), float4(0.f));
        context->clearRtv(mpMonoAtlas->getRTV().get(), float4(0.f));
        context->clearRtv(mpMonoFull->getRTV().get(), float4(0.f));
        if (mpCountHits)
        {
            context->clearUAV(mpHitMoments->getUAV().get(), uint4(0u));
            context->clearUAV(mpHitFlux->getUAV().get(), uint4(0u));
            context->uavBarrier(mpHitFlux.get());
            context->uavBarrier(mpHitMoments.get());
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
    for (size_t i = 0; i < (mpScatter || mpResolveBands ? mTimers.size() : mpResolve ? 4u : 3u); ++i) mTimers[i]->resolve();
    if (mpClassifyGroups) mTimers[4]->resolve();
}

nlohmann::ordered_json CausticScanline::timings() const
{
    return {{"totalMs", mTimers[0]->getElapsedTime()}, {"receiversAndClearMs", mTimers[1]->getElapsedTime()},
        {"scatterMs", mTimers[2]->getElapsedTime()}, {"scanMs", mpResolve || mpResolveBands ? mTimers[3]->getElapsedTime() : 0.},
        {"endpointMs", mpScatter ? mTimers[4]->getElapsedTime() : 0.},
        {"groupingMs", mpClassifyGroups || mpClassifyBands ? mTimers[4]->getElapsedTime() : 0.}};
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
        report["prefilteredTwoPixelGrid"] = mMode == 12u;
        report["bufferBytes"] = report["bufferBytes"].get<uint64_t>() + bytes(mpBandOrder) + bytes(mpPlaneTable) +
            bytes(mpPlaneVotes) + bytes(mpPlaneBounds) + bytes(mpHitMoments) + bytes(mpHitFlux) +
            report["atlasBytes"].get<uint64_t>() + uint64_t(mDimensions.x) * mDimensions.y * 8u;
        if (mpCountHits && mDiagnostics)
        {
            report["fullPointDeposits"] = args[8];
            report["partialPointDeposits"] = args[9];
        }
    }
    if (mDiagnostics)
    {
        const auto counts = context->readBuffer<uint32_t>(mpStats.get());
        const auto flags = drawn && mpBeamFlags ? context->readBuffer<uint32_t>(mpBeamFlags.get(), 0u, drawn) : std::vector<uint32_t>{};
        uint64_t intervals = 0, endpoints = 0, covered = 0, rows = 0, rasterPixels = 0, scannedBeams = 0, rasterBeams = 0;
        for (size_t i = 0; i < counts.size(); i += kStatsStride)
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
        report["scannedBeams"] = scannedBeams;
        if (mpBeamFlags) report["directBeams"] = rasterBeams;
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
