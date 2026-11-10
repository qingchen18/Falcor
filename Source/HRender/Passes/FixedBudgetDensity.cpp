#include "FixedBudgetDensity.h"
#include <algorithm>
#include <cmath>
#include <fstream>

using namespace Falcor;
namespace hrender
{
namespace
{
constexpr uint32_t kBinSlots = 524288;
constexpr uint32_t kTileSide = 4;
constexpr uint32_t kCompactTileWidth = 8;
constexpr uint32_t kGroupStride = 32;
constexpr uint32_t kProbeValues = 7;
constexpr char kBins[] = "HRender/Shaders/SSPMRealtime/FixedBudgetBins.cs.slang";
constexpr char kTiles[] = "HRender/Shaders/SSPMRealtime/FixedBudgetTiles.cs.slang";
constexpr char kCompact[] = "HRender/Shaders/SSPMRealtime/FixedBudgetCompact.cs.slang";
}

FixedBudgetDensity::FixedBudgetDensity(const ResourceManager::SharedPtr& resources, const Settings& settings)
    : mpResources(resources), mSettings(settings), mPrefixSum(resources->getDevice())
{
    auto device = resources->getDevice();
    auto pass = [&](const char* file, const char* entry)
    {
        ProgramDesc desc;
        desc.addShaderLibrary(file).csEntry(entry);
        desc.setShaderModel(ShaderModel::SM6_6);
        DefineList defines;
        defines.add("DENSITY_COOPERATIVE", settings.cooperative ? "1" : "0");
        defines.add("DENSITY_PACKED", settings.index == 2 ? "1" : "0");
        defines.add("DENSITY_MOMENTS", settings.index && settings.mode != 1 ? "1" : "0");
        defines.add("DENSITY_COMPACT_PROBE", settings.index && settings.mode == 3 ? "1" : "0");
        defines.add("DENSITY_POOL", settings.pool ? "1" : "0");
        defines.add("REALTIME_COMPACT_RECORDS", settings.compactRecords ? "1" : "0");
        defines.add("DENSITY_ADAPTIVE", settings.adaptiveCaustic ? "1" : "0");
        return ComputePass::create(device, desc, defines);
    };
    mpArgsPass = pass(kBins, "prepareArgs");
    mpCount = pass(kBins, "countBins");
    mpScatter = pass(kBins, "scatterBins");
    mpSummaryArgs = pass(kBins, "prepareSummaryArgs");
    mpSummarize = pass(kBins, "summarizeBins");
    mpBinTimer = GpuTimer::create(device);
    if (settings.index)
        mpGather = pass(kCompact, settings.mode == 3 ? "probeCompact" : "gatherCompact");
    else
    {
        mpTile = pass(kTiles, "prepareTiles");
        mpGather = pass(kTiles, settings.mode == 3 ? "probeTiles" : "gatherTiles");
        mpTileTimer = GpuTimer::create(device);
    }
}

float FixedBudgetDensity::sceneRadiusScale(const float3& extent, float radiusC, float radiusG) const
{
    if (!mSettings.index) return 1.f;
    const double x = extent.x, y = extent.y, z = extent.z;
    const double projectedArea = std::max({x * y, y * z, z * x});
    const double stepC = double(radiusC) * mSettings.cellScale, stepG = double(radiusG) * mSettings.cellScale;
    // Reserve half the hash for other orientations, overlapping surfaces and
    // open-addressing slack. This is a scene-scale estimate, not a capacity proof.
    const double planarCells = projectedArea * (1. / (stepC * stepC) + 1. / (stepG * stepG));
    return float(std::max(1., std::sqrt(planarCells / (0.5 * kBinSlots))));
}

void FixedBudgetDensity::allocate(uint32_t photonCapacity)
{
    const auto size = mpResources->getScreenSize();
    const uint32_t pixels = size.x * size.y;
    mPhotonCapacity = photonCapacity;
    mAllocatedBytes = 0;
    auto buffer = [&](uint32_t stride, uint32_t count)
    {
        mAllocatedBytes += uint64_t(stride) * count;
        return mpResources->createStructuredBuffer(stride, count);
    };
    mpArgs = mpResources->createBuffer(24, ResourceBindFlags::UnorderedAccess | ResourceBindFlags::IndirectArg);
    mAllocatedBytes += mpArgs->getSize();
    mpKeys = buffer(8, kBinSlots);
    mpOffsets = buffer(4, kBinSlots + 1);
    mpMaxFlux = buffer(4, kBinSlots);
    mpAssignments = buffer(8, photonCapacity);
    mpOrder = buffer(4, photonCapacity);
    mpCdf = buffer(4, photonCapacity);
    mpBins = buffer(112, kBinSlots);
    mpActiveBins = buffer(4, kBinSlots);
    if (mSettings.index)
    {
        if (mSettings.mode != 1) mpMoments = buffer(12, kBinSlots * 9);
        if (mSettings.index == 2)
        {
            mpParentKeys = buffer(8, kBinSlots);
            mpParentMasks = buffer(4, kBinSlots);
            mpParentChildren = buffer(4, kBinSlots * 8);
        }
    }
    else
    {
        mpGroupIndex = buffer(4, pixels * 2);
        mpGroups = buffer(kGroupStride, std::min(pixels * 2, std::max(2048u, pixels * 3 / 4)) * 2);
        mpChoices = buffer(16, std::max(1024u, pixels * 8));
    }
    mpTotals = buffer(4, 6);
    if (mSettings.mode == 3) mpProbe = buffer(16, kProbeValues * mSettings.roi.z * mSettings.roi.w);
}

void FixedBudgetDensity::bind(const ShaderVar& var) const
{
    if (var.hasMember("QualityCB"))
    {
        auto cb = var["QualityCB"];
        cb["screenDim"] = mpResources->getScreenSize();
        cb["capacity"] = mPhotonCapacity;
        cb["radiusC"] = mRadiusC;
        cb["radiusG"] = mRadiusG;
    }
    if (var.hasMember("DensityCB"))
    {
        auto cb = var["DensityCB"];
        cb["densityMode"] = mSettings.mode;
        cb["densitySamples"] = mSettings.samples;
        cb["densityCellScale"] = mSettings.cellScale;
        cb["densityGroupCapacity"] = mpGroups ? mpGroups->getElementCount() / 2 : 0;
        cb["densityChoiceCapacity"] = mpChoices ? mpChoices->getElementCount() : 0;
        const uint32_t tileWidth = mSettings.index ? kCompactTileWidth : kTileSide;
        cb["densityTileOrigin"] = uint2(mSettings.roi.x / tileWidth, mSettings.roi.y / kTileSide);
        cb["densityRoi"] = mSettings.roi;
    }
    auto resource = [&](const char* name, const ref<Buffer>& buffer) { if (var.hasMember(name)) var[name] = buffer; };
    resource("gPhotons", mpPhotons);
    resource("gTerminals", mpTerminals);
    resource("gCounters", mpCounters);
    resource("gFailure", mpFailure);
    resource("gArgs", mpArgs);
    resource("gBinKeys", mpKeys);
    resource("gOffsets", mpOffsets);
    resource("gMaxFlux", mpMaxFlux);
    resource("gAssignments", mpAssignments);
    resource("gOrder", mpOrder);
    resource("gPhotonCdf", mpCdf);
    resource("gBins", mpBins);
    resource("gActiveBins", mpActiveBins);
    resource("gMoments", mpMoments);
    resource("gParentKeys", mpParentKeys);
    resource("gParentMasks", mpParentMasks);
    resource("gParentChildren", mpParentChildren);
    resource("gGroupIndex", mpGroupIndex);
    resource("gGroups", mpGroups);
    resource("gChoices", mpChoices);
    resource("gTotals", mpTotals);
    resource("gProbe", mpProbe);
}

void FixedBudgetDensity::build(RenderContext* context, const ref<Buffer>& photons, const ref<Buffer>& terminals,
    const ref<Buffer>& counters, const ref<Buffer>& failure, float radiusC, float radiusG)
{
    mpPhotons = photons;
    mpTerminals = terminals;
    mpCounters = counters;
    mpFailure = failure;
    mRadiusC = radiusC;
    mRadiusG = radiusG;
    mpBinTimer->begin();
    for (const auto& buffer : {mpKeys, mpOffsets, mpMaxFlux, mpTotals})
        context->clearUAV(buffer->getUAV().get(), uint4(0));
    if (mpParentKeys)
    {
        context->clearUAV(mpParentKeys->getUAV().get(), uint4(0));
        context->clearUAV(mpParentMasks->getUAV().get(), uint4(0));
    }
    bind(mpArgsPass->getRootVar());
    mpArgsPass->execute(context, 1, 1);
    bind(mpCount->getRootVar());
    mpCount->executeIndirect(context, mpArgs.get());
    mPrefixSum.execute(context, mpOffsets, kBinSlots + 1);
    bind(mpScatter->getRootVar());
    mpScatter->executeIndirect(context, mpArgs.get());
    bind(mpSummaryArgs->getRootVar());
    mpSummaryArgs->execute(context, 1, 1);
    bind(mpSummarize->getRootVar());
    mpSummarize->executeIndirect(context, mpArgs.get(), 12);
    mpBinTimer->end();
    mpBinTimer->resolve();

    if (!mpTile) return;
    mpTileTimer->begin();
    bind(mpTile->getRootVar());
    const auto size = mpResources->getScreenSize();
    const auto roi = mSettings.roi;
    const uint32_t w = mSettings.mode == 3 ? roi.x % kTileSide + roi.z : size.x;
    const uint32_t h = mSettings.mode == 3 ? roi.y % kTileSide + roi.w : size.y;
    mpTile->execute(context, w, h, 2);
    mpTileTimer->end();
    mpTileTimer->resolve();
}

void FixedBudgetDensity::gather(RenderContext* context, uint32_t seed, uint32_t epoch, const ref<Buffer>& queryStatus,
    const ref<Texture>& caustic, const ref<Texture>& global)
{
    auto var = mpGather->getRootVar();
    bind(var);
    var["QualityCB"]["seed"] = seed;
    var["QualityCB"]["epoch"] = epoch;
    auto compactDispatch = [&](uint32_t width, uint32_t height, uint32_t layers)
    {
        const auto tiles = div_round_up(uint2(width, height), uint2(kCompactTileWidth, kTileSide));
        mpGather->execute(context, tiles.x * 32u, tiles.y, layers);
    };
    if (mSettings.mode == 3)
    {
        const auto roi = mSettings.roi;
        if (mSettings.index)
            compactDispatch(roi.x % kCompactTileWidth + roi.z, roi.y % kTileSide + roi.w, 1);
        else mpGather->execute(context, roi.z, roi.w);
        return;
    }
    var["gQueryStatus"] = queryStatus;
    var["gCaustic"] = caustic;
    var["gGlobal"] = global;
    const auto size = mpResources->getScreenSize();
    if (mSettings.index)
    {
        const auto roi = mSettings.roi;
        const uint32_t w = roi.z ? roi.x % kCompactTileWidth + roi.z : size.x;
        const uint32_t h = roi.w ? roi.y % kTileSide + roi.w : size.y;
        compactDispatch(w, h, 2);
    }
    else mpGather->execute(context, size.x, size.y, 2);
}

void FixedBudgetDensity::appendTimings(nlohmann::ordered_json& frame) const
{
    frame["binBuildMs"] = mpBinTimer->getElapsedTime();
    frame["tileBuildMs"] = mpTileTimer ? mpTileTimer->getElapsedTime() : 0.;
}

nlohmann::ordered_json FixedBudgetDensity::readReport(RenderContext* context) const
{
    const auto totals = context->readBuffer<uint32_t>(mpTotals.get());
    const auto indexed = context->readBuffer<uint32_t>(mpOffsets.get(), kBinSlots, 1).front();
    const uint32_t groupCapacity = mpGroups ? mpGroups->getElementCount() / 2 : 0;
    const uint32_t groups = std::min(totals[0], groupCapacity);
    auto tail = nlohmann::ordered_json::array();
    auto shared = nlohmann::ordered_json::array();
    if (groups)
    {
        const auto data = context->readBuffer<uint32_t>(mpGroups.get(), 0, groups * 2 * (kGroupStride / sizeof(uint32_t)));
        for (uint32_t component = 0; component < 2; ++component)
        {
            std::vector<uint32_t> counts;
            counts.reserve(groups);
            uint32_t withLowerBound = 0;
            for (uint32_t i = 0; i < groups; ++i)
            {
                const size_t address = (i * 2 + component) * (kGroupStride / sizeof(uint32_t));
                counts.push_back(data[address + 2]);
                if ((data[address + 4] | data[address + 5] | data[address + 6]) & 0x7fffffffu) ++withLowerBound;
            }
            const auto p95 = counts.begin() + ((counts.size() - 1) * 95) / 100;
            std::nth_element(counts.begin(), p95, counts.end());
            tail.push_back(*p95);
            shared.push_back(withLowerBound);
        }
    }
    return {{"mode", mSettings.mode}, {"index", mSettings.index}, {"samplesPerComponent", mSettings.samples}, {"cellScale", mSettings.cellScale},
        {"cooperative", mSettings.cooperative}, {"proposalPool", mSettings.pool},
        {"adaptiveCaustic", mSettings.adaptiveCaustic}, {"earlyDiffuseRoulette", mSettings.earlyRoulette},
        {"radiusC", mRadiusC}, {"radiusG", mRadiusG},
        {"roiXYWH", {mSettings.roi.x, mSettings.roi.y, mSettings.roi.z, mSettings.roi.w}},
        {"gatherTimingRoi", mSettings.mode != 3 && mSettings.roi.z != 0}, {"indexedPhotons", indexed},
        {"receiverGroups", totals[0]}, {"rangeReferences", totals[1]}, {"maxCandidatePhotons", totals[2]},
        {"receiverGroupCapacity", groupCapacity}, {"rangeReferenceCapacity", mpChoices ? mpChoices->getElementCount() : 0},
        {"occupiedParents", totals[5]}, {"planarMoments", bool(mpMoments)},
        {"occupiedBins", totals[3]}, {"maxPhotonsInBin", totals[4]}, {"candidateP95CausticGlobal", tail},
        {"sharedLowerGroupsCausticGlobal", shared},
        {"allocatedBytes", mAllocatedBytes}, {"probeFloat4sPerPixel", kProbeValues}};
}

void FixedBudgetDensity::writeProbe(RenderContext* context, const std::filesystem::path& directory) const
{
    std::filesystem::create_directories(directory);
    auto path = directory / "density-probe.bin";
    if (std::filesystem::exists(path)) FALCOR_THROW("Density probe requires a new output file");
    const auto bytes = mpResources->readBuffer(context, mpProbe);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    file.close();
    if (!file) FALCOR_THROW("Failed to write paired density probe");
}
} // namespace hrender
