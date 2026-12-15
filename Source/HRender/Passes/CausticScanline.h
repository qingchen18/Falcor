#pragma once

#include "Core/API/GpuTimer.h"
#include "Core/Pass/RasterPass.h"
#include "Pipeline/ResourceManager.h"
#include <array>
#include <vector>
#include <nlohmann/json.hpp>

namespace hrender
{
class CausticScanline
{
public:
    static constexpr uint32_t kLinePyramidMode = 48u;
    CausticScanline(const ResourceManager::SharedPtr& resources, uint32_t mode, uint32_t statisticsMode);
    void prepareLinePyramid(Falcor::RenderContext* context, bool profile, bool fresnelReflection = false);
    void execute(Falcor::RenderContext* context, const Falcor::ref<Falcor::Buffer>& beams,
                 const Falcor::ref<Falcor::Buffer>& drawArgs, const Falcor::ref<Falcor::Texture>& flux, bool profile,
                 const Falcor::ref<Falcor::Buffer>& filmBeams, const Falcor::ref<Falcor::Buffer>& pathFolds, float beamScale,
                 bool fresnelReflection = false);
    const Falcor::ref<Falcor::Buffer>& sslpmMeta() const { return mpSslpmMeta; }
    const Falcor::ref<Falcor::Buffer>& sslpmArea() const { return mpSslpmArea; }
    const Falcor::ref<Falcor::Buffer>& sslpmSheetControl() const { return mpSslpmSheetControl; }
    const Falcor::ref<Falcor::Buffer>& sslpmSheets() const { return mpSslpmSheets; }
    void resolveTimers();
    nlohmann::ordered_json timings() const;
    nlohmann::ordered_json statistics(Falcor::RenderContext* context) const;

private:
    void bindFrame(const Falcor::ShaderVar& root) const;
    void allocateBands(uint32_t capacity);
    void renderBands(Falcor::RenderContext* context, const Falcor::ref<Falcor::Texture>& flux, bool profile);
    void renderImpactPyramid(Falcor::RenderContext* context, const Falcor::ref<Falcor::Texture>& flux, bool profile);
    void renderLinePyramid(Falcor::RenderContext* context, const Falcor::ref<Falcor::Texture>& flux, bool profile);
    void bindSslpm(const Falcor::ShaderVar& root, uint32_t currentLevel = 0u) const;
    void scanOpticalSpans(Falcor::RenderContext* context, const Falcor::ref<Falcor::Texture>& flux, bool profile);

    ResourceManager::SharedPtr mpResources;
    uint32_t mMode;
    bool mDiagnostics, mFragmentMap, mNativeAtomic = false;
    Falcor::uint2 mDimensions = {};
    Falcor::ref<Falcor::ComputePass> mpBuildReceivers, mpJoinRuns, mpPrepareDispatch, mpScatter, mpResolve;
    Falcor::ref<Falcor::RasterPass> mpRaster;
    Falcor::ref<Falcor::Fbo> mpFbo;
    Falcor::ref<Falcor::Buffer> mpReceivers, mpDifferences, mpStats, mpBeamFlags, mpBeams, mpDrawArgs;
    Falcor::ref<Falcor::Buffer> mpRunBounds, mpDispatchArgs;
    Falcor::ref<Falcor::ComputePass> mpClassifyGroups, mpCombineGroups;
    Falcor::ref<Falcor::Buffer> mpGroupKeys, mpGroupOwners, mpGroupOrder, mpGroupMoments, mpGroupDrawArgs;
    Falcor::ref<Falcor::ComputePass> mpAllocateTiles, mpFillTiles, mpGatherTiles;
    Falcor::ref<Falcor::Buffer> mpTileCounts, mpTileStarts, mpTileCursors, mpTileList;
    Falcor::ref<Falcor::ComputePass> mpSelectPlanes, mpIdentifyReceivers, mpClassifyBands, mpFinishBands, mpResolveBands;
    Falcor::ref<Falcor::RasterPass> mpBandRaster, mpSharedRaster;
    Falcor::ref<Falcor::Buffer> mpPlaneVotes, mpPlaneTable, mpBandOrder, mpPlaneBounds;
    Falcor::ref<Falcor::Texture> mpBandAtlas, mpReceiverSlots, mpMonoAtlas, mpMonoFull;
    Falcor::ref<Falcor::ComputePass> mpCountHits, mpPoolPilot;
    Falcor::ref<Falcor::ComputePass> mpPoolField, mpSplitField, mpGatherField, mpMarkFieldTiles;
    Falcor::ref<Falcor::Texture> mpFieldSupport, mpFieldPixels, mpFieldWeights, mpFieldNodes, mpFieldTiles;
    Falcor::ref<Falcor::RasterPass> mpFieldProbe;
    Falcor::ref<Falcor::Fbo> mpFieldProbeFbo;
    std::array<Falcor::ref<Falcor::Texture>, 2> mpFieldProbeFlux;
    uint32_t mFieldPitch = 0;
    Falcor::ref<Falcor::Texture> mpPilotTrust;
    Falcor::ref<Falcor::Buffer> mpHitMoments, mpHitFlux, mpImpactPixels;
    Falcor::ref<Falcor::Buffer> mpFilmBeams, mpSharedBeams, mpPathFolds;
    struct ImpactLevel { Falcor::uint2 dimensions; uint32_t offset; };
    std::vector<ImpactLevel> mImpactLevels;
    Falcor::ref<Falcor::ComputePass> mpInitImpactCells, mpBinImpacts, mpMergeImpactCells, mpResolveImpactCells;
    Falcor::ref<Falcor::Buffer> mpImpactCells, mpPyramidMoments, mpImpactCounters;
    std::array<Falcor::uint2, 7> mSslpmDims = {};
    std::array<uint32_t, 7> mSslpmOffsets = {};
    uint32_t mSslpmTotalCells = 0u;
    bool mSslpmFresnelReflection = false;
    bool mSslpmGeometryPrepared = false;
    bool mSslpmPreparedSplit = false;
    Falcor::uint2 mSslpmPilotDim = {}, mSslpmTileDim = {};
    Falcor::ref<Falcor::ComputePass> mpInitSslpmLeaves, mpBuildSslpmCoarse, mpMarkSslpmHomog, mpCountSslpmPilot, mpSmoothSslpmPilot, mpSmoothSslpmSheetPilot;
    Falcor::ref<Falcor::ComputePass> mpClearSslpmSheets, mpClearSslpmDirtyRgb, mpClearSslpmDirtySheets;
    Falcor::ref<Falcor::ComputePass> mpDiscoverSslpmSheets, mpFinalizeSslpmSheets, mpMarkSslpmSheetBlocks, mpSmoothSslpmSheets;
    Falcor::ref<Falcor::ComputePass> mpScatterSslpmBeams, mpSmoothSslpmCoarse, mpResolveSslpm;
    Falcor::ref<Falcor::Buffer> mpSslpmAuxArgs, mpSslpmActiveTiles;
    Falcor::ref<Falcor::Buffer> mpSslpmMeta, mpSslpmArea, mpSslpmMonoFlux, mpSslpmFlux, mpSslpmPilotMoments, mpSslpmCoarseIrrad;
    Falcor::ref<Falcor::Buffer> mpSslpmSheetControl, mpSslpmSheets, mpSslpmSheetMonoFlux, mpSslpmSheetFlux, mpSslpmSheetCoarseIrrad;
    Falcor::ref<Falcor::Buffer> mpSslpmSheetPilotMoments, mpSslpmSheetPilotSmooth;
    Falcor::ref<Falcor::Texture> mpSslpmPilotSmooth, mpSslpmDummyFloat4;
    Falcor::ref<Falcor::Texture> mpSslpmDummyUint2;
    Falcor::ref<Falcor::ComputePass> mpBuildCellMasks, mpAccumulateCells;
    Falcor::ref<Falcor::Buffer> mpCellMasks, mpCellFlux;
    uint32_t mSpanDirections = 0, mSpanCapacity = 0, mSpanRowCapacity = 0;
    bool mResetSpanCoefficients = true;
    std::array<Falcor::ref<Falcor::GpuTimer>, 3> mSpanTimers;
    Falcor::ref<Falcor::ComputePass> mpPrepareSpanCharts, mpScatterSpans, mpScheduleRows, mpFinishSpanSchedule, mpScanSpans;
    Falcor::ref<Falcor::Buffer> mpSpanPlaneKeys, mpSpanCharts, mpSpanRowBounds, mpSpanRows, mpSpanControl, mpSpanCoefficients;
    float mBeamScale = 1.f;
    Falcor::ref<Falcor::Sampler> mpBandSampler;
    Falcor::uint2 mPageSize = {}, mAtlasSize = {};
    uint32_t mAtlasColumns = 0, mPlaneCapacity = 0, mBeamCapacity = 0;
    std::array<Falcor::ref<Falcor::GpuTimer>, 5> mTimers;
};
}
