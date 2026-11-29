#pragma once

#include "Core/API/GpuTimer.h"
#include "Core/Pass/RasterPass.h"
#include "Pipeline/ResourceManager.h"
#include <array>
#include <nlohmann/json.hpp>

namespace hrender
{
class CausticScanline
{
public:
    CausticScanline(const ResourceManager::SharedPtr& resources, uint32_t mode, bool diagnostics);
    void execute(Falcor::RenderContext* context, const Falcor::ref<Falcor::Buffer>& beams,
                 const Falcor::ref<Falcor::Buffer>& drawArgs, const Falcor::ref<Falcor::Texture>& flux, bool profile);
    void resolveTimers();
    nlohmann::ordered_json timings() const;
    nlohmann::ordered_json statistics(Falcor::RenderContext* context) const;

private:
    void bindFrame(const Falcor::ShaderVar& root) const;
    void allocateBands(uint32_t capacity);
    void renderBands(Falcor::RenderContext* context, const Falcor::ref<Falcor::Texture>& flux, bool profile);

    ResourceManager::SharedPtr mpResources;
    uint32_t mMode;
    bool mDiagnostics, mNativeAtomic = false;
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
    Falcor::ref<Falcor::RasterPass> mpBandRaster;
    Falcor::ref<Falcor::Buffer> mpPlaneVotes, mpPlaneTable, mpBandOrder, mpPlaneBounds;
    Falcor::ref<Falcor::Texture> mpBandAtlas, mpReceiverSlots, mpMonoAtlas, mpMonoFull;
    Falcor::ref<Falcor::ComputePass> mpCountHits;
    Falcor::ref<Falcor::Buffer> mpHitMoments, mpHitFlux;
    Falcor::ref<Falcor::Sampler> mpBandSampler;
    Falcor::uint2 mPageSize = {}, mAtlasSize = {};
    uint32_t mAtlasColumns = 0, mPlaneCapacity = 0, mBeamCapacity = 0;
    std::array<Falcor::ref<Falcor::GpuTimer>, 5> mTimers;
};
}
