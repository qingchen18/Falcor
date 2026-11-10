#pragma once
#include "Pipeline/ResourceManager.h"
#include "Core/API/GpuTimer.h"
#include "Core/Pass/ComputePass.h"
#include "Utils/Algorithm/PrefixSum.h"
#include <filesystem>
#include <nlohmann/json.hpp>

namespace hrender
{
class FixedBudgetDensity
{
public:
    struct Settings
    {
        uint32_t mode = 0; // 1 importance, 2 shared residual, 3 paired exact ROI probe
        uint32_t samples = 32;
        uint32_t index = 0; // 0 S1 lists, 1 local sparse grid, 2 Morton-ordered child directory
        float cellScale = .5f;
        bool cooperative = false;
        bool pool = false;
        bool compactRecords = false; // Keep the capture schema for paired CPU validation.
        bool adaptiveCaustic = false;
        bool earlyRoulette = false;
        Falcor::uint4 roi = {};
    };

    FixedBudgetDensity(const ResourceManager::SharedPtr&, const Settings&);
    float sceneRadiusScale(const Falcor::float3& extent, float radiusC, float radiusG) const;
    void allocate(uint32_t photonCapacity);
    void build(Falcor::RenderContext*, const Falcor::ref<Falcor::Buffer>& photons, const Falcor::ref<Falcor::Buffer>& terminals,
        const Falcor::ref<Falcor::Buffer>& counters, const Falcor::ref<Falcor::Buffer>& failure, float radiusC, float radiusG);
    void gather(Falcor::RenderContext*, uint32_t seed, uint32_t epoch, const Falcor::ref<Falcor::Buffer>& queryStatus,
        const Falcor::ref<Falcor::Texture>& caustic, const Falcor::ref<Falcor::Texture>& global);
    void appendTimings(nlohmann::ordered_json& frame) const;
    nlohmann::ordered_json readReport(Falcor::RenderContext*) const;
    void writeProbe(Falcor::RenderContext*, const std::filesystem::path& directory) const;

private:
    void bind(const Falcor::ShaderVar&) const;

    ResourceManager::SharedPtr mpResources;
    Settings mSettings;
    Falcor::PrefixSum mPrefixSum;
    Falcor::ref<Falcor::ComputePass> mpArgsPass, mpCount, mpScatter, mpSummaryArgs, mpSummarize, mpTile, mpGather;
    Falcor::ref<Falcor::Buffer> mpArgs, mpKeys, mpOffsets, mpMaxFlux, mpAssignments, mpOrder, mpCdf, mpBins, mpActiveBins;
    Falcor::ref<Falcor::Buffer> mpMoments, mpParentKeys, mpParentMasks, mpParentChildren;
    Falcor::ref<Falcor::Buffer> mpGroupIndex, mpGroups, mpChoices, mpTotals, mpProbe;
    Falcor::ref<Falcor::Buffer> mpPhotons, mpTerminals, mpCounters, mpFailure;
    Falcor::ref<Falcor::GpuTimer> mpBinTimer, mpTileTimer;
    uint32_t mPhotonCapacity = 0;
    uint64_t mAllocatedBytes = 0;
    float mRadiusC = 0.f, mRadiusG = 0.f;
};
} // namespace hrender
