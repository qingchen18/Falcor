#pragma once
#include "Pipeline/RenderPass.h"
#include "Core/API/GpuTimer.h"
#include "ReceiverPatches.h"
#include <array>
#include <vector>

namespace hrender
{
/** Two-fold cross-fitted irradiance. Both earlier SSPM implementations remain available. */
class AdaptiveSSPMV6 final : public RenderPass
{
public:
    struct Settings
    {
        uint32_t photonCount = 3000000;
        uint32_t maxBounces = 10;
        uint32_t randomSeed = 1337;
        uint32_t minRadius = 1;
        uint32_t maxRadius = 7;
        uint32_t targetPhotons = 24;
        float normalThreshold = .9f;
        float planeTolerance = .25f;
        float roughnessCutoff = .5f;
        float emissiveScale = 1.f;
        bool enableGlobal = true;
        bool enableCaustic = true;
        bool regenerateEveryFrame = false;
        bool opaqueFastPath = false;
        bool crossfitBandwidth = true;
        bool coverageEnabled = true;
        bool auxiliaryCellAggregation = false;
        uint32_t activeBinCapacity = ReceiverPatches::kMaxBins;
    };
    struct SourceAllocation
    {
        int32_t source; // -(analytic ID + 1), or emissive triangle ID + 1.
        uint32_t fold0;
        uint32_t fold1;
    };
    struct Statistics
    {
        uint64_t generatedFrames = 0;
        uint64_t kernelExecutions = 0;
        uint64_t frameSinceReset = 0;
        uint32_t allocatedPhotons = 0;
        uint32_t dispatchedPhotons = 0;
        uint32_t analyticPhotons = 0;
        uint32_t emissivePhotons = 0;
        uint32_t analyticPhotonsFold0 = 0;
        uint32_t analyticPhotonsFold1 = 0;
        uint32_t emissivePhotonsFold0 = 0;
        uint32_t emissivePhotonsFold1 = 0;
        uint32_t activeAnalyticLights = 0;
        uint32_t activeEmissiveTriangles = 0;
        uint32_t launchedPhotons = 0;
        uint32_t eligiblePhotons = 0;
        uint32_t causticHits = 0;
        uint32_t globalHits = 0;
        uint32_t screenDeposits = 0;
        uint32_t invalidProjection = 0;
        uint32_t invalidSample = 0;
        uint32_t geometryRejected = 0;
        uint32_t zeroPowerPhotons = 0;
        uint32_t depositsBeforeTermination = 0;
        uint32_t auxActivePatches = 0;
        uint32_t auxNodes = 0;
        uint32_t auxPatchOverflow = 0;
        uint32_t auxNodeOverflow = 0;
        uint32_t auxDeposits = 0;
        uint32_t auxInvalidPatches = 0;
        uint32_t auxPhysicalDeposits = 0;
        uint32_t auxAllPassEvents = 0;
        uint32_t auxMixedEvents = 0;
        uint32_t auxUniqueBins = 0;
        uint32_t auxFallbackCells = 0;
        uint32_t auxFallbackPhotonEvents = 0;
        uint32_t auxBinReservations = 0;
        uint32_t auxBinOverflow = 0;
        uint32_t auxAllFailEvents = 0;
        double generationMs = 0.;
        double resolveMs = 0.;
        double kernelMs = 0.;
        double composeMs = 0.;
        bool gpuCountersRead = false;
        bool timingsValid = false;
        bool cachedKernel = false;
    };
    AdaptiveSSPMV6();
    explicit AdaptiveSSPMV6(const Settings& settings);
    bool initialize(Falcor::RenderContext* context, const ResourceManager::SharedPtr& resources) override;
    void execute(Falcor::RenderContext* context) override;
    void setScene(const Falcor::ref<Falcor::Scene>& scene) override;
    void resize(uint32_t width, uint32_t height) override;
    void refresh() override;
    void setSettings(const Settings& settings);
    const Settings& getSettings() const { return mSettings; }
    const Statistics& getStats() const { return mStatistics; }
    const std::vector<SourceAllocation>& getSourceAllocations() const { return mSourceAllocations; }
    /** Synchronizes diagnostic counters and timestamps only when explicitly requested. */
    void readbackStats(Falcor::RenderContext* context);
    void renderUI(Falcor::Gui::Widgets& widget);

private:
    void createPrograms();
    void createScreenBuffers();
    void createLightSamples(Falcor::RenderContext* context);
    void generate(Falcor::RenderContext* context);
    void resolve(Falcor::RenderContext* context);
    void reconstruct(Falcor::RenderContext* context);
    void compose(Falcor::RenderContext* context);
    Settings mSettings;
    Statistics mStatistics;
    std::vector<SourceAllocation> mSourceAllocations;
    ReceiverPatches mReceiverPatches;
    Falcor::ref<Falcor::SampleGenerator> mpSampleGenerator;
    Falcor::ref<Falcor::Program> mpGenerateProgram;
    Falcor::ref<Falcor::RtProgramVars> mpGenerateVars;
    Falcor::ref<Falcor::ComputePass> mpResolve;
    Falcor::ref<Falcor::ComputePass> mpSurface;
    Falcor::ref<Falcor::ComputePass> mpCompose;
    Falcor::ref<Falcor::Buffer> mpCausticBits;
    Falcor::ref<Falcor::Buffer> mpGlobalBits;
    Falcor::ref<Falcor::Buffer> mpCounters;
    Falcor::ref<Falcor::Texture> mpLightSamples;
    Falcor::ref<Falcor::Buffer> mpAnalyticQuotas;
    Falcor::ref<Falcor::Buffer> mpEmissiveQuotas;
    std::array<Falcor::ref<Falcor::GpuTimer>, 4> mTimers;
    std::array<bool, 4> mTimerPending = {};
    Falcor::uint2 mDispatch = {1, 1};
    bool mProgramsDirty = true;
    bool mLightsDirty = true;
    bool mGeneratePending = true;
};
}
