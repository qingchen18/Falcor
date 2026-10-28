#pragma once
#include "Pipeline/RenderPass.h"
#include <array>

namespace hrender
{
/** Desktop port of the old screen-space photon mapper; independent of photon AS. */
class SSPM final : public RenderPass
{
public:
    struct Settings
    {
        uint32_t photonCount = 3000000;
        uint32_t maxBounces = 10;
        uint32_t randomSeed = 1337;
        uint32_t samplingMode = 1; // 0: Falcor 9 native, 1: local legacy importance, 2: reference diagnostic.
        float rejectionProbability = 0.3f;
        float roughnessCutoff = 0.5f;
        float depthTolerance = 0.0001f;
        float emissiveScale = 1.f;
        float globalRadius = 0.09f;
        float causticRadius = 0.01f;
        bool enableGlobal = true;
        bool enableCaustic = true;
        bool regenerateEveryFrame = false;
        bool useBilateralFilter = false;
        bool gameMode = false;
        bool weightedCamera = false;
        float bilateralSigma = 10.f;
        float bilateralRangeSigma = 0.1f;
    };
    struct Statistics
    {
        uint64_t generatedFrames = 0;
        uint64_t frameSinceReset = 0;
        uint32_t dispatchedPhotons = 0;
        uint32_t allocatedPhotons = 0;
        uint32_t analyticPhotons = 0;
        uint32_t emissivePhotons = 0;
        uint32_t activeAnalyticLights = 0;
        uint32_t activeEmissiveTriangles = 0;
        uint32_t launchedPhotons = 0;
        uint32_t eligiblePhotons = 0;
        uint32_t causticHits = 0;
        uint32_t globalHits = 0;
        uint32_t screenDeposits = 0;
        uint32_t invalidProjection = 0;
        uint32_t invalidSample = 0;
        uint32_t depthRejected = 0;
        bool gpuCountersRead = false;
    };

    SSPM();
    explicit SSPM(const Settings& settings);
    bool initialize(Falcor::RenderContext* context, const ResourceManager::SharedPtr& resources) override;
    void execute(Falcor::RenderContext* context) override;
    void setScene(const Falcor::ref<Falcor::Scene>& scene) override;
    void resize(uint32_t width, uint32_t height) override;
    void refresh() override;
    void setSettings(const Settings& settings);
    const Settings& getSettings() const { return mSettings; }
    const Statistics& getStats() const { return mStatistics; }
    /** Explicit synchronization for diagnostics; not performed in the normal frame loop. */
    void readbackStats(Falcor::RenderContext* context);
    void renderUI(Falcor::Gui::Widgets& widget);
    // Retain source changes if a controlled vertex update replaces Scene::mUpdates.
    void notifySceneUpdates(Falcor::IScene::UpdateFlags updates);

private:
    void createPrograms();
    void createScreenBuffer();
    void createLightSamples(Falcor::RenderContext* context);
    void generatePhotons(Falcor::RenderContext* context);
    void resolveFlux(Falcor::RenderContext* context);
    void splatPhotons(Falcor::RenderContext* context);
    void postProcess(Falcor::RenderContext* context);
    Settings mSettings;
    Statistics mStatistics;
    Falcor::ref<Falcor::Program> mpGenerateProgram;
    Falcor::ref<Falcor::RtProgramVars> mpGenerateVars;
    Falcor::ref<Falcor::SampleGenerator> mpSampleGenerator;
    Falcor::ref<Falcor::ComputePass> mpResolve;
    Falcor::ref<Falcor::ComputePass> mpSplat;
    Falcor::ref<Falcor::ComputePass> mpPost;
    Falcor::ref<Falcor::ComputePass> mpBilateral;
    Falcor::ref<Falcor::ComputePass> mpGameCompose;
    Falcor::ref<Falcor::Sampler> mpSampler;
    Falcor::ref<Falcor::Buffer> mpFluxBits;
    Falcor::ref<Falcor::Buffer> mpCounters;
    Falcor::ref<Falcor::Texture> mpLightSamples;
    Falcor::ref<Falcor::Buffer> mpPhotonsPerTriangle;
    Falcor::uint2 mDispatch = {0, 0};
    float mAnalyticInversePdf = 0.f;
    bool mProgramsDirty = true;
    bool mLightsDirty = true;
    bool mGeneratePending = true;
};
} // namespace hrender
