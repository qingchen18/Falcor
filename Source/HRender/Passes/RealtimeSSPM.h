#pragma once
#include "Pipeline/RenderPass.h"
#include "FixedBudgetDensity.h"
#include "Core/API/GpuTimer.h"
#include "Utils/Sampling/SampleGenerator.h"
#include <nlohmann/json.hpp>
#include <array>
#include <filesystem>

namespace hrender
{
/** Continuous surface photon queries with independent camera/photon epochs.
 * The v6 pass, shaders and settings remain a separate unchanged renderer.
 */
class RealtimeSSPM final : public RenderPass
{
public:
    struct Settings
    {
        uint32_t mode = 0; // 0 R20 raw control, 1 stratified emission, 2 experimental first-receiver footprints
        uint32_t cameraPolicy = 0; // 0 original two paths, 1 legacy single, 2 native single, 3 ideal transmission single
        uint32_t sampleOffset = 0;
        float footprintScale = 1.f;
        float footprintMaxRadius = .06f;
        uint32_t photonCount = 200000;
        uint32_t seed = 1337;
        uint32_t maxBounces = 10;
        uint32_t stage = 6;
        float causticRadius = .025f;
        float globalRadius = .075f;
        bool splitCamera = true;
        bool jitter = true;
        bool accumulate = false;
        bool progressive = false;
        bool spatial = false;
        bool temporal = false;
        bool anisotropic = true;
        bool worldFallback = true;
        bool nativeReceivers = false;
        bool fastQueries = true;
        bool adaptiveBudget = false;
        bool previewReuse = false;
        bool profile = false;
        bool caustic = true;
        bool global = true;
        bool densityInputsOnly = false;
        FixedBudgetDensity::Settings density;
    };
    explicit RealtimeSSPM(const Settings& settings);
    bool initialize(Falcor::RenderContext*, const ResourceManager::SharedPtr&) override;
    void execute(Falcor::RenderContext*) override;
    void setScene(const Falcor::ref<Falcor::Scene>&) override;
    void resize(uint32_t, uint32_t) override;
    void refresh() override;
    void notifySceneUpdates(Falcor::IScene::UpdateFlags flags) { mPendingUpdates |= flags; }
    nlohmann::ordered_json readReport(Falcor::RenderContext*);
    nlohmann::ordered_json writeDensityInputs(Falcor::RenderContext*, const std::filesystem::path& directory) const;
    void writeDensityProbe(Falcor::RenderContext* context, const std::filesystem::path& directory) const
    { mpFixedBudget->writeProbe(context, directory); }
    void recordTimings(); // Call after the pipeline's single benchmark fence.
    void renderUI(Falcor::Gui::Widgets&);
private:
    void allocate();
    void programs();
    void lights(Falcor::RenderContext*);
    void bindCommon(const Falcor::ShaderVar&);
    Settings mSettings;
    std::unique_ptr<FixedBudgetDensity> mpFixedBudget;
    Falcor::ref<Falcor::SampleGenerator> mpSamples;
    Falcor::ref<Falcor::Program> mpCameraProgram, mpPhotonProgram;
    Falcor::ref<Falcor::RtProgramVars> mpCameraVars, mpPhotonVars;
    Falcor::ref<Falcor::ComputePass> mpGather, mpBuildFast, mpFilter, mpReuse, mpCompose;
    Falcor::ref<Falcor::ComputePass> mpReuseSetup, mpReuseArgs;
    Falcor::ref<Falcor::Buffer> mpTerminals, mpPreviousTerminals, mpPhotons;
    Falcor::ref<Falcor::Buffer> mpFootprints, mpFootprintHeads;
    Falcor::ref<Falcor::Texture> mpEmissionOrdinals;
    Falcor::ref<Falcor::Buffer> mpFirstReceivers, mpProbeHits;
    Falcor::ref<Falcor::Program> mpProbeProgram;
    Falcor::ref<Falcor::RtProgramVars> mpProbeVars;
    Falcor::ref<Falcor::ComputePass> mpBuildFootprints;
    Falcor::ref<Falcor::Buffer> mpScreenHeads, mpWorldHeads, mpCounters;
    Falcor::ref<Falcor::Buffer> mpFailure;
    Falcor::ref<Falcor::Buffer> mpQueryStatus;
    Falcor::ref<Falcor::Buffer> mpFineList, mpFineCount, mpFineArgs;
    Falcor::ref<Falcor::Buffer> mpFastKeys, mpFastHeads, mpFastStats;
    Falcor::ref<Falcor::Buffer> mpPilotKeys, mpPilotHeads;
    Falcor::ref<Falcor::Buffer> mpAnalyticQuotas, mpEmissiveQuotas;
    Falcor::ref<Falcor::Texture> mpLightSamples;
    std::array<Falcor::ref<Falcor::Texture>, 2> mCaustic, mGlobal;
    std::array<Falcor::ref<Falcor::Texture>, 2> mHistoryCaustic, mHistoryGlobal;
    Falcor::ref<Falcor::Texture> mpFilmCaustic, mpFilmGlobal;
    std::array<Falcor::ref<Falcor::GpuTimer>, 5> mTimers;
    nlohmann::ordered_json mTimings = nlohmann::ordered_json::array();
    nlohmann::ordered_json mSources = nlohmann::ordered_json::array();
    nlohmann::ordered_json mKernelProbe, mFootprintProbe;
    Falcor::uint2 mDispatch = {1,1};
    uint32_t mCapacity = 0, mAllocated = 0;
    uint32_t mRequestedBudget = 0;
    uint32_t mSourceRebuilds = 0;
    uint32_t mQueryMode = 0;
    float mDensityRadiusScale = 1.f;
    Falcor::IScene::UpdateFlags mPendingUpdates = Falcor::IScene::UpdateFlags::None;
    uint32_t mHistorySamples = 0, mEpoch = 0, mPhotonEpoch = 0, mHistoryEpoch = 0;
    uint64_t mTotalEmitted = 0;
    bool mProgramsDirty = true, mLightsDirty = true, mReset = true;
    bool mCameraMoved = false, mSceneChanged = true;
    bool mReconstructedLastFrame = false;
    bool mUsesEmissiveSources = false;
    bool mPreviewExecuted = false;
    Falcor::float4x4 mLastView = Falcor::float4x4::identity();
    static constexpr uint32_t kHashSize = 262144;
    static constexpr uint32_t kFastSize = 1048576;
    static constexpr uint32_t kCounterCount = 48;
};
}
