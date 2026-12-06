#pragma once
#include "Pipeline/RenderPass.h"
#include "Core/API/GpuTimer.h"
#include "Core/Pass/ComputePass.h"
#include "Rendering/Lights/EnvMapSampler.h"
#include "Rendering/Lights/EmissivePowerSampler.h"
#include <nlohmann/json.hpp>
#include <array>
#include <memory>
#include <vector>

namespace hrender
{
/** Pure Screen-Space Scale-Space Photon Mapping Game GI + Caustics (SS-SSPM Game GI).
    - Decoupled RIS + MIS Direct Illumination (1..2 shadow rays/pixel, all light types)
    - View-Frustum & Active Specular-Caster Guided Photon Tracing (nested volumes, normal-map ray differentials)
    - 8-Level Bilateral Screen-Space Scale-Space Pyramid (Caustics L0..L6 + SH1 Indirect GI L2..L7 + GTAO)
    - View-Driven 262K-slot Screen-Disocclusion Pixel Micro-Hash (zero world-space lightmaps, zero 10-sheet limit)
    - Dual-Speed Reactive Spatiotemporal Filter (with single-frame ablation switch)
*/
class SSPMGameGI final : public RenderPass
{
public:
    struct Settings
    {
        uint32_t photonBudget = 400000;
        uint32_t pilotBudget = 16384;
        uint32_t maxBounces = 8;
        uint32_t risCandidates = 8;
        uint32_t randomSeed = 1337;
        float indirectWorldRadius = 0.f; // <= 0 auto-adapts to scene scale
        float causticBeamScale = 1.f;
        float gtaoStrength = 1.f;
        float temporalGiAlpha = 0.08f;
        float temporalCausticAlpha = 0.28f;
        bool enableGlobalGI = true;
        bool enableCaustics = true;
        bool singleFrameMode = false;
        bool profile = false;
    };

    explicit SSPMGameGI(const Settings& settings);
    bool initialize(Falcor::RenderContext* context, const ResourceManager::SharedPtr& resources) override;
    void execute(Falcor::RenderContext* context) override;
    void setScene(const Falcor::ref<Falcor::Scene>& scene) override;
    void resize(uint32_t width, uint32_t height) override;
    void refresh() override;
    void notifySceneUpdates(Falcor::RenderContext* context, Falcor::IScene::UpdateFlags updates);
    void renderUI(Falcor::Gui::Widgets& widget);

    void setSettings(const Settings& settings);
    const Settings& getSettings() const { return mSettings; }

    void recordTimings();
    const nlohmann::ordered_json& getTimings() const { return mTimings; }
    nlohmann::ordered_json getResourceStats() const;

private:
    void createPrograms();
    void allocateScreenResources();
    void updateLighting(Falcor::RenderContext* context);
    void bindFrameCB(const Falcor::ShaderVar& root) const;

    Settings mSettings;
    bool mNativeAtomic = false;
    bool mProgramsDirty = true;
    bool mLightingDirty = true;
    bool mHistoryValid = false;
    uint32_t mFrameIndex = 0;
    uint32_t mHistPingPong = 0;

    float mEffectiveIndirectRadius = 0.25f;
    float mSceneRadius = 5.f;
    Falcor::float3 mSceneCenter = {0.f, 0.f, 0.f};

    // Pyramid layout (L0..L7)
    std::array<Falcor::uint2, 8> mPyrDims = {};
    std::array<uint32_t, 8> mPyrOffsets = {};
    std::array<uint32_t, 6> mGiOffsets = {}; // L2..L7
    uint32_t mTotalPyrCells = 0;
    uint32_t mTotalGiCells = 0;
    Falcor::uint2 mPilotDim = {1, 1};

    // Unified lighting samplers & analytic light tables
    std::unique_ptr<Falcor::EnvMapSampler> mpEnvMapSampler;
    std::unique_ptr<Falcor::EmissivePowerSampler> mpEmissiveSampler;
    std::vector<uint32_t> mLocalAnalyticIds;
    std::vector<uint32_t> mDirAnalyticIds;
    std::vector<uint32_t> mAllAnalyticIds;
    std::vector<float> mAllAnalyticPowerCdf;
    Falcor::ref<Falcor::Buffer> mpLocalAnalyticIdsBuf;
    Falcor::ref<Falcor::Buffer> mpDirAnalyticIdsBuf;
    Falcor::ref<Falcor::Buffer> mpAllAnalyticIdsBuf;
    Falcor::ref<Falcor::Buffer> mpAllAnalyticCdfBuf;
    float mProbAnalytic = 0.f;
    float mProbEmissive = 0.f;
    float mProbEnv = 0.f;

    // Compute passes
    Falcor::ref<Falcor::ComputePass> mpResetPerFrame;
    Falcor::ref<Falcor::ComputePass> mpTraceCamera;
    Falcor::ref<Falcor::ComputePass> mpRegisterDisoccluded;
    Falcor::ref<Falcor::ComputePass> mpDirectLightingGTAO;

    Falcor::ref<Falcor::ComputePass> mpClearPyramids;
    Falcor::ref<Falcor::ComputePass> mpBuildPyramidCoarse;
    Falcor::ref<Falcor::ComputePass> mpMarkHomogQuads;
    Falcor::ref<Falcor::ComputePass> mpPrepareGuideBounds;
    Falcor::ref<Falcor::ComputePass> mpBuildGuideCdf;
    Falcor::ref<Falcor::ComputePass> mpTracePhotons;

    Falcor::ref<Falcor::ComputePass> mpPrepareCausticDispatch;
    Falcor::ref<Falcor::ComputePass> mpCountCausticPilot;
    Falcor::ref<Falcor::ComputePass> mpSmoothCausticPilot;
    Falcor::ref<Falcor::ComputePass> mpScatterCausticBeams;
    Falcor::ref<Falcor::ComputePass> mpSmoothCausticCoarse;
    Falcor::ref<Falcor::ComputePass> mpSmoothGiCoarse;
    Falcor::ref<Falcor::ComputePass> mpResolveScreenLighting;

    Falcor::ref<Falcor::ComputePass> mpTemporalAccumulate;
    Falcor::ref<Falcor::ComputePass> mpSpatialCleanAndCompose;

    Falcor::ref<Falcor::Sampler> mpLinearSampler;

    // GPU Buffers
    Falcor::ref<Falcor::Buffer> mpPyrMeta;
    Falcor::ref<Falcor::Buffer> mpPyrArea;
    Falcor::ref<Falcor::Buffer> mpVisibleBounds;
    Falcor::ref<Falcor::Buffer> mpActiveCasterMask;
    Falcor::ref<Falcor::Buffer> mpDisoccKeys;
    Falcor::ref<Falcor::Buffer> mpDisoccFlux;

    Falcor::ref<Falcor::Buffer> mpEmitterBounds;
    Falcor::ref<Falcor::Buffer> mpGuideHist;
    Falcor::ref<Falcor::Buffer> mpGuideCdf;

    Falcor::ref<Falcor::Buffer> mpCausticBeams;
    Falcor::ref<Falcor::Buffer> mpCausticArgs;
    Falcor::ref<Falcor::Buffer> mpCausticIndirectArgs;
    Falcor::ref<Falcor::Buffer> mpCausticMonoFlux;
    Falcor::ref<Falcor::Buffer> mpCausticRgbFlux;
    Falcor::ref<Falcor::Buffer> mpCausticPilotMoments;
    Falcor::ref<Falcor::Buffer> mpCausticCoarseIrrad;

    Falcor::ref<Falcor::Buffer> mpGiFluxSH1;
    Falcor::ref<Falcor::Buffer> mpGiCoarseIrrad;
    Falcor::ref<Falcor::Buffer> mpGiCoarseSH1;

    // GPU Screen Textures
    Falcor::ref<Falcor::Texture> mpCausticPilotSmooth;
    Falcor::ref<Falcor::Texture> mpTermHit;
    Falcor::ref<Falcor::Texture> mpTermPosW;
    Falcor::ref<Falcor::Texture> mpTermViewDir;
    Falcor::ref<Falcor::Texture> mpTermNormRough;
    Falcor::ref<Falcor::Texture> mpTermGeoNormArea;
    Falcor::ref<Falcor::Texture> mpTermDiffAlbedo;
    Falcor::ref<Falcor::Texture> mpTermSpecAlbedo;
    Falcor::ref<Falcor::Texture> mpTermThp;
    Falcor::ref<Falcor::Texture> mpTermEmissive;
    Falcor::ref<Falcor::Texture> mpMVec;

    Falcor::ref<Falcor::Texture> mpReflHit;
    Falcor::ref<Falcor::Texture> mpReflPosW;
    Falcor::ref<Falcor::Texture> mpReflViewDir;
    Falcor::ref<Falcor::Texture> mpReflGeoNorm;
    Falcor::ref<Falcor::Texture> mpReflThp;
    Falcor::ref<Falcor::Texture> mpReflAlbedo;

    Falcor::ref<Falcor::Texture> mpDirectOut;
    Falcor::ref<Falcor::Texture> mpReflDirectOut;
    Falcor::ref<Falcor::Texture> mpIndirectDiffOut;
    Falcor::ref<Falcor::Texture> mpIndirectSpecOut;
    Falcor::ref<Falcor::Texture> mpCausticIrradOut;
    Falcor::ref<Falcor::Texture> mpReflIndirectCausticOut;

    // Ping-pong Temporal History Textures
    std::array<Falcor::ref<Falcor::Texture>, 2> mpHistPosW;
    std::array<Falcor::ref<Falcor::Texture>, 2> mpHistGeoNorm;
    std::array<Falcor::ref<Falcor::Texture>, 2> mpHistDirect;
    std::array<Falcor::ref<Falcor::Texture>, 2> mpHistIndirectDiff;
    std::array<Falcor::ref<Falcor::Texture>, 2> mpHistIndirectSpec;
    std::array<Falcor::ref<Falcor::Texture>, 2> mpHistCaustic;

    std::array<Falcor::ref<Falcor::GpuTimer>, 5> mTimers;
    nlohmann::ordered_json mTimings = nlohmann::ordered_json::array();
};
} // namespace hrender
