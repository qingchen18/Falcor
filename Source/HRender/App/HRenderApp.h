#pragma once
#include "Falcor.h"
#include "Core/SampleApp.h"
#include "Core/Pass/RasterPass.h"
#include "Pipeline/ResourceManager.h"
#include "Pipeline/RenderingPipeline.h"
#include "Passes/DenoiseAndShade.h"
#include "Passes/VBufferPM.h"
#include "Passes/SSPM.h"
#include "Passes/AdaptiveSSPM.h"
#include "Passes/AdaptiveSSPMV6.h"
#include "Passes/QualitySSPM.h"
#include "Passes/RealtimeSSPM.h"
#include "Passes/RTPM.h"
#include "Passes/FalcorGraphPass.h"
#include "Passes/SSPMGameGI.h"
#include "Core/Pass/FullScreenPass.h"
#include <nlohmann/json.hpp>
#include <optional>
#include <array>
#include <chrono>
#include <fstream>

namespace hrender
{
struct Options
{
    std::filesystem::path scene;
    std::filesystem::path report;
    std::filesystem::path captureDirectory;
    std::filesystem::path videoPipe; // Optional bounded stream; no raw-frame files.
    std::filesystem::path videoRawOut; // Fast zero-EXR/zero-PNG BGRA8 framebuffer stream (file or named pipe).
    uint32_t videoStartFrame = 1;
    uint32_t videoEndFrame = 0;
    std::filesystem::path batchJobsPath; // Single-process multi-job JSON script (eliminates multi-process startup & reload overhead).
    std::filesystem::path screenshotOut; // Lightweight final-frame PNG-only capture (skips 33 MB OpenEXR dump).
    std::filesystem::path switchBenchOut; // Optional in-process scene & algorithm switching latency benchmark JSON.
    uint32_t dollyMotion = 0; // 0 原往返；1 平移并停止；2 转向并停止。
    uint32_t frames = 0;
    bool clearOnly = false;
    bool selfTest = false;
    bool exerciseLifecycle = false;
    std::string renderer = "preview";
    std::string display = "finalOutput";
    bool denoise = true;
    uint32_t gameCameraPolicy = 2; // 0 thesis control, 1 radiance weight, 2 deterministic thesis weight.
    bool gameConsistentTransport = false;
    bool gameAdaptiveGuide = false;
    bool gameSurfaceGlobal = false;
    bool gameCausticFootprint = false;
    uint32_t gameReferenceAlignment = 0;
    uint32_t gameWorldFootprint = 0;
    uint32_t gameStructuredCaustics = 0;
    uint32_t gameFluxField = 0;
    bool gameFluxFieldFractional = false;
    uint32_t gameFluxFieldMode = 0;
    uint32_t gameCausticScanline = 0;
    bool gameTerminalFluxField = false;
    bool gameCacheReceiverGeometry = false;
    uint32_t gamePhotonWorkMode = 0;
    uint32_t gamePhotonSplitDepth = 0;
    uint32_t gamePhotonTailPolicy = 0;
    float gamePhotonTailRetention = .5f;
    bool gamePhotonPathStats = false;
    bool gamePhotonTraceOnly = false;
    bool gameGlobalRefractedSupport = false;
    bool gameGlobalPageHalo = false;
    bool gameFresnelReflection = false;
    bool gameDecoupledDirect = false;
    bool gameGeneralPbr = false;
    bool gamePureScreenGi = false;
    bool gameTemporalReuse = false;
    float diagnosticBeamScale = 1.f;
    bool gameBeamAggregation = false;
    uint32_t gameBeamAggregationLimit = 1u << 25;
    bool transportProbe = false;
    float gameGlobalRetention = .3f;
    uint32_t gameRouletteMode = 0;
    uint32_t gameEmissionStrata = 0;
    uint32_t gameStatisticsMode = 1;
    uint32_t gameSurfaceMode = 0;
    uint32_t gameSurfaceChangeAtFrame = 0, gameSurfaceChangeTo = 0;
    bool gameIndependentDeposit = false;
    uint32_t gameGlobalComponent = 0;
    bool gamePhotonDiagnostics = false;
    uint32_t gameScatterSampling = 0;
    float gameScatterCellSize = .05f;
    bool gameSplitEstimate = false;
    uint32_t gameIndirectRadius = 7;
    uint32_t gameDepositMode = 0, gameDensityMode = 0;
    uint32_t gameTraceMode = 0;
    bool gameFastDensity = false;
    bool gameCacheLightLayout = false;
    bool gameSurfaceFlux = false;
    bool gameSmoothGlobal = false;
    uint32_t gameSurfaceBoundary = 0;
    uint32_t photonMaxBounces = 10, gamePhotonSequence = 0;
    bool gameCutawayCamera = false, gameSequenceReport = false, gameRoiSeries = false;
    uint32_t cameraMotionStart = 0, cameraMotionEnd = 0;
    std::vector<uint32_t> gameEvidenceSeeds;
    bool captureRaw = true;
    bool surfaceReplayInputs = false;
    std::optional<uint32_t> globalReplayInstance;
    uint32_t samplingMode = 1;
    uint32_t photonCount = 3000000;
    uint32_t seed = 1337;
    bool enableGlobal = true;
    bool enableCaustic = true;
    bool asProbe = false;
    bool auxiliaryPrecisionProbe = false;
    uint32_t causticCapacity = 0;
    uint32_t globalCapacity = 0;
    uint32_t moveAtFrame = 0;
    float cameraOffsetX = 0.f;
    float cameraOffsetZ = 0.f, cameraStepZ = 0.f;
    bool bilateral = false;
    bool profileGpu = false;
    bool regenerateEveryFrame = false;
    bool referencePhotonTraversal = false;
    bool coupledV6Bandwidth = false;
    bool disableV6Coverage = false;
    bool legacyCameraSampling = false;
    bool v6AuxCellBins = false;
    uint32_t v6AuxBinCapacity = ReceiverPatches::kMaxBins;
    uint32_t benchmarkWarmup = 8;
    uint32_t kernelMinRadius = 1;
    uint32_t kernelMaxRadius = 7;
    uint32_t kernelTargetPhotons = 24;
    float kernelNormalThreshold = 0.9f;
    float kernelPlaneTolerance = 0.25f;
    float cameraStepX = 0.f;
    float cameraStepYaw = 0.f;
    float cameraFocalLength = 66.f;
    bool cameraFocalLengthExplicit = false;
    bool tonemapDisplay = false;
    float exposureStops = 0.f;
    bool animateSceneProps = false;
    bool giSingleFrame = false;
    uint32_t giRisCandidates = 8;
    float giWorldRadius = 0.f;
    bool photonCountExplicit = false;
    std::optional<float> cameraTargetY;
    std::optional<float> cameraTargetZ;
    std::optional<Falcor::float3> cameraPosOverride;
    std::optional<Falcor::float3> cameraTargetOverride;
    std::vector<uint32_t> captureFrames;
    std::vector<std::string> captureChannels;
    QualitySSPM::Settings quality;
    RealtimeSSPM::Settings realtime;
    bool referenceFilmMean = false;
    uint32_t lightChangeAtFrame = 0, waterChangeAtFrame = 0;
    float lightScale = 0.25f, waterDeformation = .025f;
    bool waterMotion = false;
};

class HRenderApp : public Falcor::SampleApp
{
public:
    HRenderApp(const Falcor::SampleAppConfig& config, Options options);
    void onLoad(Falcor::RenderContext* context) override;
    void onFrameRender(Falcor::RenderContext* context, const Falcor::ref<Falcor::Fbo>& target) override;
    void onResize(uint32_t width, uint32_t height) override;
    void onGuiRender(Falcor::Gui* gui) override;
    bool onKeyEvent(const Falcor::KeyboardEvent& event) override;
    bool onMouseEvent(const Falcor::MouseEvent& event) override;
    void onShutdown() override;

private:
    void loadScene(const std::filesystem::path& path, bool fromPicker = false);
    void applyCameraOptionsToScene(const Falcor::ref<Falcor::Scene>& scene, const Options& options, bool restoreInitialPose);
    void startBatchJob(Falcor::RenderContext* context, const nlohmann::json& job, bool isInitialLoad);
    void configurePipeline(Falcor::RenderContext* context);
    void applyGamePreset(uint32_t version);
    void runSwitchingBenchmark(Falcor::RenderContext* context);
    void validateResources(Falcor::RenderContext* context);
    void validateMaterials(Falcor::RenderContext* context);
    void validateTransport(Falcor::RenderContext* context);
    void validateAuxiliaryPrecision(Falcor::RenderContext* context);
    void saveEvidence(const Falcor::ref<Falcor::Fbo>& target, bool snapshot = false);
    void deformWater(Falcor::RenderContext*, float amplitude);
    struct WaterMesh
    {
        uint32_t id;
        bool initialized = false;
        std::array<Falcor::ref<Falcor::Buffer>,4> base, output;
    };
    std::vector<WaterMesh> mWaterMeshes;
    Falcor::ref<Falcor::ComputePass> mpWaterDeform;
    Falcor::ref<Falcor::GpuTimer> mpSceneUpdateTimer;
    nlohmann::ordered_json mSceneTimings = nlohmann::ordered_json::array();
    nlohmann::ordered_json mAppFrameIntervals = nlohmann::ordered_json::array();
    Options mOptions;
    std::shared_ptr<ResourceManager> mpResources;
    std::unique_ptr<RenderingPipeline> mpPipeline;
    std::shared_ptr<DenoiseAndShade> mpDenoise;
    std::shared_ptr<VBufferPM> mpVBuffer;
    std::shared_ptr<SSPM> mpSSPM;
    std::shared_ptr<AdaptiveSSPM> mpAdaptiveSSPM;
    std::shared_ptr<AdaptiveSSPMV6> mpAdaptiveSSPMV6;
    std::shared_ptr<QualitySSPM> mpQuality;
    std::shared_ptr<RealtimeSSPM> mpRealtime;
    std::shared_ptr<RenderPass> mpReferenceMean;
    std::shared_ptr<RTPM> mpRTPM;
    std::shared_ptr<FalcorGraphPass> mpFalcorGraph;
    std::shared_ptr<SSPMGameGI> mpGameGI;
    Falcor::ref<Falcor::FullScreenPass> mpDisplayToneMap;
    Falcor::ref<Falcor::Scene> mpScene;
    Falcor::ref<Falcor::RasterPass> mpPreview;
    nlohmann::ordered_json mReport;
    uint32_t mRenderedFrames = 0;
    bool mCompleted = false;
    Falcor::float4x4 mPreviousViewProjection = Falcor::float4x4::identity();
    std::filesystem::path mLoadedScene;
    std::filesystem::path mPaperScenePath;
    std::optional<Options> mOptionsBeforePaperScene;
    uint32_t mScenePreset = 0;
    bool mSceneLoadFailed = false;
    std::ofstream mVideoStream;
    FILE* mFastVideoFp = nullptr;
    std::vector<char> mFastVideoIoBuf;
    bool mVideoActive=false;
    std::chrono::steady_clock::time_point mVideoStart;
    Falcor::float3 mVideoBasePosition={},mVideoBaseTarget={};
    double mVideoPoseSeconds=0.;
    float mVideoOffset=0.f;
    Options mBatchBaseOptions;
    nlohmann::json mBatchJobs = nlohmann::json::array();
    size_t mBatchJobIndex = 0;
    struct BatchCameraCut
    {
        uint32_t frame = 0;
        Falcor::float3 position, target, up;
    } mBatchCameraCut;
    std::string mCurrentBatchJobName;
    std::chrono::steady_clock::time_point mBatchJobStartTime;
    Falcor::float3 mSceneInitialCamPos = {}, mSceneInitialCamTarget = {}, mSceneInitialCamUp = {0.f, 1.f, 0.f};
    float mSceneInitialCamFocal = 66.f;
    bool mSceneWaterDeformed = false;
};
} // namespace hrender
