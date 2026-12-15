#pragma once
#include "Pipeline/RenderPass.h"
#include "StructuredCaustics.h"
#include "SurfaceFluxField.h"
#include "CausticScanline.h"
#include "PlanarGlobalAtlas.h"
#include "Core/API/GpuTimer.h"
#include "Core/Pass/RasterPass.h"
#include "Rendering/Lights/EnvMapSampler.h"
#include "Rendering/Lights/LightBVHSampler.h"
#include <nlohmann/json.hpp>
#include <array>
#include <filesystem>
#include <vector>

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
        uint32_t photonSequence = 0; // 0 旧刷新序列；1 连续帧序列；2 稳定光源样本，每帧重追踪。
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
        bool consistentTransport = false; // A：Lambert 接收面，真实 BSDF 分支概率，光子 flux 权重。
        bool adaptiveGuide = false; // B：按当前接收需求和各灯先导证据分配引导比例。
        bool surfaceGlobal = false; // C：在近景表面分层估计本帧间接 Global。
        bool causticFootprint = false; // D：在主接收面连续沉积本帧焦散通量。
        uint32_t referenceAlignment = 0; // E：位 0 为整条光路低差异采样，位 1 为光束单次重建。
        uint32_t worldFootprint = 0; // 0 E，1 F 历史对照，2 G，3 为无剔除/专用路径的足量容量验证对照。
        float diagnosticBeamScale = 1.f; // Same-record footprint scaling benchmark only.
        uint32_t globalReplayInstance = ~0u;
        uint32_t fluxField = 0; // J experimental surface field resolution; 0 preserves G.
        bool fluxFieldFractional = false; // K：焦散矩形按连续覆盖面积写入网格。
        uint32_t fluxFieldMode = 0;
        uint32_t causticScanline = 0; // 1 per-pixel reference, 2 interval accumulation.
        bool terminalFluxField = false;
        bool cacheReceiverGeometry = false;
        uint32_t photonWorkMode = 0;
        uint32_t photonSplitDepth = 0;
        uint32_t photonTailPolicy = 0;
        float photonTailRetention = .5f;
        bool photonPathStats = false;
        bool photonTraceOnly = false;
        bool globalRefractedSupport = false; // K：由透射终点的差分决定 Global 表面支持。
        bool globalPageHalo = false; // L：按近景接收块扩展 halo。
        bool fresnelReflection = false; // P3.1：可选首阶平滑电介质菲涅尔反射双分支合成。
        bool decoupledDirect = false; // 解耦精确首跳直接光（NEE/RIS），光子仅负责焦散与多跳间接光。
        bool generalPbrGI = false; // 解锁通用 Standard/PBRT 材质、嵌套电介质体积吸收、全光源发射与法线贴图焦散束。
        bool pureScreenGI = false; // 纯视点驱动屏幕 1/2 网格 + 切向遮挡页多跳间接光（0 B 世界光照贴图，跳过 DXR 边界构建）。
        bool temporalReuse = false; // 场景更新门控零闪烁稳态时域累积与运动矢量重投影。
        uint32_t maxStaticHistory = 256u;
        uint32_t directRisCandidates = 8u;
        uint32_t structuredCaustics = 0; // I 实验：源域网格边长，0 保留 G。
        bool beamAggregation = false; // H：当前帧共面内部核系数合并；有色/溢出完整回退 G。
        uint32_t beamAggregationLimit = 1u << 25; // 诊断可降低有效容量以验证完整回退，不增加实际分配。
        uint32_t rouletteMode = 0; // 0 legacy; 1/2/3 max RGB after that many diffuse events.
        bool stratifiedEmission = false; // Equal-area strata for point / hard-spot directions.
        uint32_t statisticsMode = 1; // 0 off, 1 original atomics, 2 wave-aggregated counters.
        bool profile = false;
        uint32_t surfaceMode = 0; // 0 legacy, 1 deposits, 2 first layer, 3 two layers, 4 bounded sparse fallback.
        bool independentDeposit = false; // Restricted to non-transmissive, purely diffuse receivers.
        uint32_t globalComponent = 0; // 0 all Global, 1 first-bounce direct, 2 subsequent-bounce indirect.
        bool photonDiagnostics = false; // Sharded packet moments; excluded from performance runs.
        uint32_t scatterSampling = 0; // 0 original, 1 cell rank, 2 photon rank, 3 bounded logical rank.
        float scatterCellSize = .05f;
        bool splitEstimate = false; // Separate later-bounce Global density from direct/caustic density.
        uint32_t indirectRadius = 7; // Geometry-only screen support, never selected from noisy flux.
        bool smoothGlobal = false; // 等二阶矩平滑光子核，只作用于间接 Global 密度估计。
        uint32_t depositMode = 0; // 0 对照，1 同地址波内合并。
        uint32_t densityMode = 0; // 0 Stage 1，1 面积实验，2 几何边界宽窄核。
        uint32_t traceMode = 0; // 0 对照，1 材质实验，2 路径序列，3/4 编译期采样实验。
        bool fastDensity = false; // 直接项和焦散的同一个 7x7 核分解为两次 7-tap。
        bool cacheLightLayout = false; // 仅复用完全相同的发射布局，不缓存光子或光照。
        bool surfaceFlux = false; // C1：光子包按实际发射配额加权，密度按接收面的世界面积归一化。
        uint32_t surfaceBoundary = 0; // 0 C1，1 几何校验，2 C2，3 V1，4 窄核尺度匹配，5 全分量实验，6 近景支持，7 独立先导引导。
        float bilateralSigma = 10.f;
        float bilateralRangeSigma = 0.1f;
    };
    struct Statistics
    {
        uint64_t generatedFrames = 0;
        uint64_t frameSinceReset = 0;
        uint32_t samplingOrdinal = 0;
        bool cameraRefresh = false;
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
        uint32_t independentArrivals = 0, recoveredArrivals = 0, surfaceRejected = 0;
        uint32_t secondaryDeposits = 0;
        uint32_t sparseDeposits = 0, rareReceiverCount = 0, rareReceiverOverflow = 0;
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
    void setEvidenceSeed(uint32_t seed); // 仅供独立种子批量验收，普通渲染不调用。
    const Statistics& getStats() const { return mStatistics; }
    nlohmann::ordered_json getSurfaceResourceUsage() const;
    nlohmann::ordered_json getLightLayoutStats() const;
    const nlohmann::ordered_json& getBoundaryStats() const { return mBoundaryStats; }
    const nlohmann::ordered_json& getPhotonDiagnostics() const { return mPhotonDiagnostics; }
    const nlohmann::ordered_json& getNearGuidingStats() const { return mGuideStats; }
    bool isIndependentDepositCompiled() const { return mIndependentDepositCompiled; }
    void recordTimings(); // Called after the pipeline's single benchmark synchronization.
    const nlohmann::ordered_json& getTimings() const { return mTimings; }
    void resetEpisodeState(bool clearTimings = true);
    /** Explicit synchronization for diagnostics; not performed in the normal frame loop. */
    void readbackStats(Falcor::RenderContext* context);
    nlohmann::ordered_json writeSurfaceReplayInputs(Falcor::RenderContext* context, const std::filesystem::path& directory) const;
    nlohmann::ordered_json writeGlobalReplayInputs(Falcor::RenderContext* context, const std::filesystem::path& directory) const;
    void renderUI(Falcor::Gui::Widgets& widget);
    // Retain source changes if a controlled vertex update replaces Scene::mUpdates.
    void notifySceneUpdates(Falcor::IScene::UpdateFlags updates);

private:
    void createPrograms();
    void createScreenBuffer();
    void updateSurfaceResources();
    void createLightSamples(Falcor::RenderContext* context);
    void generatePhotons(Falcor::RenderContext* context);
    void bindOpticalGeometry(Falcor::RenderContext* context, const Falcor::ShaderVar& generator);
    void resolveFlux(Falcor::RenderContext* context);
    void splatPhotons(Falcor::RenderContext* context);
    void preparePureScreenGI(Falcor::RenderContext* context);
    void resolvePureScreenGI(Falcor::RenderContext* context);
    void evaluateDirectLighting(Falcor::RenderContext* context, bool sceneDynamic, bool hasAnyMotionUpdate);
    void postProcess(Falcor::RenderContext* context);
    void buildReceiverLayer(Falcor::RenderContext* context);
    void buildBoundaryReceivers(Falcor::RenderContext* context);
    void estimateBoundaryDensity(Falcor::RenderContext* context);
    void bindBoundaryChart(const Falcor::ShaderVar& constants) const;
    void bindCausticKernel(const Falcor::ShaderVar& constants, bool horizontal) const;
    void rasterizeBeams(Falcor::RenderContext* context);
    void buildBeamAggregation(Falcor::RenderContext* context);
    void resolveBeamAggregation(Falcor::RenderContext* context);
    void bindBeamAggregation(const Falcor::ShaderVar& root) const;
    bool canSkipLegacyScreenDensity() const;
    Settings mSettings;
    Statistics mStatistics;
    Falcor::ref<Falcor::Program> mpGenerateProgram;
    Falcor::ref<Falcor::RtProgramVars> mpGenerateVars;
    Falcor::ref<Falcor::Buffer> mpPhotonContinuations, mpPhotonContinuationCount;
    Falcor::ref<Falcor::Buffer> mpPhotonEmissionOrder;
    Falcor::ref<Falcor::Buffer> mpPhotonPrefixHits, mpPhotonPrefixCounters;
    uint32_t mPhotonPrefixDepth = 0u;
    bool mPhotonPrefixReady = false;
    Falcor::ref<Falcor::ComputePass> mpBuildOpticalGeometry;
    std::unique_ptr<PlanarGlobalAtlas> mpPlanarGlobalAtlas;
    Falcor::ref<Falcor::Buffer> mpOpticalRanges, mpOpticalBlocks, mpOpticalTriangles;
    uint32_t mOpticalTriangleCount = 0u, mOpticalBuilds = 0u;
    bool mOpticalGeometryDirty = true;
    Falcor::ref<Falcor::SampleGenerator> mpSampleGenerator;
    Falcor::ref<Falcor::ComputePass> mpResolve;
    Falcor::ref<Falcor::ComputePass> mpSplat;
    Falcor::ref<Falcor::ComputePass> mpIndirectHorizontal;
    Falcor::ref<Falcor::ComputePass> mpPost;
    Falcor::ref<Falcor::ComputePass> mpDirectLighting, mpDirectSpatialShade, mpDirectFilterStoch, mpDirectTemporalStoch, mpDirectComposite;
    std::unique_ptr<Falcor::EnvMapSampler> mpEnvMapSampler;
    std::unique_ptr<Falcor::LightBVHSampler> mpEmissiveSampler;
    std::array<Falcor::ref<Falcor::Buffer>, 2> mpDiReservoirs;
    std::array<Falcor::ref<Falcor::Texture>, 2> mpDiPrevPosW, mpDiPrevNormInst, mpDiStochHist;
    Falcor::ref<Falcor::Texture> mpDiStochPing, mpDiStochPong;
    Falcor::ref<Falcor::Buffer> mpDiMidReservoirs;
    Falcor::uint2 mDiReservoirDim = {0, 0};
    uint32_t mDiPing = 0u;
    uint32_t mDiSeedOrdinal = 0u;
    uint32_t mDiWarmFrames = 0u;
    bool mDiHistoryValid = false;
    Falcor::ref<Falcor::GpuTimer> mpDirectTimer;
    std::array<Falcor::ref<Falcor::GpuTimer>, 3> mDiSubTimers;
    bool mDirectLightEmissiveActive = false;
    bool mDirectLightEnvActive = false;
    Falcor::float3 mLastQuotaFocusPos = {0.f, 0.f, 0.f};
    bool mQuotaFocusValid = false;
    Falcor::float3 mAnchoredTargetCenter = {0.f, 0.f, 0.f};
    bool mAnchoredTargetValid = false;
    Falcor::float3 mLatticeCamAnchor = {0.f, 0.f, 0.f};
    bool mLatticeCamValid = false;
    Falcor::ref<Falcor::ComputePass> mpShortStabilize;
    Falcor::ref<Falcor::Texture> mpStabilizeInput;
    std::array<Falcor::ref<Falcor::Texture>, 2> mpStabilizeHist;
    std::array<Falcor::ref<Falcor::Texture>, 2> mpReflHist;
    Falcor::uint2 mStabilizeDim = {0, 0};
    uint32_t mStabilizePing = 0u;
    uint32_t mReflPing = 0u;
    uint32_t mStaticStabilizeFrames = 0u;
    bool mStabilizeHistoryValid = false;
    bool mReflHistoryValid = false;
    Falcor::ref<Falcor::ComputePass> mpPureGiInit, mpPureGiBinEmitters, mpPureGiMipClusters, mpPureGiBakeClusters, mpPureGiSelect, mpPureGiTrace, mpPureGiAtrous, mpPureGiTemporal, mpPureGiResolveSheets, mpPureGiUpsample;
    Falcor::ref<Falcor::Texture> mpScreenGiPosArea, mpScreenGiNormInst, mpScreenGiPing, mpScreenGiPong, mpScreenGiDirPing, mpScreenGiDirPong;
    Falcor::ref<Falcor::Texture> mpScreenGiSecPosArea, mpScreenGiSecNormInst, mpScreenGiSecPing, mpScreenGiSecPong, mpScreenGiSecDirPing, mpScreenGiSecDirPong;
    std::array<Falcor::ref<Falcor::Texture>, 2> mpGiPrevPosArea, mpGiPrevNormInst, mpGiPrevSecPosArea, mpGiPrevSecNormInst;
    std::array<Falcor::ref<Falcor::Texture>, 2> mpGiHistIrrad, mpGiHistDir, mpGiHistSecIrrad, mpGiHistSecDir;
    uint32_t mGiPing = 0u;
    bool mGiHistoryValid = false;
    Falcor::ref<Falcor::Texture> mpGiResPick, mpGiResWeight, mpGiSecResPick, mpGiSecResWeight;
    Falcor::ref<Falcor::Buffer> mpScreenGiFlux, mpScreenGiDirFlux, mpScreenGiSecFlux, mpScreenGiSecDirFlux, mpSheetGiFlux, mpSheetGiIrrad;
    Falcor::ref<Falcor::Buffer> mpPhotonEmitters, mpPhotonEmitterCount, mpDenseBricksL456, mpFineBrickHash, mpVoxelHash, mpClusterKeys, mpClusterData, mpClusterReps, mpBakedClusters;
    Falcor::ref<Falcor::Buffer> mpCoarseL7Slots, mpCoarseL7Count;
    Falcor::ref<Falcor::GpuTimer> mpPureGiTimer;
    std::array<Falcor::ref<Falcor::GpuTimer>, 5> mGiSubTimers;
    Falcor::uint2 mPureGiDim = {0, 0};
    uint32_t mStaticPhotonOrdinal = 0u;
    bool mCameraMovedThisFrame = false, mSceneDynamicThisFrame = false, mHasMeshDeformThisFrame = false;
    bool mPrevViewProjValid = false, mLastDeterministicDirect = false;
    Falcor::float4x4 mPrevViewProj = {};
    Falcor::IScene::UpdateFlags mPendingSceneUpdates = Falcor::IScene::UpdateFlags::None;
    Falcor::ref<Falcor::ComputePass> mpBilateral;
    Falcor::ref<Falcor::ComputePass> mpGameCompose;
    Falcor::ref<Falcor::Sampler> mpSampler;
    Falcor::ref<Falcor::Buffer> mpFluxBits;
    Falcor::ref<Falcor::Buffer> mpSecondaryFluxBits;
    Falcor::ref<Falcor::ComputePass> mpReceiverLayer;
    Falcor::ref<Falcor::ComputePass> mpResolveReceiverLayer;
    Falcor::ref<Falcor::ComputePass> mpSparseReceiverTag, mpResolveSparseReceivers;
    Falcor::ref<Falcor::Buffer> mpRareReceivers, mpRareAllocator, mpRareTiles;
    Falcor::ref<Falcor::Buffer> mpCounters;
    Falcor::ref<Falcor::Buffer> mpDiagnosticMoments;
    Falcor::ref<Falcor::Buffer> mpScatterRanks;
    Falcor::ref<Falcor::Buffer> mpIndirectFluxBits;
    Falcor::ref<Falcor::Buffer> mpGlobalReplayRecords, mpGlobalReplayCount;
    Falcor::ref<Falcor::Buffer> mpPathDirections;
    Falcor::ref<Falcor::Buffer> mpBoundaryHorizontal;
    Falcor::ref<Falcor::ComputePass> mpBoundaryTag, mpBoundaryAllocate, mpBoundaryDensity, mpBoundaryWorldDensity;
    Falcor::ref<Falcor::ComputePass> mpPrepareBoundaryGeometryCache;
    Falcor::ref<Falcor::Buffer> mpBoundaryGeometryCache, mpBoundaryCacheFlags, mpBoundaryCacheCounters;
    Falcor::ref<Falcor::Buffer> mpBoundaryDepositKeys;
    Falcor::AABB mBoundaryCacheBounds;
    uint32_t mBoundaryCacheGeneration = 0u;
    Falcor::ref<Falcor::ComputePass> mpBoundaryExpandNear;
    Falcor::ref<Falcor::ComputePass> mpPoolGlobal;
    Falcor::ref<Falcor::Buffer> mpGlobalPageFluxArea;
    Falcor::ref<Falcor::Buffer> mpBeamRecords, mpBeamDrawArgs;
    Falcor::ref<Falcor::Buffer> mpFilmBeams, mpPathFolds;
    Falcor::ref<Falcor::ComputePass> mpPrepareBeamDraw;
    Falcor::ref<Falcor::ComputePass> mpReplayTerminalCaustics;
    std::unique_ptr<StructuredCaustics> mpStructuredCaustics;
    std::unique_ptr<SurfaceFluxField> mpFluxField;
    std::unique_ptr<CausticScanline> mpCausticScanline;
    Falcor::ref<Falcor::ComputePass> mpScaleReplay;
    Falcor::ref<Falcor::RasterPass> mpBeamSplat;
    Falcor::ref<Falcor::Fbo> mpBeamFbo;
    Falcor::ref<Falcor::RasterPass> mpBeamMask;
    Falcor::ref<Falcor::RasterPass> mpBeamVisibilityDepth;
    Falcor::ref<Falcor::ComputePass> mpBeamUpsample;
    Falcor::ref<Falcor::Texture> mpBeamCoarseFlux, mpBeamSafeMask, mpBeamStencil;
    Falcor::ref<Falcor::Texture> mpBeamMonoFlux, mpBeamMonoCoarse;
    Falcor::ref<Falcor::Buffer> mpBeamClassArgs;
    Falcor::ref<Falcor::Buffer> mpBeamDrawIndices, mpBeamProjection;
    Falcor::ref<Falcor::Buffer> mpBeamReceiverBounds;
    Falcor::ref<Falcor::Buffer> mpAggregateTiles, mpAggregateBoundary, mpAggregateArgs;
    Falcor::ref<Falcor::Texture> mpAggregateC0, mpAggregateC1;
    Falcor::ref<Falcor::Fbo> mpAggregateFbo;
    Falcor::ref<Falcor::RasterPass> mpAggregateSplat, mpAggregateBoundarySplat;
    Falcor::ref<Falcor::ComputePass> mpAggregateBuild, mpAggregatePrepare, mpAggregateResolve;
    Falcor::ref<Falcor::ComputePass> mpClearBeamBounds, mpGatherBeamBounds;
    Falcor::ref<Falcor::ComputePass> mpClassifyBeamFlux, mpPrepareBeamClasses;
    Falcor::ref<Falcor::RasterPass> mpBeamColorSplat;
    Falcor::ref<Falcor::Fbo> mpBeamMaskFbo;
    Falcor::ref<Falcor::DepthStencilState> mpBeamNoDepth, mpBeamEdgeDepth;
    Falcor::ref<Falcor::DepthStencilState> mpBeamVisibleDepth;
    Falcor::ref<Falcor::Program> mpBoundaryBuild;
    Falcor::ref<Falcor::RtProgramVars> mpBoundaryVars;
    Falcor::ref<Falcor::Buffer> mpBoundaryOwners, mpBoundaryPageIDs, mpBoundaryAllocator;
    Falcor::ref<Falcor::Buffer> mpBoundaryPatches, mpBoundaryCells, mpBoundaryFinal;
    Falcor::ref<Falcor::ComputePass> mpBoundaryClassify;
    Falcor::ref<Falcor::Buffer> mpBoundaryDemand, mpBoundaryPrimaryTiles;
    Falcor::ref<Falcor::ComputePass> mpGuideBuild, mpGuideDecay;
    Falcor::ref<Falcor::Buffer> mpGuideHistogram, mpGuideCdf;
    bool mGuideHistoryValid = false;
    Falcor::ref<Falcor::ComputePass> mpCountTailReceivers;
    Falcor::ref<Falcor::Buffer> mpTailReceiverDemand, mpPhotonPathCounts;
    uint32_t mGuideLightCount=1u, mGuidePilotCount=0u;
    uint32_t mEnvLightID = ~0u, mGuideEmissiveBase = ~0u, mLogicalSampleExtent = 0u;
    bool mGenerateEnvActive = false;
    nlohmann::ordered_json mGuideStats;
    nlohmann::ordered_json mBoundaryStats;
    nlohmann::ordered_json mPhotonDiagnostics;
    Falcor::ref<Falcor::Texture> mpLightSamples;
    Falcor::ref<Falcor::Buffer> mpPhotonsPerTriangle;
    Falcor::uint2 mDispatch = {0, 0};
    float mAnalyticInversePdf = 0.f;
    bool mProgramsDirty = true;
    bool mSceneProgramsDirty = true;
    uint32_t mCompiledScanlineMode = 0u;
    uint32_t mCompiledScanlineStats = ~0u;
    bool mLightsDirty = true;
    bool mLightLayoutValid = false;
    uint32_t mCachedAnalyticCount = 0, mCachedPhotonBudget = 0;
    std::vector<uint32_t> mCachedAnalyticIds, mCachedTriangleIds, mCachedPhotonCounts;
    uint64_t mLightLayoutBuilds = 0, mLightLayoutReuses = 0;
    bool mGeneratePending = true;
    std::array<Falcor::ref<Falcor::GpuTimer>, 7> mTimers;
    std::array<Falcor::ref<Falcor::GpuTimer>, 5> mPhotonTimers;
    std::array<Falcor::ref<Falcor::GpuTimer>, 5> mBeamTimers;
    nlohmann::ordered_json mTimings = nlohmann::ordered_json::array();
    uint64_t mExecutedFrames = 0;
    bool mGeneratedThisFrame = false;
    bool mEvidenceSamplePending = false;
    bool mIndependentDepositCompiled = false;
    uint32_t mSurfaceResourceMode = ~0u;
    Falcor::uint2 mSurfaceResourceSize = {0, 0};
};
} // namespace hrender
