#include "HRenderApp.h"
#include <cstring>
#include "Core/AssetResolver.h"
#include "Core/Pass/ComputePass.h"
#include "Core/Program/ProgramManager.h"
#include "Utils/Timing/Clock.h"
#include "Passes/PhotonAccelerationStructure.h"
#include "Scene/Material/BasicMaterial.h"
#include "Scene/Material/StandardMaterial.h"
#include "Scene/SceneBuilder.h"
#include <args.hxx>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>

using namespace Falcor;
FALCOR_EXPORT_D3D12_AGILITY_SDK

namespace hrender
{
namespace
{
constexpr char kDefaultScene[] = "data/HRender/MaterialProbe.pyscene";
constexpr char kCornellLegacy[] = "data/HRender/scenes/water-caustic/waterCaustic.pyscene";
constexpr char kCornellPhysical[] = "data/HRender/scenes/water-caustic/waterCausticPhysical.pyscene";
struct ScenePreset
{
    const char* label;
    const char* path;
};
constexpr std::array<ScenePreset, 13> kScenePresets = {{
    {"Cornell box / water", kCornellPhysical},
    {"Glass sphere (Lens focus)", "data/HRender/scenes/caustic-benchmarks/lens-focus.pyscene"},
    {"Curved sphere / colored lens", "data/HRender/scenes/caustic-benchmarks/colored-lens-curved-receiver.pyscene"},
    {"Glass ring", "data/HRender/scenes/caustic-benchmarks/glass-ring.pyscene"},
    {"Glass ring / colored light", "data/HRender/scenes/caustic-benchmarks/glass-ring-mixed.pyscene"},
    {"Stepped pool", "data/HRender/scenes/caustic-benchmarks/courtyard-pool.pyscene"},
    {"SMS 2020 Double Slab", "output/SSPM-Paper-Scenes/SMS-2020-Fig18/slab_falcor9.xml"},
    {"PSMS 2025 Reflective Plane", "output/SSPM-Paper-Scenes/PSMS-2025-Plane/plane_falcor9.pyscene"},
    {"Arcade (Game GI)", "media/Arcade/Arcade.pyscene"},
    {"Bistro Interior Wine (ReSTIR)", "D:/Project/Thesis/Unused Scenes/Bistro/BistroInterior_Wine.pyscene"},
    {"Bistro Exterior (ReSTIR)", "D:/Project/Thesis/Unused Scenes/Bistro/BistroExterior.pyscene"},
    {"Sun Temple (ReSTIR GI)", "D:/Project/Thesis/Unused Scenes/SunTemple/SunTemple.pyscene"},
    {"Living Room (ReSTIR)", "D:/Project/Thesis/Unused Scenes/living-room-3/livingRoom.pyscene"},
}};
constexpr uint32_t kCornellPreset = 1;
constexpr uint32_t kPaperPreset = 7;

std::filesystem::path resolveScenePresetPath(const char* rawPath)
{
    std::error_code ec;
    std::filesystem::path p(rawPath);
    if (p.is_absolute() && std::filesystem::is_regular_file(p, ec)) return p;
    for (auto folder = getRuntimeDirectory(); !folder.empty(); folder = folder.parent_path())
    {
        auto candidate = folder / p;
        if (std::filesystem::is_regular_file(candidate, ec)) return candidate;
        if (folder == folder.root_path()) break;
    }
    return {};
}

const char* cornellScene(const Options& options)
{
    return options.gameConsistentTransport || options.renderer == "sspm-gi" || options.renderer == "sspm-quality" || options.renderer == "sspm-realtime" ?
        kCornellPhysical : kCornellLegacy;
}

std::filesystem::path findPaperScene()
{
    return resolveScenePresetPath(kScenePresets[kPaperPreset - 1].path);
}

uint32_t scenePreset(const std::filesystem::path& path)
{
    // Match both the source asset tree used by the launcher and the deployed copy.
    const auto localName = path.parent_path().filename() / path.filename();
    if (localName == "water-caustic/waterCaustic.pyscene") return kCornellPreset;
    for (uint32_t i = 0; i < kScenePresets.size(); ++i)
    {
        const std::filesystem::path preset = kScenePresets[i].path;
        if (localName == preset.parent_path().filename() / preset.filename()) return i + 1;
    }
    return 0;
}

struct ProbeResult
{
    float4 guideNormalRoughness;
    float4 sampleDirectionPdf;
    float4 sampleWeightValid;
    float4 evalSamplePdf;
    float4 evalDirectionCos;
    float4 materialInfo;
};
static_assert(sizeof(ProbeResult) == 96);
class PreviewPass final : public hrender::RenderPass
{
public:
    explicit PreviewPass(std::function<void(RenderContext*)> render) : hrender::RenderPass("DesktopPreview"), mRender(std::move(render)) {}
    void execute(RenderContext* context) override { mRender(context); acknowledgeRefresh(); }
private:
    std::function<void(RenderContext*)> mRender;
};
class ReferenceMean final : public hrender::RenderPass
{
public:
    ReferenceMean() : hrender::RenderPass("ReferenceFilmMean") {}
    bool initialize(RenderContext* context, const ResourceManager::SharedPtr& resources) override
    {
        if (!RenderPass::initialize(context, resources)) return false;
        resources->requestTextureResource("referenceMean"); resources->initializeResources();
        mpCompute = ComputePass::create(resources->getDevice(), "HRender/Shaders/SSPMQuality/ReferenceMean.cs.slang");
        return true;
    }
    void execute(RenderContext* context) override
    {
        const auto& frame=mpResources->getFrameState();
        if (!frame.historyValid || std::memcmp(&frame.viewProjection,&frame.previousViewProjection,sizeof(float4x4))!=0) mSamples=0;
        auto var=mpCompute->getRootVar();
        var["gInput"]=mpResources->getTexture("finalOutput");var["gMean"]=mpResources->getTexture("referenceMean");
        var["MeanCB"]["screenDim"]=mpResources->getScreenSize();var["MeanCB"]["samples"]=mSamples++;
        mpCompute->execute(context,uint3(mpResources->getScreenSize(),1)); acknowledgeRefresh();
    }
    uint32_t samples() const { return mSamples; }
private:
    ref<ComputePass> mpCompute;
    uint32_t mSamples=0;
};
nlohmann::ordered_json toJson(const float4& v) { return {v.x, v.y, v.z, v.w}; }
void require(bool condition, const std::string& message)
{
    if (!condition) FALCOR_THROW("HRender validation failed: {}", message);
}
void validateTransportMaterials(const ref<Scene>& scene)
{
    for (const auto& material : scene->getMaterials())
    {
        // 通量密度无法还原一般 BRDF。拒绝静默把混合/金属材质当 Lambert。
        bool supported = material->getType() == MaterialType::PBRTDiffuse || material->getType() == MaterialType::PBRTDielectric;
        if (auto standard = dynamic_ref_cast<StandardMaterial>(material))
        {
            // The importer represents a mesh emitter as a Standard material. Camera rays
            // collect its emission and continue with its native BSDF. Only PBRTDiffuse
            // is a terminal irradiance receiver in TransportSampling.slang.
            const bool opaqueEmitter = standard->isEmissive() && standard->getSpecularTransmission() == 0.f &&
                standard->getDiffuseTransmission() == 0.f;
            supported = opaqueEmitter ||
                (standard->getSpecularTransmission() >= 1.f - 1e-6f && !standard->isThinSurface());
        }
        if (!supported) FALCOR_THROW("Transport A requires explicit diffuse receivers, solid dielectrics or opaque mesh emitters. Unsupported material: {}", material->getName());
    }
}
} // namespace

HRenderApp::HRenderApp(const SampleAppConfig& config, Options options) : SampleApp(config), mOptions(std::move(options))
{
    mBatchBaseOptions = mOptions;
    mBatchBaseOptions.batchJobsPath.clear();
    mReport = {{"stage", "P0-P2"}, {"renderer", "desktop-raster-material-preview"}, {"photonAlgorithmsMigrated", false},
               {"vrEnabled", false}, {"success", false}, {"sceneLoads", 0}, {"resizeEvents", 0}};
}

void HRenderApp::applyCameraOptionsToScene(const ref<Scene>& scene, const Options& options, bool restoreInitialPose)
{
    if (!scene || !scene->getCamera()) return;
    auto camera = scene->getCamera();
    if (restoreInitialPose)
    {
        camera->setPosition(mSceneInitialCamPos);
        camera->setTarget(mSceneInitialCamTarget);
        camera->setUpVector(mSceneInitialCamUp);
        camera->setFocalLength(mSceneInitialCamFocal);
    }
    const auto fname = mLoadedScene.empty() ? options.scene.filename().string() : mLoadedScene.filename().string();
    const bool isWaterCornell = fname == "waterCaustic.pyscene" || fname == "waterCausticPhysical.pyscene";
    if (options.renderer != "preview" && (options.cameraFocalLengthExplicit || isWaterCornell))
        camera->setFocalLength(options.cameraFocalLength);
    if (options.cameraPosOverride)
        camera->setPosition(*options.cameraPosOverride);
    if (options.cameraTargetOverride)
        camera->setTarget(*options.cameraTargetOverride);
    if (options.cameraTargetY || options.cameraTargetZ)
    {
        auto aim = camera->getTarget();
        if (options.cameraTargetY) aim.y = *options.cameraTargetY;
        if (options.cameraTargetZ) aim.z = *options.cameraTargetZ;
        camera->setTarget(aim);
    }
    if (options.cameraOffsetX != 0.f || options.cameraOffsetZ != 0.f)
    {
        const float3 offset(options.cameraOffsetX, 0, options.cameraOffsetZ);
        camera->setPosition(camera->getPosition() + offset);
        camera->setTarget(camera->getTarget() + offset);
    }
}

void HRenderApp::startBatchJob(RenderContext* context, const nlohmann::json& job, bool isInitialLoad)
{
    if (!isInitialLoad) context->submit(true);

    Options next = mBatchBaseOptions;
    mCurrentBatchJobName = job.value("name", "job_" + std::to_string(mBatchJobIndex));
    if (job.contains("renderer")) next.renderer = job.at("renderer").get<std::string>();
    else if (next.renderer == "preview") next.renderer = "sspm-gi";
    if (job.contains("scene")) next.scene = job.at("scene").get<std::string>();
    next.frames = job.value("frames", 64u);
    // A pose supplied at scene load also changes the initial photon anchor.
    // A later cut reproduces moving from the launch view to an inspected view.
    mBatchCameraCut = {};
    if (job.contains("cameraCut"))
    {
        const auto& cut = job.at("cameraCut");
        auto vector3 = [&](const char* name) {
            const auto& a = cut.at(name);
            require(a.is_array() && a.size() == 3, "cameraCut expects three-component vectors");
            return float3(a[0].get<float>(), a[1].get<float>(), a[2].get<float>());
        };
        auto& pose = mBatchCameraCut;
        pose.frame = cut.at("frame").get<uint32_t>();
        pose.position = vector3("position");
        pose.target = vector3("target");
        pose.up = vector3("up");
        require(pose.frame > 0 && pose.frame <= next.frames, "cameraCut frame outside batch job");
        const float basis = length(cross(pose.target - pose.position, pose.up));
        require(std::isfinite(basis) && basis > 1e-8f, "degenerate cameraCut pose");
    }
    if (job.contains("photonCount"))
    {
        next.photonCount = job.at("photonCount").get<uint32_t>();
        next.photonCountExplicit = true;
    }
    if (job.contains("photonMaxBounces")) next.photonMaxBounces = job.at("photonMaxBounces").get<uint32_t>();
    if (job.contains("giRisCandidates")) next.giRisCandidates = job.at("giRisCandidates").get<uint32_t>();
    if (job.contains("giSingleFrame")) next.giSingleFrame = job.at("giSingleFrame").get<bool>();
    if (job.contains("seed")) next.seed = job.at("seed").get<uint32_t>();
    next.profileGpu = job.value("profileGpu", false);
    if (next.profileGpu && !mpSceneUpdateTimer)
        mpSceneUpdateTimer = GpuTimer::create(getDevice());
    next.tonemapDisplay = job.value("tonemap", false);
    if (job.contains("display") && !job.at("display").get<std::string>().empty())
        next.display = job.at("display").get<std::string>();
    next.exposureStops = job.value("exposureStops", 0.f);
    next.gameCutawayCamera = job.value("cutawayCamera", false);
    next.animateSceneProps = job.value("animateProps", false);
    next.waterChangeAtFrame = job.value("waterChangeAtFrame", 0u);
    next.waterMotion = job.value("waterMotion", false);
    next.waterDeformation = job.value("waterDeformation", 0.025f);
    if (job.contains("cameraFocalLength"))
    {
        next.cameraFocalLength = job.at("cameraFocalLength").get<float>();
        next.cameraFocalLengthExplicit = true;
    }
    if (job.contains("cameraPos") && job.at("cameraPos").is_array() && job.at("cameraPos").size() == 3u)
    {
        const auto& a = job.at("cameraPos");
        next.cameraPosOverride = float3(a[0].get<float>(), a[1].get<float>(), a[2].get<float>());
    }
    if (job.contains("cameraTarget") && job.at("cameraTarget").is_array() && job.at("cameraTarget").size() == 3u)
    {
        const auto& a = job.at("cameraTarget");
        next.cameraTargetOverride = float3(a[0].get<float>(), a[1].get<float>(), a[2].get<float>());
    }
    next.cameraOffsetX = job.value("cameraOffsetX", 0.f);
    next.cameraOffsetZ = job.value("cameraOffsetZ", 0.f);
    next.cameraStepX = job.value("cameraStepX", 0.f);
    next.cameraStepZ = job.value("cameraStepZ", 0.f);
    next.cameraStepYaw = job.value("cameraStepYaw", 0.f);
    next.cameraMotionStart = job.value("cameraMotionStart", 0u);
    next.cameraMotionEnd = job.value("cameraMotionEnd", 0u);
    if (job.contains("videoRawOut") && !job.at("videoRawOut").get<std::string>().empty())
    {
        const auto rawStr = job.at("videoRawOut").get<std::string>();
        next.videoRawOut = (rawStr.rfind("\\\\.\\pipe\\", 0) == 0u)
            ? std::filesystem::path(rawStr)
            : std::filesystem::absolute(rawStr);
        next.videoStartFrame = std::max(1u, job.value("videoStartFrame", 1u));
        next.videoEndFrame = job.value("videoEndFrame", 0u);
    }
    if (job.contains("report") && !job.at("report").get<std::string>().empty())
        next.report = std::filesystem::absolute(job.at("report").get<std::string>());
    if (job.contains("screenshotOut") && !job.at("screenshotOut").get<std::string>().empty())
        next.screenshotOut = std::filesystem::absolute(job.at("screenshotOut").get<std::string>());
    if (job.contains("captureDir") && !job.at("captureDir").get<std::string>().empty())
        next.captureDirectory = std::filesystem::absolute(job.at("captureDir").get<std::string>());
    if (job.contains("captureNoRaw"))
        next.captureRaw = !job.at("captureNoRaw").get<bool>();

    mOptions = std::move(next);
    mRenderedFrames = 0;
    mCompleted = false;
    mSceneTimings = nlohmann::ordered_json::array();
    mAppFrameIntervals = nlohmann::ordered_json::array();
    mBatchJobStartTime = std::chrono::steady_clock::now();

    if (isInitialLoad) return;

    configurePipeline(context);

    auto resolveTargetScene = [&](const std::filesystem::path& p) -> std::filesystem::path {
        const std::string raw = p.empty() ? std::string(cornellScene(mOptions)) : p.string();
        std::error_code ec;
        if (std::filesystem::is_regular_file(p, ec)) return p;
        const auto resolved = resolveScenePresetPath(raw.c_str());
        return resolved.empty() ? std::filesystem::path(raw) : resolved;
    };
    const auto desiredPath = resolveTargetScene(mOptions.scene);
    const auto loadedResolved = resolveTargetScene(mLoadedScene);
    std::error_code sameEc;
    const bool sameLoadedScene = mpScene && !mLoadedScene.empty() &&
        std::filesystem::exists(desiredPath, sameEc) && std::filesystem::exists(loadedResolved, sameEc) &&
        std::filesystem::equivalent(desiredPath, loadedResolved, sameEc) && !sameEc &&
        !(mSceneWaterDeformed && mOptions.waterChangeAtFrame == 0u);

    if (sameLoadedScene)
    {
        mpScene->toggleAnimations(mOptions.animateSceneProps);
        mpScene->getCamera()->setIsAnimated(false);
        applyCameraOptionsToScene(mpScene, mOptions, true);
    }
    else
    {
        if (mSceneWaterDeformed) mLoadedScene.clear();
        loadScene(desiredPath, false);
    }

    if (mpPipeline) mpPipeline->clearTimings();
    if (mpVBuffer) mpVBuffer->resetTemporalState();
    if (mpSSPM) mpSSPM->resetEpisodeState(true);
    if (mpResources) mpResources->invalidateHistory();
}

void HRenderApp::onLoad(RenderContext* context)
{
    if (!mOptions.batchJobsPath.empty())
    {
        std::ifstream jf(mOptions.batchJobsPath);
        require(jf.good(), "open --batch-jobs JSON file");
        nlohmann::json parsed;
        jf >> parsed;
        mBatchJobs = parsed.is_object() && parsed.contains("jobs") ? parsed.at("jobs") : parsed;
        require(mBatchJobs.is_array() && !mBatchJobs.empty(), "--batch-jobs requires a non-empty JSON array of jobs");
        mBatchJobIndex = 0;
        startBatchJob(context, mBatchJobs[0], true);
    }
    else
    {
        mBatchJobStartTime = std::chrono::steady_clock::now();
    }
    if (mOptions.profileGpu && !mpSceneUpdateTimer) mpSceneUpdateTimer = GpuTimer::create(getDevice());
    auto& resolver = AssetResolver::getDefaultResolver();
    resolver.addSearchPath(getRuntimeDirectory());
    resolver.addSearchPath(getRuntimeDirectory() / "data");
    mPaperScenePath = findPaperScene();
    mpResources = std::make_shared<ResourceManager>(getDevice(), getTargetFbo()->getWidth(), getTargetFbo()->getHeight());
    mpResources->registerLegacyDesktopResources();
    mpResources->initializeResources();
    configurePipeline(context);
    mReport["adapter"] = getDevice()->getInfo().adapterName;
    if (mOptions.auxiliaryPrecisionProbe) validateAuxiliaryPrecision(context);
    if (!mOptions.clearOnly)
    {
        const char* defaultScene = mOptions.renderer == "preview" || mOptions.selfTest ? kDefaultScene : cornellScene(mOptions);
        loadScene(mOptions.scene.empty() ? std::filesystem::path(defaultScene) : mOptions.scene);
    }
    if (mOptions.selfTest) validateResources(context);
    if (mOptions.asProbe)
    {
        PhotonAccelerationStructure probe(getDevice());
        const auto result = probe.runProbe(context);
        auto cases = nlohmann::ordered_json::array();
        for (const auto& item : result.cases)
        {
            auto hits = nlohmann::ordered_json::array();
            for (const auto& hit : item.hits) hits.push_back({hit.x, hit.y, hit.z, hit.w});
            cases.push_back({{"name", item.name}, {"passed", item.passed}, {"hits", hits}});
        }
        mReport["photonAsProbe"] = {{"passed", result.passed}, {"overflowRejected", result.overflowRejected}, {"cases", cases}};
        require(result.passed, "photon AS mask, index, lifetime and overflow probe");
    }
}

void HRenderApp::configurePipeline(RenderContext* context)
{
    const bool isGiPreset = mOptions.renderer == "sspm-gi";
    const bool game = mOptions.renderer == "sspm-game" || isGiPreset;
    const bool canUpdateGameInPlace = game && !mOptions.referenceFilmMean &&
        mpPipeline && mpVBuffer && mpSSPM && !mpDenoise && !mpAdaptiveSSPM && !mpAdaptiveSSPMV6 &&
        !mpQuality && !mpRealtime && !mpReferenceMean && !mpRTPM && !mpFalcorGraph && !mpGameGI;

    if (!canUpdateGameInPlace)
    {
        mpPipeline = std::make_unique<RenderingPipeline>(mpResources);
        mpPipeline->setProfilingEnabled(mOptions.profileGpu);
        mpVBuffer.reset();
        mpSSPM.reset();
        mpAdaptiveSSPM.reset();
        mpAdaptiveSSPMV6.reset();
        mpQuality.reset();
        mpRealtime.reset();
        mpReferenceMean.reset();
        mpRTPM.reset();
        mpFalcorGraph.reset();
        mpGameGI.reset();
        mpDenoise.reset();
    }
    else
    {
        mpPipeline->setProfilingEnabled(mOptions.profileGpu);
    }
    if (!mpDisplayToneMap)
        mpDisplayToneMap = FullScreenPass::create(getDevice(), "HRender/Shaders/DisplayToneMap.ps.slang");
    if (mOptions.renderer == "restir-pt" || mOptions.renderer == "restir-pt-nrd" || mOptions.renderer == "pathtracer-gt")
    {
        mOptions.denoise = (mOptions.renderer == "restir-pt-nrd");
        const auto gmode = mOptions.renderer == "restir-pt-nrd" ? FalcorGraphPass::Mode::ReSTIRPT_NRD :
            (mOptions.renderer == "pathtracer-gt" ? FalcorGraphPass::Mode::PathTracerGT : FalcorGraphPass::Mode::ReSTIRPT);
        mpFalcorGraph = std::make_shared<FalcorGraphPass>(gmode, mOptions.photonMaxBounces);
        mpPipeline->addPass(mpFalcorGraph, context);
    }
    else if (mOptions.renderer == "sspm-quality")
    {
        auto settings = mOptions.quality;
        settings.photonCount = mOptions.photonCount;
        settings.seed = mOptions.seed;
        settings.profile = mOptions.profileGpu;
        settings.caustic = mOptions.enableCaustic;
        settings.global = mOptions.enableGlobal;
        mpQuality = std::make_shared<QualitySSPM>(settings);
        mpPipeline->addPass(mpQuality, context);
    }
    else if (mOptions.renderer == "sspm-realtime")
    {
        auto settings = mOptions.realtime;
        settings.photonCount = mOptions.photonCount;
        settings.seed = mOptions.seed;
        settings.profile = mOptions.profileGpu;
        settings.caustic = mOptions.enableCaustic;
        settings.global = mOptions.enableGlobal;
        settings.causticRadius = mOptions.quality.causticRadius;
        settings.globalRadius = mOptions.quality.globalRadius;
        settings.splitCamera = mOptions.quality.splitCamera;
        settings.jitter = mOptions.quality.jitter;
        settings.nativeReceivers = mOptions.quality.nativeReceivers;
        settings.anisotropic = mOptions.quality.anisotropic;
        if (settings.densityInputsOnly || settings.density.mode) settings.maxBounces = mOptions.photonMaxBounces;
        mpRealtime = std::make_shared<RealtimeSSPM>(settings);
        mpPipeline->addPass(mpRealtime, context);
    }
    else if (mOptions.renderer == "preview")
    {
        mpPipeline->addPass(std::make_shared<PreviewPass>([this](RenderContext* renderContext)
        {
            if (!mpScene) return;
            if (!mpPreview)
            {
                ProgramDesc desc;
                desc.addShaderModules(mpScene->getShaderModules());
                desc.addShaderLibrary("HRender/Shaders/DesktopPreview.3d.slang").vsEntry("vsMain").psEntry("psMain");
                desc.addTypeConformances(mpScene->getTypeConformances());
                mpPreview = RasterPass::create(getDevice(), desc, mpScene->getSceneDefines());
            }
            mpPreview->getState()->setFbo(getTargetFbo());
            mpScene->rasterize(renderContext, mpPreview->getState().get(), mpPreview->getVars().get());
        }), context);
    }
    else
    {
        if (!canUpdateGameInPlace)
            mpVBuffer = std::make_shared<VBufferPM>(getDevice());
        if (isGiPreset)
        {
            if (!mOptions.photonCountExplicit && mOptions.photonCount == 3000000u)
                mOptions.photonCount = 650000u;
            if (mOptions.photonMaxBounces == 10u)
                mOptions.photonMaxBounces = 8u;
            mOptions.samplingMode = 0u;
            mOptions.gameCameraPolicy = 1u;
            mOptions.gameConsistentTransport = true;
            mOptions.gameSurfaceFlux = true;
            mOptions.gameSplitEstimate = true;
            mOptions.gameSmoothGlobal = true;
            mOptions.gameSurfaceBoundary = 7u;
            mOptions.gameAdaptiveGuide = true;
            mOptions.gameSurfaceGlobal = true;
            mOptions.gameCausticFootprint = true;
            mOptions.gameReferenceAlignment = 3u;
            mOptions.gameWorldFootprint = 2u;
            mOptions.gameCausticScanline = CausticScanline::kLinePyramidMode;
            mOptions.gamePhotonWorkMode = 256u | 32u | 16u;
            mOptions.gamePhotonSplitDepth = 6u;
            mOptions.gameFresnelReflection = true;
            mOptions.gameDecoupledDirect = true;
            mOptions.gameGeneralPbr = true;
            mOptions.gamePureScreenGi = true;
            mOptions.gameTemporalReuse = !mOptions.giSingleFrame;
            mOptions.gamePhotonSequence = 2u;
            mOptions.gameGlobalRetention = 1.f;
            mOptions.gameRouletteMode = 3u;
            mOptions.gameEmissionStrata = 1u;
            mOptions.gameStatisticsMode = 0u;
            mOptions.gameSurfaceMode = 0u;
            mOptions.gameBeamAggregation = false;
            mOptions.gameStructuredCaustics = 0u;
            mOptions.gameFluxField = 0u;
            mOptions.gameFluxFieldFractional = false;
            mOptions.gameFluxFieldMode = 0u;
            mOptions.gameTerminalFluxField = false;
            mOptions.gameCacheReceiverGeometry = false;
            mOptions.gamePhotonTailPolicy = 0u;
            mOptions.gamePhotonPathStats = false;
            mOptions.gamePhotonTraceOnly = false;
            mOptions.gameGlobalRefractedSupport = false;
            mOptions.gameGlobalPageHalo = false;
            mOptions.gameIndependentDeposit = false;
            mOptions.gameGlobalComponent = 0u;
            mOptions.gamePhotonDiagnostics = false;
            mOptions.gameScatterSampling = 0u;
            mOptions.gameIndirectRadius = 7u;
            mOptions.gameDepositMode = 0u;
            mOptions.gameDensityMode = 0u;
            mOptions.gameTraceMode = 0u;
            mOptions.gameFastDensity = false;
            mOptions.gameCacheLightLayout = false;
        }
        if (game) { mOptions.denoise = false; mOptions.bilateral = false; mOptions.regenerateEveryFrame = true; }
        mpVBuffer->setTransmissionPolicy(game ? mOptions.gameCameraPolicy : 0u);
        mpVBuffer->setConsistentTransport(game && mOptions.gameConsistentTransport);
        mpVBuffer->setCutawayCamera(game && mOptions.gameCutawayCamera);
        mpVBuffer->setGameReceiverMetadata(game && (mOptions.gameSurfaceMode != 0u || mOptions.gameSplitEstimate));
        mpVBuffer->setMinimalVBuffer(game && mOptions.captureChannels.empty() && mOptions.display == "finalOutput" && mOptions.gameSurfaceMode < 3u);
        mpVBuffer->setFresnelReflection(game && mOptions.gameFresnelReflection);
        mpVBuffer->setWriteHitInfo(game && mOptions.gameDecoupledDirect);
        mpVBuffer->setGeneralPbr(game && mOptions.gameGeneralPbr);
        mpVBuffer->setTemporalJitter(game && mOptions.gameGeneralPbr && mOptions.gameTemporalReuse);
        const bool adaptive = mOptions.renderer == "sspm-adaptive" || mOptions.renderer == "sspm-v6";
        mpVBuffer->setAdaptiveSSPM(adaptive);
        mpVBuffer->setEnhancedReceiverCoverage(mOptions.renderer == "sspm-v6");
        if (adaptive) mOptions.samplingMode = 0;
        mpVBuffer->setSamplingMode(mOptions.renderer == "sspm-v6" && mOptions.legacyCameraSampling ? 1u : mOptions.samplingMode);
        if (!canUpdateGameInPlace)
            mpPipeline->addPass(mpVBuffer, context);
        if (mOptions.renderer == "sspm" || game)
        {
            SSPM::Settings settings;
            settings.photonCount = mOptions.photonCount;
            settings.maxBounces = mOptions.photonMaxBounces;
            settings.photonSequence = mOptions.gamePhotonSequence;
            settings.randomSeed = mOptions.seed;
            settings.samplingMode = mOptions.samplingMode;
            settings.enableGlobal = mOptions.enableGlobal;
            settings.enableCaustic = mOptions.enableCaustic;
            settings.useBilateralFilter = mOptions.bilateral;
            settings.regenerateEveryFrame = mOptions.regenerateEveryFrame;
            settings.gameMode = game;
            settings.weightedCamera = game && mOptions.gameCameraPolicy != 0u;
            settings.consistentTransport = game && mOptions.gameConsistentTransport;
            settings.adaptiveGuide = game && mOptions.gameAdaptiveGuide;
            settings.surfaceGlobal = game && mOptions.gameSurfaceGlobal;
            settings.causticFootprint = game && mOptions.gameCausticFootprint;
            settings.referenceAlignment = game ? mOptions.gameReferenceAlignment : 0u;
            settings.worldFootprint = game ? mOptions.gameWorldFootprint : 0u;
            settings.structuredCaustics = game ? mOptions.gameStructuredCaustics : 0u;
            settings.fluxField = game ? mOptions.gameFluxField : 0u;
            settings.fluxFieldFractional = game && mOptions.gameFluxFieldFractional;
            settings.fluxFieldMode = game ? mOptions.gameFluxFieldMode : 0u;
            settings.causticScanline = game ? mOptions.gameCausticScanline : 0u;
            settings.terminalFluxField = game && mOptions.gameTerminalFluxField;
            settings.cacheReceiverGeometry = game && mOptions.gameCacheReceiverGeometry;
            settings.photonWorkMode = game ? mOptions.gamePhotonWorkMode : 0u;
            settings.photonSplitDepth = game ? mOptions.gamePhotonSplitDepth : 0u;
            settings.photonTailPolicy = game ? mOptions.gamePhotonTailPolicy : 0u;
            settings.photonTailRetention = mOptions.gamePhotonTailRetention;
            settings.photonPathStats = game && mOptions.gamePhotonPathStats;
            settings.photonTraceOnly = game && mOptions.gamePhotonTraceOnly;
            settings.globalRefractedSupport = game && mOptions.gameGlobalRefractedSupport;
            settings.globalPageHalo = game && mOptions.gameGlobalPageHalo;
            settings.fresnelReflection = game && mOptions.gameFresnelReflection;
            settings.decoupledDirect = game && mOptions.gameDecoupledDirect;
            settings.generalPbrGI = game && mOptions.gameGeneralPbr;
            settings.pureScreenGI = game && mOptions.gamePureScreenGi;
            settings.temporalReuse = game && mOptions.gameTemporalReuse;
            settings.directRisCandidates = mOptions.giRisCandidates;
            settings.diagnosticBeamScale = game ? mOptions.diagnosticBeamScale : 1.f;
            settings.globalReplayInstance = game ? mOptions.globalReplayInstance.value_or(~0u) : ~0u;
            settings.beamAggregation = game && mOptions.gameBeamAggregation;
            settings.beamAggregationLimit = mOptions.gameBeamAggregationLimit;
            settings.profile = mOptions.profileGpu;
            if (game)
            {
                settings.rejectionProbability = mOptions.gameGlobalRetention;
                settings.rouletteMode = mOptions.gameRouletteMode;
                settings.stratifiedEmission = mOptions.gameEmissionStrata != 0u;
                settings.statisticsMode = mOptions.gameStatisticsMode;
                settings.surfaceMode = mOptions.gameSurfaceMode;
                settings.globalComponent = mOptions.gameGlobalComponent;
                settings.photonDiagnostics = mOptions.gamePhotonDiagnostics;
                settings.scatterSampling=mOptions.gameScatterSampling;
                settings.scatterCellSize=mOptions.gameScatterCellSize;
                settings.splitEstimate=mOptions.gameSplitEstimate;
                settings.indirectRadius=mOptions.gameIndirectRadius;
                settings.depositMode=mOptions.gameDepositMode;
                settings.densityMode=mOptions.gameDensityMode;
                settings.traceMode=mOptions.gameTraceMode;
                settings.fastDensity=mOptions.gameFastDensity;
                settings.cacheLightLayout=mOptions.gameCacheLightLayout;
                settings.surfaceFlux=mOptions.gameSurfaceFlux;
                settings.smoothGlobal=mOptions.gameSmoothGlobal;
                settings.surfaceBoundary=mOptions.gameSurfaceBoundary;
                settings.independentDeposit = mOptions.gameIndependentDeposit;
            }
            if (canUpdateGameInPlace)
            {
                mpSSPM->setSettings(settings);
            }
            else
            {
                mpSSPM = std::make_shared<SSPM>(settings);
                mpPipeline->addPass(mpSSPM, context);
            }
        }
        if (mOptions.renderer == "sspm-adaptive")
        {
            AdaptiveSSPM::Settings settings;
            settings.photonCount = mOptions.photonCount;
            settings.randomSeed = mOptions.seed;
            settings.enableGlobal = mOptions.enableGlobal;
            settings.enableCaustic = mOptions.enableCaustic;
            settings.regenerateEveryFrame = mOptions.regenerateEveryFrame;
            settings.minRadius = mOptions.kernelMinRadius;
            settings.maxRadius = mOptions.kernelMaxRadius;
            settings.targetPhotons = mOptions.kernelTargetPhotons;
            settings.normalThreshold = mOptions.kernelNormalThreshold;
            settings.planeTolerance = mOptions.kernelPlaneTolerance;
            mpAdaptiveSSPM = std::make_shared<AdaptiveSSPM>(settings);
            mpPipeline->addPass(mpAdaptiveSSPM, context);
        }
        if (mOptions.renderer == "sspm-v6")
        {
            AdaptiveSSPMV6::Settings settings;
            settings.photonCount = mOptions.photonCount;
            settings.randomSeed = mOptions.seed;
            settings.enableGlobal = mOptions.enableGlobal;
            settings.enableCaustic = mOptions.enableCaustic;
            settings.regenerateEveryFrame = mOptions.regenerateEveryFrame;
            settings.minRadius = mOptions.kernelMinRadius;
            settings.maxRadius = mOptions.kernelMaxRadius;
            settings.targetPhotons = mOptions.kernelTargetPhotons;
            settings.normalThreshold = mOptions.kernelNormalThreshold;
            settings.planeTolerance = mOptions.kernelPlaneTolerance;
            settings.opaqueFastPath = !mOptions.referencePhotonTraversal;
            settings.crossfitBandwidth = !mOptions.coupledV6Bandwidth;
            settings.coverageEnabled = !mOptions.disableV6Coverage;
            settings.auxiliaryCellAggregation = mOptions.v6AuxCellBins;
            settings.activeBinCapacity = mOptions.v6AuxBinCapacity;
            mpAdaptiveSSPMV6 = std::make_shared<AdaptiveSSPMV6>(settings);
            mpPipeline->addPass(mpAdaptiveSSPMV6, context);
        }
        if (mOptions.renderer == "rtpm")
        {
            RTPM::Config config;
            config.photonCount = mOptions.photonCount;
            config.seed = mOptions.seed;
            config.samplingMode = mOptions.samplingMode;
            config.collectGlobal = mOptions.enableGlobal;
            config.collectCaustic = mOptions.enableCaustic;
            config.causticCapacity = mOptions.causticCapacity;
            config.globalCapacity = mOptions.globalCapacity;
            mpRTPM = std::make_shared<RTPM>(config);
            mpPipeline->addPass(mpRTPM, context);
        }
        if ((mpSSPM || mpRTPM) && !game)
        {
            mpDenoise = std::make_shared<DenoiseAndShade>(bool(mpRTPM));
            mpDenoise->setEnabled(mOptions.denoise);
            mpPipeline->addPass(mpDenoise, context);
        }
    }
    if (mOptions.referenceFilmMean)
    {
        mpReferenceMean = std::make_shared<ReferenceMean>();
        mpPipeline->addPass(mpReferenceMean, context);
    }
    mpResources->clearAll(context); // Includes channels newly requested while initializing passes.
    if (mpScene && !canUpdateGameInPlace) mpPipeline->setScene(mpScene);
    mpResources->invalidateHistory();
    mReport["stage"] = mpRealtime ? "SSPM realtime RT0-RT2" : mpQuality ? "SSPM quality Q0-Q6" : ((mpAdaptiveSSPM || mpAdaptiveSSPMV6) ? "SSPM optimization" : (mOptions.renderer == "preview" ? "P0-P2" : "P3-P6"));
    mReport["renderer"] = mOptions.renderer;
    if (mOptions.renderer == "sspm-game") mReport["stage"] = "SSPM game S2 camera and composition";
    mReport["photonAlgorithmsMigrated"] = bool(mpSSPM || mpRTPM || mpAdaptiveSSPM || mpAdaptiveSSPMV6 || mpQuality || mpRealtime || mpGameGI);
    mReport["samplingMode"] = mOptions.samplingMode;
    mReport["denoise"] = (mpAdaptiveSSPM || mpAdaptiveSSPMV6 || mpQuality || mpRealtime || mpGameGI) ? false : mOptions.denoise;
    mReport["seed"] = mOptions.seed;
    mReport["photonCount"] = mpGameGI ? mpGameGI->getSettings().photonBudget : mOptions.photonCount;
}

void HRenderApp::loadScene(const std::filesystem::path& path, bool fromPicker)
{
    const uint32_t preset = scenePreset(path);
    const bool fixedBudget = mOptions.renderer == "sspm-realtime" && mOptions.realtime.density.mode != 0;
    const bool enterPaper = fromPicker && preset == kPaperPreset && !fixedBudget && !mpFalcorGraph && !mpGameGI && mOptions.renderer != "sspm-gi" && !mOptions.gameGeneralPbr && !mOptionsBeforePaperScene;
    const bool leavePaper = fromPicker && preset != kPaperPreset && mOptionsBeforePaperScene.has_value();
    std::optional<Options> replacement;
    if (enterPaper)
    {
        replacement = mOptions;
        replacement->renderer = "sspm";
        replacement->display = "finalOutput";
        replacement->gameConsistentTransport = false;
        replacement->samplingMode = 0;
        replacement->gamePhotonSequence = 0;
        replacement->denoise = false;
        replacement->bilateral = false;
        replacement->referenceFilmMean = false;
        replacement->regenerateEveryFrame = true;
    }
    else if (leavePaper) replacement = mOptionsBeforePaperScene;

    if (fromPicker && mpScene && !mLoadedScene.empty() && !enterPaper && !leavePaper)
    {
        std::error_code sameEc;
        if (std::filesystem::equivalent(path, mLoadedScene, sameEc) && !sameEc)
            return;
    }

    if (fromPicker)
    {
        auto clearSceneCamOverrides = [](Options& opt)
        {
            opt.cameraFocalLength = 66.f;
            opt.cameraFocalLengthExplicit = false;
            opt.cameraPosOverride.reset();
            opt.cameraTargetOverride.reset();
            opt.cameraTargetY.reset();
            opt.cameraTargetZ.reset();
            opt.cameraOffsetX = 0.f;
            opt.cameraOffsetZ = 0.f;
            opt.cameraStepX = 0.f;
            opt.cameraStepZ = 0.f;
            opt.cameraStepYaw = 0.f;
            opt.cameraMotionStart = 0;
            opt.cameraMotionEnd = 0;
        };
        clearSceneCamOverrides(mOptions);
        if (replacement) clearSceneCamOverrides(*replacement);
        mBatchCameraCut.frame = 0;
    }

    const auto& options = replacement ? *replacement : mOptions;
    // Import (using binary SceneCache for non-temporary assets) and validate before replacing the displayed scene or renderer.
    SceneBuilder::Flags buildFlags = SceneBuilder::Flags::Default;
    {
        std::error_code tmpEc;
        const auto absScene = std::filesystem::weakly_canonical(path, tmpEc);
        const auto tmpRoot = std::filesystem::weakly_canonical(std::filesystem::temp_directory_path(tmpEc), tmpEc);
        std::string absStr = absScene.generic_string();
        std::string tmpStr = tmpRoot.generic_string();
        std::transform(absStr.begin(), absStr.end(), absStr.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        std::transform(tmpStr.begin(), tmpStr.end(), tmpStr.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        const bool inTempDir = !tmpStr.empty() && absStr.rfind(tmpStr, 0) == 0;
        if (!inTempDir && !options.selfTest && !options.exerciseLifecycle)
            buildFlags |= SceneBuilder::Flags::UseCache;
    }
    auto scene = SceneBuilder(getDevice(), path, Settings(), buildFlags).getScene();
    if (options.gameConsistentTransport && !options.gameGeneralPbr && options.renderer != "sspm-gi") validateTransportMaterials(scene);
    auto camera = scene->getCamera();
    camera->setAspectRatio(float(getTargetFbo()->getWidth()) / getTargetFbo()->getHeight());
    scene->toggleAnimations(options.animateSceneProps);
    camera->setIsAnimated(false);
    mSceneInitialCamPos = camera->getPosition();
    mSceneInitialCamTarget = camera->getTarget();
    mSceneInitialCamUp = camera->getUpVector();
    mSceneInitialCamFocal = camera->getFocalLength();
    mSceneWaterDeformed = false;
    if (!fromPicker || preset <= kCornellPreset)
    {
        const auto fname = path.filename().string();
        const bool isWaterCornell = fname == "waterCaustic.pyscene" || fname == "waterCausticPhysical.pyscene";
        if (options.renderer != "preview" && (options.cameraFocalLengthExplicit || isWaterCornell))
            camera->setFocalLength(options.cameraFocalLength);
        if (options.cameraPosOverride)
            camera->setPosition(*options.cameraPosOverride);
        if (options.cameraTargetOverride)
            camera->setTarget(*options.cameraTargetOverride);
        if (options.cameraTargetY || options.cameraTargetZ)
        {
            auto aim = camera->getTarget();
            if (options.cameraTargetY) aim.y = *options.cameraTargetY;
            if (options.cameraTargetZ) aim.z = *options.cameraTargetZ;
            camera->setTarget(aim);
        }
        if (options.cameraOffsetX != 0.f || options.cameraOffsetZ != 0.f)
        {
            const float3 offset(options.cameraOffsetX, 0, options.cameraOffsetZ);
            camera->setPosition(camera->getPosition() + offset);
            camera->setTarget(camera->getTarget() + offset);
        }
    }
    scene->setCameraController(Scene::CameraControllerType::FirstPerson);
    scene->setCameraSpeed(std::max(0.1f, scene->getSceneBounds().radius() * 0.25f));
    ref<RasterPass> preview;
    if (options.renderer == "preview")
    {
        ProgramDesc desc;
        desc.addShaderModules(scene->getShaderModules());
        desc.addShaderLibrary("HRender/Shaders/DesktopPreview.3d.slang").vsEntry("vsMain").psEntry("psMain");
        desc.addTypeConformances(scene->getTypeConformances());
        preview = RasterPass::create(getDevice(), desc, scene->getSceneDefines());
    }
    const auto previousScene = mpScene;
    if (replacement) std::swap(mOptions, *replacement);
    const auto setPipelineScene = [&](const ref<Scene>& target)
    {
        if (replacement)
        {
            mpScene = target;
            mpResources->setScene(nullptr);
            configurePipeline(getDevice()->getRenderContext());
        }
        else mpPipeline->setScene(target);
    };
    try
    {
        setPipelineScene(scene);
    }
    catch (...)
    {
        if (replacement) std::swap(mOptions, *replacement);
        setPipelineScene(previousScene);
        throw;
    }

    if (enterPaper) mOptionsBeforePaperScene = std::move(replacement);
    if (leavePaper) mOptionsBeforePaperScene.reset();
    mpScene = scene;
    mWaterMeshes.clear(); mpWaterDeform.reset();
    mpPreview = preview;
    mScenePreset = preset;
    mLoadedScene = path;
    mReport["scene"] = path.generic_string();
    mReport["materialCount"] = scene->getMaterialCount();
    mReport["sceneLoads"] = mReport["sceneLoads"].get<uint32_t>() + 1;
}

void HRenderApp::deformWater(RenderContext* context, float amplitude)
{
    if (!mpWaterDeform)
    {
        // This controlled fixture owns vertex motion. Imported-animation TLAS
        // swapping would otherwise restore a stale TLAS after static BLAS
        // compaction; the quality path rejects geometry-change histories.
        mpScene->setIsAnimated(false);
        ProgramDesc desc;
        desc.addShaderModules(mpScene->getShaderModules());
        desc.addShaderLibrary("HRender/Shaders/SSPMQuality/DeformWater.cs.slang").csEntry("main");
        mpWaterDeform = ComputePass::create(getDevice(), desc, mpScene->getSceneDefines());
        for (uint32_t i=0;i<mpScene->getMeshCount();++i)
        {
            const auto& mesh=mpScene->getMesh(MeshID{i});
            const auto material=mpScene->getMaterial(MaterialID{mesh.materialID});
            if (material->getName()!="WaterPhysical" && !(mOptions.renderer == "sspm-game" && material->getName()=="Water")) continue;
            WaterMesh data;data.id=i;
            for (auto* fields : {&data.base,&data.output})
                for (auto& buffer : *fields) buffer=mpResources->createStructuredBuffer(12,mesh.vertexCount);
            mWaterMeshes.push_back(std::move(data));
        }
        require(!mWaterMeshes.empty(), "deformation requires WaterPhysical meshes");
    }
    const std::array<const char*,4> baseNames={"gBasePosition","gBaseNormal","gBaseTangent","gBaseTexcoord"};
    const std::array<const char*,4> outputNames={"gPosition","gNormal","gTangent","gTexcoord"};
    const std::array<const char*,4> meshNames={"positions","normals","tangents","texcrds"};
    for (auto& data : mWaterMeshes)
    {
        const auto& mesh=mpScene->getMesh(MeshID{data.id});
        auto var=mpWaterDeform->getRootVar();mpScene->bindShaderData(var["gScene"]);
        var["DeformCB"]["vertexCount"]=mesh.vertexCount;var["DeformCB"]["vbOffset"]=mesh.vbOffset;
        var["DeformCB"]["initialize"]=!data.initialized;var["DeformCB"]["amplitude"]=amplitude;
        std::map<std::string,ref<Buffer>> output;
        for (uint32_t field=0;field<4;++field)
        {
            var[baseNames[field]]=data.base[field];var[outputNames[field]]=data.output[field];
            output[meshNames[field]]=data.output[field];
        }
        mpWaterDeform->execute(context,mesh.vertexCount,1);
        if (data.id == mWaterMeshes.back().id)
        {
            // Falcor's ordinary BLAS update skips imported static meshes.
            // Dirty a complete rebuild after all meshes in this vertex batch
            // have been written, so ray hits and shading share one geometry.
            mpScene->setBlasUpdateMode(Scene::UpdateMode::Refit);
            mpScene->setBlasUpdateMode(Scene::UpdateMode::Rebuild);
        }
        mpScene->setMeshVertices(MeshID{data.id},output);
        data.initialized=true;
    }
    mSceneWaterDeformed = true;
}

void HRenderApp::onResize(uint32_t width, uint32_t height)
{
    if (!width || !height) return;
    if (mpPipeline) mpPipeline->resize(width, height);
    if (mpScene) mpScene->getCamera()->setAspectRatio(float(width) / height);
    mReport["resizeEvents"] = mReport.value("resizeEvents", 0u) + 1;
}

void HRenderApp::onFrameRender(RenderContext* context, const ref<Fbo>& target)
{
    if (mpSSPM && mOptions.gameSurfaceChangeAtFrame && mRenderedFrames+1 == mOptions.gameSurfaceChangeAtFrame)
    {
        auto settings = mpSSPM->getSettings();
        settings.surfaceMode = mOptions.gameSurfaceChangeTo;
        mpSSPM->setSettings(settings);
        mpVBuffer->setGameReceiverMetadata(settings.surfaceMode != 0u || settings.splitEstimate);
        mOptions.gameSurfaceMode = settings.surfaceMode;
        mpResources->invalidateHistory();
        mReport["controlledSurfaceChange"] = {{"frame",mRenderedFrames+1}, {"mode",settings.surfaceMode}};
    }
    const double previousAppSeconds = getFrameRate().getLastFrameTime();
    if (!mOptions.videoPipe.empty() && mRenderedFrames>=48u && mpScene)
    {
        auto camera=mpScene->getCamera();
        if (!mVideoActive)
        {
            mVideoStream.open(mOptions.videoPipe,std::ios::binary);
            require(mVideoStream.good(),"open framebuffer recording pipe");
            mVideoBasePosition=camera->getPosition();mVideoBaseTarget=camera->getTarget();
            mVideoStart=std::chrono::steady_clock::now();mVideoActive=true;
            mReport["dollyVideo"]={{"width",1920},{"height",1080},{"durationSeconds",8.},
                {"warmupFrames",48},{"amplitudeWorld",.3f},{"rawFramesOnDisk",false},
                {"motionMode",mOptions.dollyMotion},{"offsetUnits",mOptions.dollyMotion==2u?"radians":"world units"},
                {"scope","Real framebuffer timestamps; capture cost excluded from separate performance runs"},
                {"frames",nlohmann::ordered_json::array()}};
        }
        mVideoPoseSeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-mVideoStart).count();
        mVideoOffset=-.15f*(1.f-std::cos(float(std::min(mVideoPoseSeconds,8.)*6.283185307179586/8.)));
        if(mOptions.dollyMotion!=0u)
        {
            const float t=float(std::min(mVideoPoseSeconds,8.));
            mVideoOffset=t<2.f?0.f:(t<4.f?-.15f*(t-2.f):(t<7.f?-.3f:-.3f*(8.f-t)));
        }
        if(mOptions.dollyMotion==2u)
        {
            const auto d=mVideoBaseTarget-mVideoBasePosition;
            const float c=std::cos(mVideoOffset),s=std::sin(mVideoOffset);
            camera->setPosition(mVideoBasePosition);
            camera->setTarget(mVideoBasePosition+float3(c*d.x+s*d.z,d.y,-s*d.x+c*d.z));
        }
        else
        {
            camera->setPosition(mVideoBasePosition+float3(0,0,mVideoOffset));
            camera->setTarget(mVideoBaseTarget+float3(0,0,mVideoOffset));
        }
    }
    if (mRenderedFrames && mAppFrameIntervals.size() < 10000 && previousAppSeconds > 0. && std::isfinite(previousAppSeconds))
        mAppFrameIntervals.push_back({{"completedFrame",mRenderedFrames},{"appFrameMs",previousAppSeconds*1000.}});
    if (mpScene && mBatchCameraCut.frame == mRenderedFrames + 1)
    {
        auto camera = mpScene->getCamera();
        camera->setPosition(mBatchCameraCut.position);
        camera->setTarget(mBatchCameraCut.target);
        camera->setUpVector(mBatchCameraCut.up);
    }
    else if (mpScene && (mOptions.cameraStepX != 0.f || mOptions.cameraStepZ != 0.f || mOptions.cameraStepYaw != 0.f) && mRenderedFrames > 0 &&
        (!mOptions.cameraMotionStart || mRenderedFrames+1>=mOptions.cameraMotionStart) &&
        (!mOptions.cameraMotionEnd || mRenderedFrames+1<=mOptions.cameraMotionEnd))
    {
        auto camera = mpScene->getCamera();
        camera->setPosition(camera->getPosition() + float3(mOptions.cameraStepX, 0, mOptions.cameraStepZ));
        camera->setTarget(camera->getTarget() + float3(mOptions.cameraStepX, 0, mOptions.cameraStepZ));
        if (mOptions.cameraStepYaw != 0.f)
        {
            const float c=std::cos(mOptions.cameraStepYaw), s=std::sin(mOptions.cameraStepYaw);
            const auto direction=camera->getTarget()-camera->getPosition();
            camera->setTarget(camera->getPosition()+float3(c*direction.x+s*direction.z,direction.y,-s*direction.x+c*direction.z));
        }
    }
    if (mOptions.exerciseLifecycle && mRenderedFrames == 1)
    {
        resizeFrameBuffer(317, 191);
        require(getTargetFbo()->getWidth() == 317 && getTargetFbo()->getHeight() == 191, "frame buffer resize");
        require(mpResources->getTexture("gPosW")->getWidth() == 317, "managed textures follow resize");
        if (mOptions.selfTest) validateResources(context);
    }
    if (mpScene && ((mOptions.exerciseLifecycle && mRenderedFrames == 2) ||
        (mOptions.moveAtFrame && mRenderedFrames + 1 == mOptions.moveAtFrame)))
    {
        auto camera = mpScene->getCamera();
        camera->setPosition(camera->getPosition() + float3(0.02f, 0, 0));
        camera->setTarget(camera->getTarget() + float3(0.02f, 0, 0));
        mReport["cameraMoveExercised"] = true;
    }
    if (mOptions.exerciseLifecycle && mRenderedFrames == 3 && mpScene) loadScene(mLoadedScene);
    if (mOptions.exerciseLifecycle && mpDenoise && mOptions.denoise)
    {
        if (mRenderedFrames == 4) mpDenoise->setEnabled(false);
        if (mRenderedFrames == 5) { mpDenoise->setEnabled(true); mReport["nrdToggleExercised"] = true; }
    }
    const auto& frameTarget = getTargetFbo();
    context->clearFbo(frameTarget.get(), float4(0.07f, 0.10f, 0.14f, 1), 1.0f, 0, FboAttachmentType::All);
    if (mpScene)
    {
        if (mpSceneUpdateTimer) mpSceneUpdateTimer->begin();
        if (mOptions.lightChangeAtFrame && mRenderedFrames + 1 == mOptions.lightChangeAtFrame)
        {
            require(bool(mpQuality || mpRealtime || mpGameGI) || mOptions.renderer == "sspm-game" || mOptions.renderer == "sspm-gi", "controlled light change requires a quality, realtime or game renderer");
            for (uint32_t i=0;i<mpScene->getLightCount();++i)
                mpScene->getLight(i)->setIntensity(mpScene->getLight(i)->getIntensity()*mOptions.lightScale);
            mReport["controlledLightChange"]={{"frame",mRenderedFrames+1},{"scale",mOptions.lightScale}};
        }
        const auto updates = mpScene->update(context, getGlobalClock().getTime());
        // setMeshVertices() replaces Scene::mUpdates. Retain simultaneous
        // light/material changes for source-quota and history invalidation.
        if (mpQuality) mpQuality->notifySceneUpdates(updates);
        if (mpRealtime) mpRealtime->notifySceneUpdates(updates);
        if (mpFalcorGraph) mpFalcorGraph->notifySceneUpdates(context, updates);
        if (mpGameGI) mpGameGI->notifySceneUpdates(context, updates);
        if (mpSSPM && (mOptions.renderer == "sspm-game" || mOptions.renderer == "sspm-gi")) mpSSPM->notifySceneUpdates(updates);
        if (mOptions.waterChangeAtFrame && mRenderedFrames + 1 >= mOptions.waterChangeAtFrame &&
            (mOptions.waterMotion || mRenderedFrames + 1 == mOptions.waterChangeAtFrame))
        {
            require(bool(mpQuality || mpRealtime || mpFalcorGraph || mpGameGI) || mOptions.renderer == "sspm-game" || mOptions.renderer == "sspm-gi", "controlled water deformation requires a quality, realtime or game renderer");
            const float amplitude = mOptions.waterDeformation * (mOptions.waterMotion ?
                std::cos(float(mRenderedFrames + 1 - mOptions.waterChangeAtFrame)*.12f) : 1.f);
            deformWater(context, amplitude);
            if (mpQuality) mpQuality->refresh();
            if (mpRealtime) mpRealtime->refresh();
            if (mpGameGI) mpGameGI->refresh();
            if (mpSSPM && (mOptions.renderer == "sspm-game" || mOptions.renderer == "sspm-gi"))
                mpSSPM->notifySceneUpdates(IScene::UpdateFlags::GeometryMoved | IScene::UpdateFlags::MeshesChanged);
            mpResources->invalidateHistory();
            mReport["controlledWaterChange"]={{"firstFrame",mOptions.waterChangeAtFrame},{"latestFrame",mRenderedFrames+1},
                {"amplitude",amplitude},{"continuous",mOptions.waterMotion},{"meshCount",mWaterMeshes.size()},
                {"accelerationUpdate","complete static BLAS rebuild after vertex batch"},
                {"importedAnimationEnabled",mpScene->isAnimated()},
                {"scope","vertex warp and analytic normal update; not fluid simulation"}};
        }
        require(bool(mpQuality || mpRealtime || mpFalcorGraph || mpGameGI) || mOptions.renderer == "sspm-game" || mOptions.renderer == "sspm-gi" || !is_set(updates, IScene::UpdateFlags::GeometryChanged), "static preview geometry changed");
        const auto historyChanges = IScene::UpdateFlags::MaterialsChanged | IScene::UpdateFlags::EmissiveMaterialsChanged |
            IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightIntensityChanged | IScene::UpdateFlags::LightPropertiesChanged |
            IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::LightCollectionChanged | IScene::UpdateFlags::RenderSettingsChanged |
            IScene::UpdateFlags::GeometryMoved | IScene::UpdateFlags::MeshesChanged |
            IScene::UpdateFlags::CameraSwitched | IScene::UpdateFlags::RecompileNeeded;
        if (is_set(updates, historyChanges)) mpResources->invalidateHistory();
        if (mpSceneUpdateTimer) { context->submit(false); mpSceneUpdateTimer->end(); mpSceneUpdateTimer->resolve(); }
        if(mpSSPM && !mOptions.gameEvidenceSeeds.empty())
            mpSSPM->setEvidenceSeed(mOptions.gameEvidenceSeeds.at(mRenderedFrames));
        mpPipeline->execute(context, mRenderedFrames);
        if (mpSceneUpdateTimer && mSceneTimings.size()<10000)
            mSceneTimings.push_back({{"frame",mRenderedFrames+1},{"sceneUpdateGpuMs",mpSceneUpdateTimer->getElapsedTime()}});
        if (mpQuality && mOptions.profileGpu) mpQuality->recordTimings();
        if (mpRealtime && mOptions.profileGpu) mpRealtime->recordTimings();
        if (mpSSPM && mOptions.profileGpu) mpSSPM->recordTimings();
        if (mpGameGI && mOptions.profileGpu) mpGameGI->recordTimings();
        if (mOptions.renderer != "preview")
        {
            const std::string channel = mOptions.referenceFilmMean && mOptions.display == "finalOutput" ? "referenceMean" :
                (mOptions.renderer == "vbuffer" && mOptions.display == "finalOutput" ? "gDiffuseRadianceHitDist" : mOptions.display);
            auto texture = mpResources->getTexture(channel);
            require(bool(texture), "selected display channel exists: " + channel);
            if (getFormatType(texture->getFormat()) != FormatType::Uint)
            {
                if (mOptions.tonemapDisplay || std::abs(mOptions.exposureStops) > 1e-5f)
                {
                    float scale = std::exp2(mOptions.exposureStops);
                    if (mOptions.tonemapDisplay && mpScene && mpScene->getCamera())
                    {
                        const auto* cam = mpScene->getCamera().get();
                        const float ap = cam->getApertureRadius();
                        if (ap > 1e-6f)
                        {
                            const float fNum = (cam->getFocalLength() * 0.001f) / (2.f * ap);
                            const float shutter = std::max(1e-6f, cam->getShutterSpeed());
                            const float iso = std::max(1.f, cam->getISOSpeed());
                            const float ev100 = std::log2((fNum * fNum) / shutter * 100.f / iso);
                            scale *= 1.f / (1.2f * std::exp2(ev100));
                        }
                    }
                    auto tv = mpDisplayToneMap->getRootVar();
                    tv["gSrc"] = texture;
                    tv["ToneMapCB"]["exposureScale"] = scale;
                    tv["ToneMapCB"]["useAces"] = mOptions.tonemapDisplay ? 1u : 0u;
                    mpDisplayToneMap->execute(context, frameTarget);
                }
                else
                {
                    context->blit(texture->getSRV(), frameTarget->getColorTexture(0)->getRTV());
                }
            }
        }
        const auto& state = mpResources->getFrameState();
        if (mOptions.selfTest)
        {
            if (mRenderedFrames == 0 || (mOptions.exerciseLifecycle && (mRenderedFrames == 1 || mRenderedFrames == 3)))
                require(!state.historyValid, "first frame / resize / scene reload invalidates history");
            else require(state.historyValid, "history becomes valid on subsequent frames");
            if (state.historyValid)
            {
                for (uint32_t row = 0; row < 4; ++row)
                    for (uint32_t col = 0; col < 4; ++col)
                        require(std::abs(state.previousViewProjection[row][col] - mPreviousViewProjection[row][col]) < 1e-5f,
                                "history matrix matches the actual previous frame");
            }
        }
        mPreviousViewProjection = state.viewProjection;
        if (mOptions.selfTest && mRenderedFrames == 0) validateMaterials(context);
        if (mOptions.transportProbe && mRenderedFrames == 0) validateTransport(context);
    }
    if(mpSSPM && mOptions.gameSequenceReport)
    {
        const auto& s=mpSSPM->getStats();
        mReport["photonSequenceFrames"].push_back({{"frame",mRenderedFrames+1},{"sampleOrdinal",s.samplingOrdinal},
            {"cameraRefresh",s.cameraRefresh},{"frameSinceReset",s.frameSinceReset},
            {"photonCount",mpSSPM->getSettings().photonCount},{"maxBounces",mpSSPM->getSettings().maxBounces}});
    }
    if(mpSSPM && mOptions.gameRoiSeries)
    {
        // 仅诊断：同步读回本帧 HDR 后保存少量样本，绝不反馈渲染或用于计时。
        auto texture=mpResources->getTexture("finalOutput");
        require(texture->getWidth()==1920u && texture->getHeight()==1080u && texture->getFormat()==ResourceFormat::RGBA32Float,
            "ROI diagnostics require 1920x1080 RGBA32F");
        const auto bytes=context->readTextureSubresource(texture.get(),0);
        require(bytes.size()==size_t(1920)*1080*16u,"ROI diagnostic texture layout");
        auto values=nlohmann::ordered_json::array();
        for(uint32_t y=450u;y<700u;y+=16u)
            for(uint32_t x=750u;x<1250u;x+=16u)
            {
                std::array<float,3> value;
                std::memcpy(value.data(),bytes.data()+(size_t(y)*1920u+x)*16u,sizeof(value));
                values.push_back(value);
            }
        mReport["photonRoiFrames"].push_back({{"frame",mRenderedFrames+1},{"values",values}});
        mReport["photonRoiScope"]="CPU-only linear HDR samples, x=750..1249 y=450..699 stride=16; no rendering feedback or timing evidence";
    }
    ++mRenderedFrames;
    if (!mOptions.switchBenchOut.empty() && mRenderedFrames == 1u)
    {
        runSwitchingBenchmark(context);
        mCompleted = true;
        shutdown();
        return;
    }
    if (mVideoActive)
    {
        const auto pixels=context->readTextureSubresource(frameTarget->getColorTexture(0).get(),0);
        require(pixels.size()==size_t(1920)*1080*4,"recording framebuffer layout");
        const double pts=std::chrono::duration<double>(std::chrono::steady_clock::now()-mVideoStart).count();
        mVideoStream.write(reinterpret_cast<const char*>(&pts),sizeof(pts));
        mVideoStream.write(reinterpret_cast<const char*>(&mVideoOffset),sizeof(mVideoOffset));
        mVideoStream.write(reinterpret_cast<const char*>(&mRenderedFrames),sizeof(mRenderedFrames));
        mVideoStream.write(reinterpret_cast<const char*>(pixels.data()),pixels.size());
        require(mVideoStream.good(),"stream recording framebuffer");
        mReport["dollyVideo"]["frames"].push_back({{"frame",mRenderedFrames},{"ptsSeconds",pts},
            {"poseSeconds",mVideoPoseSeconds},{"offset",mVideoOffset}});
        if (pts>=8.1)
        {
            mVideoStream.close();mVideoActive=false;mCompleted=true;
            saveEvidence(frameTarget);shutdown();return;
        }
    }
    if (!mOptions.videoRawOut.empty() &&
        mRenderedFrames >= std::max(1u, mOptions.videoStartFrame) &&
        (!mOptions.videoEndFrame || mRenderedFrames <= mOptions.videoEndFrame))
    {
        if (!mFastVideoFp)
        {
            const auto outStr = mOptions.videoRawOut.wstring();
            if (outStr.rfind(L"\\\\.\\pipe\\", 0) != 0 && !mOptions.videoRawOut.parent_path().empty())
                std::filesystem::create_directories(mOptions.videoRawOut.parent_path());
            mFastVideoFp = _wfopen(outStr.c_str(), L"wb");
            require(mFastVideoFp != nullptr, "open --video-raw-out stream");
            mFastVideoIoBuf.resize(16u * 1024u * 1024u);
            std::setvbuf(mFastVideoFp, mFastVideoIoBuf.data(), _IOFBF, mFastVideoIoBuf.size());
        }
        const auto pixels = context->readTextureSubresource(frameTarget->getColorTexture(0).get(), 0);
        const size_t expectedBytes = size_t(frameTarget->getWidth()) * size_t(frameTarget->getHeight()) * 4u;
        require(pixels.size() == expectedBytes, "fast video BGRA8 framebuffer size");
        const size_t written = std::fwrite(pixels.data(), 1, pixels.size(), mFastVideoFp);
        require(written == pixels.size(), "write --video-raw-out frame");
    }
    if (!mOptions.captureDirectory.empty() && std::find(mOptions.captureFrames.begin(), mOptions.captureFrames.end(), mRenderedFrames) != mOptions.captureFrames.end())
        saveEvidence(frameTarget, true);
    if (mOptions.frames && mRenderedFrames >= mOptions.frames)
    {
        if (mFastVideoFp)
        {
            std::fflush(mFastVideoFp);
            std::fclose(mFastVideoFp);
            mFastVideoFp = nullptr;
        }
        mCompleted = true;
        if (!mOptions.screenshotOut.empty())
        {
            if (!mOptions.screenshotOut.parent_path().empty())
                std::filesystem::create_directories(mOptions.screenshotOut.parent_path());
            frameTarget->getColorTexture(0)->captureToFile(0, 0, mOptions.screenshotOut, Bitmap::FileFormat::PngFile,
                                                           Bitmap::ExportFlags::None, false);
        }
        if (!mOptions.captureDirectory.empty() || !mOptions.report.empty() ||
            mOptions.selfTest || mOptions.transportProbe || mOptions.auxiliaryPrecisionProbe || mOptions.asProbe)
        {
            saveEvidence(frameTarget);
        }
        if (!mBatchJobs.empty())
        {
            const double jobSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - mBatchJobStartTime).count();
            logInfo("[BatchJob] {}/{} '{}' finished ({} frames in {:.2f}s)",
                    mBatchJobIndex + 1u, mBatchJobs.size(), mCurrentBatchJobName, mRenderedFrames, jobSec);
            if (mBatchJobIndex + 1u < mBatchJobs.size())
            {
                ++mBatchJobIndex;
                startBatchJob(context, mBatchJobs[mBatchJobIndex], false);
                return;
            }
        }
        shutdown();
    }
}

void HRenderApp::validateAuxiliaryPrecision(RenderContext* context)
{
    constexpr uint32_t eventCount = 4096;
    constexpr uint32_t powerBits = 0x378c89f9u;
    constexpr uint32_t shards = ReceiverPatches::kPrivatePowerShards;
    constexpr double relativeTolerance = 1e-5;
    static_assert(shards == 8 && eventCount % shards == 0);
    float input;
    std::memcpy(&input, &powerBits, sizeof(input));
    const std::array<double, 3> inputPower = {double(input), double(input) * .5, double(input) * .25};
    std::array<double, 3> reference;
    for (size_t c = 0; c < reference.size(); ++c) reference[c] = double(eventCount) * inputPower[c];

    auto bits = mpResources->createBuffer(size_t(shards + 1u) * 16u);
    auto reduced = mpResources->createStructuredBuffer(16u, 1u);
    context->clearUAV(bits->getUAV().get(), uint4(0));
    context->clearUAV(reduced->getUAV().get(), uint4(0));
    context->uavBarrier(bits.get());
    context->uavBarrier(reduced.get());
    const std::string shader = "HRender/Shaders/SSPMAdaptiveV6/AuxPrecisionProbe.cs.slang";
    auto scatter = ComputePass::create(getDevice(), shader, "scatter");
    auto var = scatter->getRootVar();
    var["AuxPrecisionProbeCB"]["eventCount"] = eventCount;
    var["AuxPrecisionProbeCB"]["powerBits"] = powerBits;
    var["gProbeWrite"] = bits;
    scatter->execute(context, eventCount, 1u);
    context->uavBarrier(bits.get());
    auto resolve = ComputePass::create(getDevice(), shader, "resolve");
    auto resolveVar = resolve->getRootVar();
    resolveVar["gProbeRead"] = bits;
    resolveVar["gProbeReduced"] = reduced;
    resolve->execute(context, 1u, 1u);
    context->uavBarrier(reduced.get());
    const auto buckets = context->readBuffer<uint32_t>(bits.get());
    const auto gpuReduced = context->readBuffer<uint32_t>(reduced.get());
    require(buckets.size() == size_t(shards + 1u) * 4u && gpuReduced.size() == 4u, "auxiliary precision probe readback layout");
    const auto rgb = [](const std::vector<uint32_t>& values, size_t offset)
    {
        std::array<double, 3> result;
        for (size_t c = 0; c < result.size(); ++c)
        {
            float component;
            std::memcpy(&component, &values[offset + c], sizeof(component));
            result[c] = double(component);
        }
        return result;
    };
    auto raw = nlohmann::ordered_json::array();
    bool countsExact = gpuReduced[3] == eventCount;
    for (uint32_t i = 0; i <= shards; ++i)
    {
        const size_t offset = size_t(i) * 4u;
        const uint32_t expectedCount = i == 0 ? eventCount : eventCount / shards;
        countsExact &= buckets[offset + 3u] == expectedCount;
        raw.push_back({{"bucket", i}, {"role", i == 0 ? "legacy-single-chain" : "private-shard"},
            {"rgbBits", {buckets[offset], buckets[offset + 1u], buckets[offset + 2u]}},
            {"powerRGB", rgb(buckets, offset)}, {"count", buckets[offset + 3u]}});
    }
    const auto legacyPower = rgb(buckets, 0);
    const auto shardedPower = rgb(gpuReduced, 0);
    std::array<double, 3> legacyError, shardedError;
    bool finite = true, newWithinTolerance = true, oldExposesLoss = true, improvedEveryChannel = true;
    for (size_t c = 0; c < reference.size(); ++c)
    {
        legacyError[c] = (legacyPower[c] - reference[c]) / reference[c];
        shardedError[c] = (shardedPower[c] - reference[c]) / reference[c];
        finite &= std::isfinite(legacyPower[c]) && std::isfinite(shardedPower[c]);
        newWithinTolerance &= std::abs(shardedError[c]) <= relativeTolerance;
        oldExposesLoss &= std::abs(legacyError[c]) > relativeTolerance;
        improvedEveryChannel &= std::abs(shardedError[c]) < std::abs(legacyError[c]);
    }
    const bool passed = countsExact && finite && newWithinTolerance && oldExposesLoss && improvedEveryChannel;
    mReport["stage"] = "SSPM auxiliary precision probe";
    mReport["renderer"] = "aux-precision-probe";
    mReport["auxiliaryPrecisionProbe"] = {{"passed", passed}, {"gpuExecuted", true},
        {"numericalReductionVersion", ReceiverPatches::kNumericalReductionVersion}, {"privatePowerShards", shards},
        {"eventCount", eventCount}, {"inputPowerBitsR", powerBits}, {"inputPowerRGB", inputPower},
        {"cpuDoubleReferenceRGB", reference}, {"gpuRawBuckets", raw},
        {"gpuReduced", {{"rgbBits", {gpuReduced[0], gpuReduced[1], gpuReduced[2]}},
            {"powerRGB", shardedPower}, {"count", gpuReduced[3]}}},
        {"legacyRelativeErrorRGB", legacyError}, {"shardedRelativeErrorRGB", shardedError},
        {"acceptance", {{"relativeTolerance", relativeTolerance}, {"countsExact", countsExact}, {"finite", finite},
            {"newWithinTolerance", newWithinTolerance}, {"oldSingleChainExposesLoss", oldExposesLoss},
            {"improvedEveryChannel", improvedEveryChannel}}},
        {"scope", "GPU constant-power CAS and shared balanced reduction; no Scene or DXR; not a replacement for image A/B"}};
    if (!passed && !mOptions.report.empty())
    {
        // Preserve raw failure evidence before raising out of onLoad.
        if (!mOptions.report.parent_path().empty()) std::filesystem::create_directories(mOptions.report.parent_path());
        std::ofstream file(mOptions.report);
        require(bool(file), "open auxiliary precision failure report");
        file << mReport.dump(2) << '\n';
    }
    require(passed, "auxiliary precision probe: exact counts, old-chain loss and improved eight-shard power");
}

void HRenderApp::validateResources(RenderContext* context)
{
    auto compute = ComputePass::create(getDevice(), "HRender/Shaders/ResourceProbe.cs.slang");
    constexpr uint32_t count = 257;
    constexpr uint32_t salt = 123;
    auto buffer = mpResources->createStructuredBuffer(sizeof(uint32_t), count);
    auto var = compute->getRootVar();
    var["gValues"] = buffer;
    var["ProbeCB"]["elementCount"] = count;
    var["ProbeCB"]["salt"] = salt;
    compute->execute(context, count, 1);
    auto bufferBytes = mpResources->readBuffer(context, buffer);
    require(bufferBytes.size() == count * sizeof(uint32_t), "buffer readback size");
    std::array<uint32_t, count> values;
    std::memcpy(values.data(), bufferBytes.data(), bufferBytes.size());
    for (uint32_t i = 0; i < count; ++i) require(values[i] == i * 17u + salt, "GPU UAV/readback content");
    auto texture = mpResources->getTexture("gPosW");
    const float4 clear(0.25f, 0.5f, 0.75f, 1.f);
    mpResources->clearTexture(context, texture, clear);
    auto bytes = context->readTextureSubresource(texture.get(), 0);
    require(bytes.size() == size_t(texture->getWidth()) * texture->getHeight() * sizeof(float4), "texture readback layout");
    float4 first;
    std::memcpy(&first, bytes.data(), sizeof(first));
    require(all(first == clear), "texture clear/readback content");
    ResourceManager probe(getDevice(), 7, 5);
    require(probe.requestTextureResource("integer", ResourceFormat::R8Uint) == 0, "first channel index zero");
    probe.requestTextureResource("dynamic");
    probe.requestTextureResource("fixed", ResourceFormat::RGBA32Float, ResourceManager::kDefaultFlags, 2, 3);
    probe.initializeResources();
    auto fixed = probe.getTexture("fixed");
    auto dynamic = probe.getTexture("dynamic");
    require(probe.requestTextureResource("dynamic", ResourceFormat::R32Float) == -1 && probe.getTexture("dynamic") == dynamic,
            "conflicting resource request preserves allocation");
    context->clearUAV(probe.getTexture("integer")->getUAV().get(), uint4(13));
    probe.clearTexture(context, probe.getTexture("integer"), float4(0));
    const auto integerBytes = probe.readTexture(context, probe.getTexture("integer"));
    require(integerBytes.size() == 35 && std::all_of(integerBytes.begin(), integerBytes.end(), [](uint8_t v) { return v == 0; }),
            "integer clear and tightly packed readback");
    probe.resize(9, 4);
    require(probe.getTexture("fixed") == fixed && fixed->getWidth() == 2 && fixed->getHeight() == 3, "fixed dimensions survive resize");
    require(probe.getTexture("dynamic") != dynamic && probe.getTexture("dynamic")->getWidth() == 9 &&
                probe.getTexture("dynamic")->getHeight() == 4, "dynamic dimensions follow resize");
    const auto countBefore = probe.getTextureCount();
    auto replacement = getDevice()->createTexture2D(3, 2, ResourceFormat::R8Uint, 1, 1, nullptr, ResourceManager::kDefaultFlags);
    require(probe.manageTextureResource("integer", replacement) == 0 && probe.getTextureCount() == countBefore &&
                probe.getTexture(0) == replacement, "managed index zero replacement");
    mReport["resourceProbe"] = {{"passed", true}, {"elements", count}, {"textureWidth", texture->getWidth()},
                                {"textureHeight", texture->getHeight()}, {"managedTextureCount", mpResources->getTextureCount()}};
}

void HRenderApp::validateMaterials(RenderContext* context)
{
    ProgramDesc desc;
    desc.addShaderModules(mpScene->getShaderModules());
    desc.addShaderLibrary("HRender/Shaders/MaterialProbe.cs.slang").csEntry("main");
    desc.addTypeConformances(mpScene->getTypeConformances());
    auto compute = ComputePass::create(getDevice(), desc, mpScene->getSceneDefines());
    const std::array<std::string, 3> names = {"ProbeDiffuse", "ProbeGlass", "ProbeNormalMapped"};
    uint4 ids(0);
    uint32_t found = 0;
    const auto& materials = mpScene->getMaterials();
    for (const auto& name : names)
        for (uint32_t id = 0; id < materials.size(); ++id)
            if (materials[id] && materials[id]->getName() == name) { ids[found++] = id; break; }
    require(found == 3, "self-test requires MaterialProbe scene with three named materials");
    auto buffer = getDevice()->createStructuredBuffer(sizeof(ProbeResult), found * 2);
    auto var = compute->getRootVar();
    mpScene->bindShaderData(var["gScene"]);
    var["gResults"] = buffer;
    var["PerFrameCB"]["materialIDs"] = ids;
    var["PerFrameCB"]["materialCount"] = found;
    var["PerFrameCB"]["sampleIndex"] = 11u;
    nlohmann::ordered_json modes = nlohmann::ordered_json::array();
    for (uint32_t mode = 0; mode < 2; ++mode)
    {
        var["PerFrameCB"]["compatibilityMode"] = mode;
        compute->execute(context, found * 2, 1);
        auto results = context->readBuffer<ProbeResult>(buffer.get());
        nlohmann::ordered_json rows = nlohmann::ordered_json::array();
        for (const auto& result : results)
        {
            const auto* values = reinterpret_cast<const float*>(&result);
            for (uint32_t i = 0; i < 24; ++i) require(std::isfinite(values[i]), "material probe finite outputs");
            const auto normal = float3(result.guideNormalRoughness.x, result.guideNormalRoughness.y, result.guideNormalRoughness.z);
            require(std::abs(length(normal) - 1.f) < 0.002f, "guide normal unit length");
            require(result.sampleDirectionPdf.w >= 0.f && result.evalSamplePdf.w >= 0.f, "nonnegative BSDF PDF");
            rows.push_back({{"normalRoughness", toJson(result.guideNormalRoughness)},
                            {"directionPdf", toJson(result.sampleDirectionPdf)}, {"weightValid", toJson(result.sampleWeightValid)},
                            {"evalPdf", toJson(result.evalSamplePdf)}, {"evalDirectionCos", toJson(result.evalDirectionCos)},
                            {"materialInfo", toJson(result.materialInfo)}});
        }
        modes.push_back({{"mode", mode}, {"records", rows}});
    }
    mReport["materialProbe"] = {{"passed", true}, {"recordsPerMode", found * 2}, {"modes", modes},
                                {"fullLegacyBsdfParity", false}};
}

void HRenderApp::validateTransport(RenderContext* context)
{
    struct Result { float4 weightValid, events, reflected, transmitted; };
    const std::array<std::string,7> names = {"TransportWhite","TransportGreen","TransportBlack",
        "TransportStandardGlass","TransportStandardRough","TransportPBRTGlass","TransportPBRTRough"};
    constexpr uint32_t threads=1024, samples=threads*64, caseCount=7*4*3;
    ProgramDesc desc;
    desc.addShaderModules(mpScene->getShaderModules());
    desc.addShaderLibrary("HRender/Shaders/TransportProbe.cs.slang").csEntry("main");
    desc.addTypeConformances(mpScene->getTypeConformances());
    auto compute=ComputePass::create(getDevice(),desc,mpScene->getSceneDefines());
    auto buffer=getDevice()->createStructuredBuffer(sizeof(Result),caseCount*threads);
    auto var=compute->getRootVar();
    mpScene->bindShaderData(var["gScene"]);
    var["gResults"]=buffer;
    auto rows=nlohmann::ordered_json::array();
    uint32_t index=0;
    for(const auto& name:names)
    {
        uint32_t id=0;
        while(id<mpScene->getMaterialCount() && mpScene->getMaterial(MaterialID{id})->getName()!=name) ++id;
        require(id<mpScene->getMaterialCount(),"transport probe material: "+name);
        auto material=mpScene->getMaterial(MaterialID{id});
        auto basic=dynamic_ref_cast<BasicMaterial>(material);
        require(bool(basic),"transport probe requires BasicMaterial");
        for(uint32_t view=0;view<4;++view)
            for(uint32_t mode=0;mode<3;++mode)
            {
                float cosine=view%2u==0u?1.f:.5f;
                auto cb=var["PerFrameCB"];
                cb["materialID"]=id;cb["caseIndex"]=index++;
                cb["mode"]=mode;cb["backface"]=view/2u;cb["cosTheta"]=cosine;
                compute->execute(context,threads,1);
                rows.push_back({{"material",name},{"ior",material->getIndexOfRefraction()},
                    {"baseColor",toJson(float4(basic->getBaseColor()))},{"mode",mode},
                    {"backface",view/2u!=0u},{"cosTheta",cosine},{"samples",samples}});
            }
    }
    auto values=context->readBuffer<Result>(buffer.get());
    for(uint32_t i=0;i<caseCount;++i)
    {
        std::array<double,16> sums={};
        for(uint32_t j=0;j<threads;++j)
        {
            const float* value=reinterpret_cast<const float*>(&values[i*threads+j]);
            for(uint32_t k=0;k<16;++k) {require(std::isfinite(value[k]),"finite transport probe");sums[k]+=value[k];}
        }
        for(uint32_t field=0;field<4;++field)
        {
            auto a=nlohmann::ordered_json::array();
            for(uint32_t k=0;k<4;++k) a.push_back(sums[field*4+k]/samples);
            rows[i][std::array<const char*,4>{"weightValid","events","reflected","transmitted"}[field]]=a;
        }
    }
    mReport["transportProbe"]={{"samplesPerCase",samples},{"cases",rows},
        {"scope","production BSDF samples; flat frames; CPU analytic acceptance performed separately"}};
    ProgramDesc adjointDesc;
    adjointDesc.addShaderModules(mpScene->getShaderModules());
    adjointDesc.addShaderLibrary("HRender/Shaders/TransportProbe.cs.slang").csEntry("adjoint");
    adjointDesc.addTypeConformances(mpScene->getTypeConformances());
    auto adjoint=ComputePass::create(getDevice(),adjointDesc,mpScene->getSceneDefines());
    auto adjointBuffer=getDevice()->createStructuredBuffer(sizeof(Result),uint32_t(names.size())*64u);
    auto avar=adjoint->getRootVar();mpScene->bindShaderData(avar["gScene"]);avar["gResults"]=adjointBuffer;
    for(uint32_t i=0;i<names.size();++i)
        for(uint32_t id=0;id<mpScene->getMaterialCount();++id)
            if(mpScene->getMaterial(MaterialID{id})->getName()==names[i])
            {
                avar["PerFrameCB"]["materialID"]=id;avar["PerFrameCB"]["caseIndex"]=i;
                adjoint->execute(context,64,1);break;
            }
    auto adjointValues=context->readBuffer<Result>(adjointBuffer.get());
    auto pairs=nlohmann::ordered_json::array();
    for(uint32_t i=0;i<adjointValues.size();++i)
    {
        const auto& r=adjointValues[i];
        pairs.push_back({{"material",names[i/64u]},{"flux",toJson(r.weightValid)},
            {"radiance",toJson(r.events)},{"direction",toJson(r.reflected)},{"normalEta",toJson(r.transmitted)}});
    }
    mReport["transportProbe"]["adjointSamples"]=pairs;
}

void HRenderApp::saveEvidence(const ref<Fbo>& target, bool snapshot)
{
    const auto captureDirectory = snapshot ? mOptions.captureDirectory / ("frame-" + std::to_string(mRenderedFrames)) : mOptions.captureDirectory;
    const auto reportPath = snapshot ? captureDirectory / "result.json" : mOptions.report;
    auto context = getDevice()->getRenderContext();
    mReport["samplingMode"] = mpVBuffer ? mpVBuffer->getSamplingMode() : mOptions.samplingMode;
    if (!mpAdaptiveSSPMV6) mReport.erase("cameraSampling");
    if (!mpSSPM || !mpSSPM->getSettings().gameMode) mReport.erase("gameS2");
    if (!mpSSPM || !mpSSPM->getSettings().gameMode) mReport.erase("photonNoiseReduction");
    if (!mpDenoise)
    {
        mReport.erase("nrdHistoryResets");
        mReport.erase("nrdProperties");
        mReport.erase("composition");
    }
    mReport["photonCount"] = mOptions.photonCount;
    mReport["denoise"] = (mpAdaptiveSSPM || mpAdaptiveSSPMV6 || mpQuality || mpRealtime) ? false : (mpFalcorGraph ? (mOptions.renderer == "restir-pt-nrd") : (mpDenoise ? mpDenoise->isEnabled() : mOptions.denoise));
    mReport["enableGlobal"] = mOptions.enableGlobal;
    mReport["enableCaustic"] = mOptions.enableCaustic;
    if (mpVBuffer)
    {
        const auto s = mpVBuffer->readStats(context);
        mReport["vbuffer"] = {{"terminalHits", s.terminalHits}, {"misses", s.misses}, {"transmissionEvents", s.transmissionEvents},
            {"reflectionEvents", s.reflectionEvents}, {"rejectedSamples", s.rejectedSamples}, {"maxDepth", s.maxDepth},
            {"depthHits", s.depthHits}, {"nonfinite", s.nonfinite}};
    }
    if (mpSSPM)
    {
        const auto& settings = mpSSPM->getSettings();
        mReport["samplingMode"] = settings.samplingMode;
        mReport["photonMaxBounces"] = settings.maxBounces;
        mReport["photonSequence"] = settings.photonSequence;
        mReport["cutawayCamera"] = mOptions.gameCutawayCamera;
        mReport["cutawayEnclosureInstances"] = mpVBuffer->getCutawayEnclosureCount();
        mReport["photonCount"] = settings.photonCount;
        mReport["enableGlobal"] = settings.enableGlobal;
        mReport["enableCaustic"] = settings.enableCaustic;
        if (settings.gameMode)
            mReport["gameS2"] = {{"cameraPolicy", mOptions.gameCameraPolicy}, {"weightedCamera", settings.weightedCamera},
                {"freshPhotonsEveryFrame", true}, {"imageDenoising", false}, {"radianceHistory", false},
                {"normalization", settings.surfaceFlux ? "C1 world receiver area and actual light quotas; Lambert calibration candidate" : "unchanged thesis 0.08 radius research scale; not physically calibrated"},
                {"consistentTransport", settings.consistentTransport},
                {"adaptiveGuide", settings.adaptiveGuide},
                {"surfaceGlobal", settings.surfaceGlobal},
                {"causticFootprint", settings.causticFootprint},
                {"referenceAlignment", settings.referenceAlignment},
                {"worldFootprint", settings.worldFootprint},
                {"structuredCaustics", settings.structuredCaustics},
                {"fluxField", settings.fluxField},
                {"fluxFieldFractional", settings.fluxFieldFractional},
                {"fluxFieldMode", settings.fluxFieldMode},
                {"causticScanline", settings.causticScanline},
                {"terminalFluxField", settings.terminalFluxField},
                {"cacheReceiverGeometry", settings.cacheReceiverGeometry},
                {"photonWorkMode", settings.photonWorkMode},
                {"photonSplitDepth", settings.photonSplitDepth},
                {"photonTailPolicy", settings.photonTailPolicy}, {"photonTailRetention", settings.photonTailRetention},
                {"photonTraceOnly", settings.photonTraceOnly},
                {"globalRefractedSupport", settings.globalRefractedSupport},
                {"globalPageHalo", settings.globalPageHalo},
                {"fresnelReflection", settings.fresnelReflection},
                {"diagnosticBeamScale", settings.diagnosticBeamScale},
                {"beamAggregation", settings.beamAggregation},
                {"receiverModel", settings.consistentTransport ? "PBRTDiffuse Lambert; arrival independent of continuation" : "historical roughness-based receiver"},
                {"photonTransport", settings.consistentTransport ? "native BSDF probabilities; importance/flux weights" : "legacy sampling weights"},
                {"cameraApproximation", mOptions.gameCameraPolicy == 3u ? "full native BSDF sampling; radiance weights; one camera sample per pixel" :
                    mOptions.gameCameraPolicy == 2u ? "deterministic ideal Standard transmission plus TIR; thesis transmission weight; legacy fallback; biased" :
                    (settings.weightedCamera ? "ideal Standard transmission plus TIR; radiance weight; non-TIR reflection omitted; native fallback" : "thesis camera and unweighted composition control")}};
        else mReport.erase("gameS2");
        if (settings.gameMode)
            mReport["photonNoiseReduction"] = {{"globalRetention", settings.rejectionProbability},
                {"rouletteMode", settings.rouletteMode}, {"stratifiedEmission", settings.stratifiedEmission && (settings.referenceAlignment&1u)==0u},
                {"emissionScope", settings.surfaceFlux ? "original emission PDF; actual per-light photon quotas" : "point and zero-penumbra spot directions; original PDF and flux scale"},
                {"kernel", settings.worldFootprint ? "World-surface caustic kernel and circle/pixel area integral; geometry-restricted Global" : (settings.referenceAlignment&2u)!=0u ? "Single caustic beam reconstruction; point fallback and geometry-restricted Global" : settings.splitEstimate ? (settings.densityMode==2u ?
                    "7x7 direct/caustic; geometry-selected wide/narrow indirect support" :
                    "7x7 direct/caustic; geometry-restricted indirect Global support") : "unchanged 7x7 photon density estimate"},
                {"splitEstimate",settings.splitEstimate},{"indirectRadiusPixels",settings.indirectRadius},
                {"depositMode",settings.depositMode},{"densityMode",settings.densityMode},
                {"traceMode",settings.traceMode},
                {"fastDensity",settings.fastDensity},
                {"surfaceFlux",settings.surfaceFlux},
                {"smoothGlobal",settings.smoothGlobal},
                {"surfaceBoundary",settings.surfaceBoundary},
                {"radiometricContract",settings.surfaceFlux ? "incoming photon flux / world receiver area; albedo/pi and camera throughput once" : "legacy fixed research scale"},
                {"photonSeed",settings.randomSeed},
                {"pathSequence",(settings.referenceAlignment&1u)!=0u ? "Full-path digitally shifted 32D Sobol; independent pilot shift and hashed tail" : settings.traceMode==5u ? "Original emission/specular prefix; 32D indirect Sobol and hashed tail" :
                    (settings.traceMode==2u || settings.traceMode==4u ? "digitally shifted 32D Sobol; hashed tail" : "original uniform RNG")},
                {"imageDenoising", false}, {"radianceHistory", false}};
        else mReport.erase("photonNoiseReduction");
        mpSSPM->readbackStats(context);
        const auto& s = mpSSPM->getStats();
        mReport["sspmSurfaceResources"] = mpSSPM->getSurfaceResourceUsage();
        mReport["lightLayout"] = mpSSPM->getLightLayoutStats();
        mReport["sspmPhotonDiagnostics"] = mpSSPM->getPhotonDiagnostics();
        mReport["surfaceBoundary"] = mpSSPM->getBoundaryStats();
        mReport["sspmNearGuiding"] = mpSSPM->getNearGuidingStats();
        mReport["globalComponent"] = settings.globalComponent;
        mReport["gameScatter"]={{"mode",settings.scatterSampling},{"cellSize",settings.scatterCellSize},
            {"scope","Current-frame directional strata; original PDFs and BSDF weights; no radiance history"}};
        mReport["sspm"] = {{"generatedFrames", s.generatedFrames}, {"frameSinceReset", s.frameSinceReset},
            {"dispatchedPhotons", s.dispatchedPhotons}, {"allocatedPhotons", s.allocatedPhotons},
            {"analyticPhotons", s.analyticPhotons}, {"emissivePhotons", s.emissivePhotons},
            {"launchedPhotons", s.launchedPhotons}, {"eligiblePhotons", s.eligiblePhotons},
            {"causticHits", s.causticHits}, {"globalHits", s.globalHits}, {"screenDeposits", s.screenDeposits},
            {"invalidProjection", s.invalidProjection}, {"invalidSample", s.invalidSample}, {"depthRejected", s.depthRejected},
            {"independentArrivals", s.independentArrivals}, {"recoveredArrivals", s.recoveredArrivals}, {"surfaceRejected", s.surfaceRejected},
            {"secondaryDeposits", s.secondaryDeposits}};
        mReport["sspm"]["statisticsMode"] = settings.gameMode ? settings.statisticsMode : 1u;
        mReport["sspm"]["statisticsAvailable"] = s.gpuCountersRead;
        if (!s.gpuCountersRead)
            for (const char* key : {"launchedPhotons", "eligiblePhotons", "causticHits", "globalHits", "screenDeposits",
                                   "invalidProjection", "invalidSample", "depthRejected", "independentArrivals", "recoveredArrivals", "surfaceRejected", "secondaryDeposits", "sparseDeposits"}) mReport["sspm"][key] = nullptr;
        if (settings.gameMode)
        {
            // 分项密度路径也融合最终合成，报告须与实际执行分支保持一致。
            mReport["gameSurface"] = {{"mode", settings.surfaceMode}, {"independentDeposit", settings.independentDeposit},
                {"independentDepositCompiled", mpSSPM->isIndependentDepositCompiled()},
                {"fusedGameComposition", settings.surfaceMode>=3u || settings.splitEstimate},
                {"normalThreshold", .95f}, {"kernelSupport", settings.splitEstimate ? (settings.densityMode==2u ?
                    "Direct/caustic 7x7; geometry-selected wide/narrow indirect support" :
                    "Direct/caustic 7x7; separate surface-restricted indirect support") :
                    "7x7 unchanged; checked mode rejects incompatible surfaces"},
                {"receiverMetadata", "current frame existing depth hit and terminal geometry, no corner rays"},
                {"fallbackLayers", settings.surfaceMode>=3u ? 1 : 0}};
            mReport["sspm"]["sparseDeposits"] = s.gpuCountersRead ? nlohmann::ordered_json(s.sparseDeposits) : nlohmann::ordered_json(nullptr);
            mReport["gameSurface"]["sparseCapacity"] = settings.surfaceMode>=4u ? 16384u : 0u;
            mReport["gameSurface"]["sparseAllocated"] = s.rareReceiverCount;
            mReport["gameSurface"]["sparseOverflow"] = s.rareReceiverOverflow;
            if (settings.surfaceMode >= 2u)
            {
                const auto bytes = mpResources->readTexture(context, mpResources->getTexture("sspmGameSurfaceStatus"));
                std::array<uint64_t, 64> counts = {};
                for (size_t i = 0; i + sizeof(uint32_t) <= bytes.size(); i += sizeof(uint32_t))
                {
                    uint32_t value;
                    std::memcpy(&value, bytes.data() + i, sizeof(value));
                    require(value < counts.size(), "surface projection status range");
                    ++counts[value];
                }
                uint64_t represented = 0, zeroFlux = 0, secondary = 0, rawQuery = 0;
                for (size_t value = 0; value < counts.size(); ++value)
                {
                    if (value & 1u) represented += counts[value];
                    if (value & 8u) zeroFlux += counts[value];
                    if (value & 16u) secondary += counts[value];
                    if (value & 32u) rawQuery += counts[value];
                }
                mReport["gameSurface"]["projectionStatus"] = {{"represented", represented},
                    {"missingSurface", counts[2]}, {"outsideProjection", counts[4]}, {"representedZeroFlux", zeroFlux},
                    {"secondaryRepresented", secondary}, {"rawPhotonQueries", rawQuery},
                    {"background", counts[0]}, {"scope", "last-frame pixel status read after timing, zero flux includes real shadows"}};
            }
        }
        else mReport.erase("gameSurface");
    }
    if (mpDenoise)
    {
        mReport["nrdHistoryResets"] = mpDenoise->getHistoryResets();
        mReport["nrdProperties"] = mpDenoise->getDenoiserProperties().toJson();
        mReport["composition"] = {{"mode", mpDenoise->isRadianceInput() ? "radiance" : "albedo-flux"},
            {"fluxSource", mpDenoise->getFinalFluxName()}};
    }
    if (mpRTPM)
    {
        const auto& config = mpRTPM->getConfig();
        mReport["samplingMode"] = config.samplingMode;
        mReport["photonCount"] = config.photonCount;
        mReport["enableGlobal"] = config.collectGlobal;
        mReport["enableCaustic"] = config.collectCaustic;
        const auto& s = mpRTPM->getStatistics();
        mReport["rtpm"] = {{"counts", s.counts}, {"capacities", s.capacities}, {"dropped", s.dropped},
            {"emittedPhotons", s.emittedPhotons}, {"generationCount", s.generationCount}, {"asBuildCount", s.asBuildCount},
            {"frameIndex", s.frameIndex}, {"generationAttempts", s.generationAttempts}, {"valid", s.valid},
            {"overflow", s.overflow}, {"noLights", s.noLights}};
    }
    if (mpAdaptiveSSPM)
    {
        mpAdaptiveSSPM->readbackStats(context);
        const auto& settings = mpAdaptiveSSPM->getSettings();
        const auto& s = mpAdaptiveSSPM->getStats();
        mReport["samplingMode"] = 0;
        mReport["photonCount"] = settings.photonCount;
        mReport["enableGlobal"] = settings.enableGlobal;
        mReport["enableCaustic"] = settings.enableCaustic;
        mReport["nrdHistoryResets"] = 0;
        const float queryWeight = std::max(1e-4f, 16.f * 1.1920928955078125e-7f * float(std::max(mpResources->getWidth(), mpResources->getHeight())));
        mReport["composition"] = {{"mode", "surface-irradiance"}, {"fluxSource", "sspmIrradiance"}, {"nrdExecuted", false},
            {"queryStabilityVersion", 2}, {"primaryPixelQuery", true}, {"minimumQueryWeight", queryWeight}};
        mReport["adaptiveSettings"] = {{"minRadius", settings.minRadius}, {"maxRadius", settings.maxRadius},
            {"targetPhotons", settings.targetPhotons}, {"normalThreshold", settings.normalThreshold},
            {"planeTolerance", settings.planeTolerance}, {"regenerateEveryFrame", settings.regenerateEveryFrame}};
        mReport["adaptiveSspm"] = {{"counterReduction", "wave-uniform-with-varying-fallback"},
            {"generatedFrames", s.generatedFrames}, {"kernelExecutions", s.kernelExecutions},
            {"frameSinceReset", s.frameSinceReset}, {"dispatchedPhotons", s.dispatchedPhotons},
            {"allocatedPhotons", s.allocatedPhotons}, {"analyticPhotons", s.analyticPhotons}, {"emissivePhotons", s.emissivePhotons},
            {"launchedPhotons", s.launchedPhotons}, {"eligiblePhotons", s.eligiblePhotons}, {"causticHits", s.causticHits},
            {"globalHits", s.globalHits}, {"screenDeposits", s.screenDeposits}, {"invalidProjection", s.invalidProjection},
            {"invalidSample", s.invalidSample}, {"geometryRejected", s.geometryRejected}, {"zeroPowerPhotons", s.zeroPowerPhotons},
            {"depositsBeforeTermination", s.depositsBeforeTermination}, {"cachedKernel", s.cachedKernel},
            {"lastExecutedStageGpuMs", {{"generation", s.generationMs}, {"resolve", s.resolveMs},
                {"kernel", s.kernelMs}, {"compose", s.composeMs}}}, {"stageTimingsValid", s.timingsValid}};
    }
    if (mpAdaptiveSSPMV6)
    {
        mpAdaptiveSSPMV6->readbackStats(context);
        const auto& settings = mpAdaptiveSSPMV6->getSettings();
        const auto& s = mpAdaptiveSSPMV6->getStats();
        mReport["samplingMode"] = 0;
        mReport["cameraSampling"] = {{"mode", mpVBuffer->getSamplingMode()},
            {"policy", mOptions.legacyCameraSampling ? "legacy-fixed-lobe" : "native-importance"},
            {"biasedCompatibilityPolicy", mOptions.legacyCameraSampling},
            {"legacyDielectricSelector", .1f}, {"legacyMixtureSelector", .2f},
            {"invalidSamplesTerminate", true}, {"photonSamplingMode", 0}};
        mReport["photonCount"] = settings.photonCount;
        mReport["enableGlobal"] = settings.enableGlobal;
        mReport["enableCaustic"] = settings.enableCaustic;
        mReport["nrdHistoryResets"] = 0;
        const float queryWeight = std::max(1e-4f, 16.f * 1.1920928955078125e-7f * float(std::max(mpResources->getWidth(), mpResources->getHeight())));
        mReport["composition"] = {{"mode", "surface-irradiance"}, {"fluxSource", "sspmIrradiance"}, {"nrdExecuted", false},
            {"queryStabilityVersion", 2}, {"primaryPixelQuery", true}, {"minimumQueryWeight", queryWeight}};
        mReport["adaptiveSettings"] = {{"estimatorVersion", 2}, {"bandwidthSelection", "two-fold-crossfit"}, {"foldCount", 2},
            {"foldTargetPhotons", .5f * settings.targetPhotons}, {"minRadius", settings.minRadius}, {"maxRadius", settings.maxRadius},
            {"targetPhotons", settings.targetPhotons}, {"normalThreshold", settings.normalThreshold},
            {"planeTolerance", settings.planeTolerance}, {"regenerateEveryFrame", settings.regenerateEveryFrame},
            {"opaqueFastPath", settings.opaqueFastPath}};
        mReport["adaptiveSettings"]["bandwidthSelection"] = settings.crossfitBandwidth ? "two-fold-crossfit" : "same-sample";
        mReport["adaptiveSettings"]["crossfitBandwidth"] = settings.crossfitBandwidth;
        mReport["adaptiveSettings"]["coverageEnabled"] = settings.coverageEnabled;
        mReport["adaptiveSettings"]["auxiliaryCellAggregation"] = settings.auxiliaryCellAggregation;
        mReport["adaptiveSettings"]["numericalReductionVersion"] = ReceiverPatches::kNumericalReductionVersion;
        mReport["adaptiveSettings"]["privatePowerShards"] = ReceiverPatches::kPrivatePowerShards;
        mReport["adaptiveSettings"]["auxiliaryCapacity"] = {{"maxPatches", ReceiverPatches::kMaxPatches},
            {"maxNodes", ReceiverPatches::kMaxNodes}, {"maxBins", ReceiverPatches::kMaxBins},
            {"activeBinCapacity", settings.activeBinCapacity}};
        mReport["composition"]["queryCoordinatesVersion"] = 1;
        mReport["composition"]["queryCoordinateSource"] = "sspmV6QueryCoordinates";
        auto sources = nlohmann::ordered_json::array();
        for (const auto& allocation : mpAdaptiveSSPMV6->getSourceAllocations())
            sources.push_back({{"source", allocation.source}, {"fold0", allocation.fold0}, {"fold1", allocation.fold1}});
        mReport["adaptiveSspm"] = {{"counterReduction", "wave-uniform-with-varying-fallback"},
            {"sourceAllocations", sources},
            {"auxiliaryReceiver", {{"activePatches", s.auxActivePatches}, {"nodes", s.auxNodes},
                {"patchOverflow", s.auxPatchOverflow}, {"nodeOverflow", s.auxNodeOverflow},
                {"auxDeposits", s.auxDeposits}, {"invalidPatches", s.auxInvalidPatches},
                {"numericalReductionVersion", ReceiverPatches::kNumericalReductionVersion},
                {"privatePowerShards", ReceiverPatches::kPrivatePowerShards},
                {"cellAggregation", {{"enabled", settings.auxiliaryCellAggregation}, {"version", 1},
                    {"membership", "all-members-original-plane-test; mixed and overflow cells retain private deposits"},
                    {"physicalDeposits", s.auxPhysicalDeposits}, {"allPassEvents", s.auxAllPassEvents},
                    {"mixedEvents", s.auxMixedEvents}, {"uniqueBins", s.auxUniqueBins},
                    {"fallbackCells", s.auxFallbackCells}, {"fallbackPhotonEvents", s.auxFallbackPhotonEvents},
                    {"binReservations", s.auxBinReservations}, {"binOverflow", s.auxBinOverflow},
                    {"allFailEvents", s.auxAllFailEvents}}}}},
            {"stageTimingScope", {{"generation", "Auxiliary receiver preparation, optional cell grouping and photon ray dispatch"},
                {"resolve", "Main fold flux and auxiliary flux resolve"}, {"kernel", "Main receiver cross-fitted irradiance"},
                {"compose", "Terminal query, coverage reconstruction and final shading"}}},
            {"generatedFrames", s.generatedFrames}, {"kernelExecutions", s.kernelExecutions},
            {"frameSinceReset", s.frameSinceReset}, {"dispatchedPhotons", s.dispatchedPhotons},
            {"allocatedPhotons", s.allocatedPhotons}, {"analyticPhotons", s.analyticPhotons}, {"emissivePhotons", s.emissivePhotons},
            {"analyticPhotonsFold0", s.analyticPhotonsFold0}, {"analyticPhotonsFold1", s.analyticPhotonsFold1},
            {"emissivePhotonsFold0", s.emissivePhotonsFold0}, {"emissivePhotonsFold1", s.emissivePhotonsFold1},
            {"launchedPhotons", s.launchedPhotons}, {"eligiblePhotons", s.eligiblePhotons}, {"causticHits", s.causticHits},
            {"globalHits", s.globalHits}, {"screenDeposits", s.screenDeposits}, {"invalidProjection", s.invalidProjection},
            {"invalidSample", s.invalidSample}, {"geometryRejected", s.geometryRejected}, {"zeroPowerPhotons", s.zeroPowerPhotons},
            {"depositsBeforeTermination", s.depositsBeforeTermination}, {"cachedKernel", s.cachedKernel},
            {"lastExecutedStageGpuMs", {{"generation", s.generationMs}, {"resolve", s.resolveMs},
                {"kernel", s.kernelMs}, {"compose", s.composeMs}}}, {"stageTimingsValid", s.timingsValid}};
    }
    if (mpQuality)
    {
        mReport["qualitySspm"] = mpQuality->readReport(context);
        mReport["composition"] = {{"mode", "continuous-surface-photons"}, {"nrdExecuted", false},
            {"physicalSceneContract", "Lambert receivers and native dielectric; optional full native receiver BSDF"}};
    }
    if (mpRealtime)
    {
        const bool densityInputsOnly = mOptions.realtime.densityInputsOnly;
        const uint32_t densityMode = mOptions.realtime.density.mode;
        mReport["realtimeSspm"] = densityInputsOnly && !densityMode ? mpRealtime->writeDensityInputs(context, captureDirectory) : mpRealtime->readReport(context);
        if (densityMode == 3 && mReport["realtimeSspm"]["valid"].get<bool>())
        {
            mpRealtime->writeDensityProbe(context, captureDirectory);
            if (densityInputsOnly) mReport["densityInputs"] = mpRealtime->writeDensityInputs(context, captureDirectory);
        }
        const char* mode = densityMode ? "fixed-budget-density" : densityInputsOnly ? "density-inputs-only" : "current-frame-photon-footprints";
        mReport["composition"] = {{"mode", mode}, {"nrdExecuted", false},
            {"imageDenoisingExecuted", false}, {"radianceHistoryRead", false}};
    }
    mReport["referenceFilmMean"] = {{"enabled", bool(mpReferenceMean)},
        {"samples", mpReferenceMean ? std::static_pointer_cast<ReferenceMean>(mpReferenceMean)->samples() : 0u},
        {"signal", mpReferenceMean ? "referenceMean" : "finalOutput"}};
    const double averageSeconds = getFrameRate().getFrameCount() ? getFrameRate().getAverageFrameTime() : 0.;
    auto timingFrames = nlohmann::ordered_json::array();
    for (const auto& timing : mpPipeline->getFrameTimings())
    {
        auto passes = nlohmann::ordered_json::array();
        for (const auto& pass : timing.passes) passes.push_back({{"name", pass.first}, {"gpuMs", pass.second}});
        timingFrames.push_back({{"frame", timing.frame}, {"pipelineGpuMs", timing.totalMs}, {"passes", passes}});
    }
    mReport["performance"] = {{"gpuProfiling", mOptions.profileGpu}, {"synchronousBenchmarkReadback", mOptions.profileGpu},
        {"warmupFrames", mOptions.benchmarkWarmup}, {"timingFrames", timingFrames},
        {"sceneUpdateTimingFrames",mSceneTimings},
        {"appFrameIntervals",mAppFrameIntervals},
        {"appFrameIntervalScope","wall intervals between application frame starts, attributed to preceding completed frame; windowed includes UI/presentation; includes waits, not isolated CPU compute"},
        {"displayFps", averageSeconds > 0. ? 1. / averageSeconds : 0.}, {"displayFrameMs", averageSeconds * 1000.},
        {"fpsOverlay", true}, {"cameraStepX", mOptions.cameraStepX}};
    if (mpSSPM)
    {
        mReport["performance"]["sspmStages"] = mpSSPM->getTimings();
        mReport["performance"]["sspmStagesScope"] = "Nested breakdown of SSPM pass; never add to pipelineGpuMs. One pipeline synchronization, no per-stage waits.";
    }
    if (mpGameGI)
    {
        mReport["sspmGameGI"] = mpGameGI->getResourceStats();
        mReport["performance"]["sspmGameGIStages"] = mpGameGI->getTimings();
    }
    if (!captureDirectory.empty() && !mOptions.realtime.densityInputsOnly && mOptions.realtime.density.mode != 3)
    {
        std::filesystem::create_directories(captureDirectory);
        if (mOptions.surfaceReplayInputs)
            mReport["surfaceReplayInputs"] = mpSSPM->writeSurfaceReplayInputs(context, captureDirectory);
        if (mOptions.globalReplayInstance && mpSSPM && mCompleted)
            mReport["globalReplayInputs"] = mpSSPM->writeGlobalReplayInputs(context, captureDirectory);
        target->getColorTexture(0)->captureToFile(0, 0, captureDirectory / "desktop-preview.png", Bitmap::FileFormat::PngFile,
                                                Bitmap::ExportFlags::None, false);
        if (mOptions.renderer != "preview")
        {
            nlohmann::ordered_json captures = nlohmann::ordered_json::array();
            std::vector<const char*> names = {"gDiffuseDepth", "gPosW", "gPathInfo", "gNormalWRoughnessMaterialID", "gLinDepth", "gMVec",
                "gDiffuseRadianceHitDist", "gThp", "gPhotonRadiance", "gPhotonRadianceFinal", "gPhotonImage",
                "gSpecularRadianceHitDist", "filteredDiffuseRadianceHitDist", "filteredSpecularRadianceHitDist", "finalOutput"};
            if (mpQuality || mpRealtime)
                names = {"finalOutput", "qualityRaw", "qualityCaustic", "qualityGlobal", "qualityDiagnostic",
                    "qualityBatchCaustic", "qualityBatchGlobal"};
            if (mOptions.renderer == "sspm-game" || mOptions.renderer == "sspm-gi" || mpFalcorGraph || mpGameGI) names = {"finalOutput"};
            if (mpReferenceMean) names.push_back("referenceMean");
            if (mpAdaptiveSSPM || mpAdaptiveSSPMV6)
            {
                for (const char* name : {"gEmissive", "sspmReceiverPosition", "sspmReceiverNormalArea", "sspmReceiverSurface",
                    "sspmTerminalSurface", "sspmTerminalNormal", "sspmCausticFlux", "sspmGlobalFlux", "sspmIrradiance"})
                    names.push_back(name);
            }
            if (mpAdaptiveSSPMV6)
                for (const char* name : {"sspmCausticFluxFold0", "sspmCausticFluxFold1", "sspmGlobalFluxFold0", "sspmGlobalFluxFold1",
                    "sspmV6TerminalTriangle0", "sspmV6TerminalTriangle1", "sspmV6TerminalTriangle2", "sspmV6TerminalPrimitive",
                    "sspmV6AuxInfo", "sspmV6AuxCausticFlux", "sspmV6AuxGlobalFlux", "sspmV6QueryInfo", "sspmV6QueryCoordinates"})
                    names.push_back(name);
            if (!mOptions.captureChannels.empty())
            {
                names.clear();
                for (const auto& name : mOptions.captureChannels) names.push_back(name.c_str());
            }
            for (const char* name : names)
            {
                auto texture = mpResources->getTexture(name);
                if (!texture) continue;
                if (getFormatType(texture->getFormat()) != FormatType::Uint)
                    texture->captureToFile(0, 0, captureDirectory / (std::string(name) + ".exr"), Bitmap::FileFormat::ExrFile,
                        mOptions.captureRaw ? Bitmap::ExportFlags::None : Bitmap::ExportFlags::ExportAlpha, false);
                if (!mOptions.captureRaw && getFormatType(texture->getFormat()) != FormatType::Uint)
                {
                    captures.push_back({{"name", name}, {"width", texture->getWidth()}, {"height", texture->getHeight()},
                        {"format", to_string(texture->getFormat())}, {"rawFile", false}, {"imageFile", std::string(name) + ".exr"}});
                    continue;
                }
                const auto bytes = mpResources->readTexture(context, texture);
                std::ofstream file(captureDirectory / (std::string(name) + ".bin"), std::ios::binary);
                file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
                require(bool(file), "write raw capture");
                captures.push_back({{"name", name}, {"width", texture->getWidth()}, {"height", texture->getHeight()},
                    {"format", to_string(texture->getFormat())}, {"bytes", bytes.size()}});
            }
            mReport["captures"] = captures;
        }
    }
    if (mpScene)
    {
        auto camera = mpScene->getCamera();
        auto p = camera->getPosition();
        auto aim = camera->getTarget();
        mReport["camera"] = {{"position", {p.x, p.y, p.z}}, {"target", {aim.x, aim.y, aim.z}},
            {"focalLength", camera->getFocalLength()}, {"aspectRatio", float(target->getWidth()) / target->getHeight()}};
        if (mpAdaptiveSSPM || mpAdaptiveSSPMV6 || mpQuality || mpRealtime || mpSSPM)
        {
            auto rows = nlohmann::ordered_json::array();
            const auto& matrix = mpResources->getFrameState().viewProjection;
            for (uint32_t row = 0; row < 4; ++row)
                rows.push_back({matrix[row][0], matrix[row][1], matrix[row][2], matrix[row][3]});
            mReport["camera"]["viewProjectionIndexedRows"] = rows;
            mReport["camera"]["matrixLayout"] = "Falcor math::matrix rows; clip=mul(viewProjection,float4(world,1))";
        }
        auto materials = nlohmann::ordered_json::array();
        for (const auto& material : mpScene->getMaterials())
        {
            nlohmann::ordered_json entry = {{"name",material->getName()}, {"type",uint32_t(material->getType())},
                {"ior",material->getIndexOfRefraction()}};
            if (auto* basic=dynamic_cast<BasicMaterial*>(material.get())) entry["baseColor"]=toJson(basic->getBaseColor());
            materials.push_back(entry);
        }
        auto lights = nlohmann::ordered_json::array();
        for (const auto& light : mpScene->getActiveAnalyticLights())
        {
            const auto& data=light->getData();
            lights.push_back({{"name",light->getName()}, {"type",uint32_t(light->getType())},
                {"position",{data.posW.x,data.posW.y,data.posW.z}}, {"direction",{data.dirW.x,data.dirW.y,data.dirW.z}},
                {"intensity",{data.intensity.x,data.intensity.y,data.intensity.z}}, {"openingAngle",data.openingAngle},
                {"penumbraAngle",data.penumbraAngle}});
        }
        mReport["runtimeMaterials"]=materials;mReport["runtimeLights"]=lights;
        mReport["environmentLighting"]=mpScene->useEnvLight();
        mReport["displayTransform"]="BGRA8UnormSrgb, exposure 0, no tone mapper or auto exposure";
    }
    mReport["frames"] = mRenderedFrames;
    mReport["lifecycleCompleted"] = mOptions.exerciseLifecycle && mRenderedFrames >= 5;
    mReport["width"] = target->getWidth();
    mReport["height"] = target->getHeight();
    mReport["success"] = (mCompleted || snapshot) && (!mpQuality || mReport["qualitySspm"]["valid"].get<bool>()) &&
        (!mpRealtime || mReport["realtimeSspm"]["valid"].get<bool>());
    mReport["snapshot"] = snapshot;
    if (!reportPath.empty())
    {
        if (!reportPath.parent_path().empty()) std::filesystem::create_directories(reportPath.parent_path());
        std::ofstream file(reportPath);
        require(bool(file), "open validation report");
        file << mReport.dump(2) << '\n';
    }
    logInfo("HRenderNew {} completed {} frame(s); scene={}, selfTest={}", mOptions.renderer, mRenderedFrames, !mOptions.clearOnly, mOptions.selfTest);
    if (mpQuality) require(mReport["qualitySspm"]["valid"].get<bool>(), "quality failure; raw evidence and counters saved");
    if (mpRealtime) require(mReport["realtimeSspm"]["valid"].get<bool>(), "realtime failure; raw evidence and counters saved");
}

void HRenderApp::applyGamePreset(uint32_t version)
{
    constexpr uint32_t kRgbCausticsPreset = 19u;
    constexpr uint32_t kScreenCausticsPreset = 20u;
    constexpr uint32_t kRealtimeScreenPreset = 21u;
    constexpr uint32_t kDirectionalSharePreset = 22u;
    constexpr uint32_t kSslpmPreset = 23u;
    constexpr uint32_t kO256NativePreset = 24u;
    constexpr uint32_t kClassicSspmPreset = 100u;
    constexpr uint32_t kRestirPtPreset = 101u;
    constexpr uint32_t kRestirPtNrdPreset = 102u;
    constexpr uint32_t kPathTracerGtPreset = 103u;
    constexpr uint32_t kSspmGameGiPreset = 104u;
    constexpr uint32_t kRealtimeScreenMode = 40u;
    constexpr uint32_t kDirectionalShareMode = 45u;

    if (version == kSspmGameGiPreset)
    {
        const auto sceneName = mLoadedScene.filename().string();
        const bool reloadPhysWater = sceneName == "waterCaustic.pyscene";
        const auto oldCamera = mpScene ? mpScene->getCamera() : nullptr;
        const float3 position = oldCamera ? oldCamera->getPosition() : float3(0);
        const float3 target = oldCamera ? oldCamera->getTarget() : float3(0);
        const float3 up = oldCamera ? oldCamera->getUpVector() : float3(0, 1, 0);
        const float focal = oldCamera ? oldCamera->getFocalLength() : 66.f;
        mOptions.renderer = "sspm-gi";
        mOptions.display = "finalOutput";
        mOptions.denoise = false;
        mOptions.photonCount = 650000u;
        mOptions.photonMaxBounces = 8u;
        mOptions.giSingleFrame = false;
        if (reloadPhysWater) mpScene.reset();
        configurePipeline(getDevice()->getRenderContext());
        if (reloadPhysWater)
        {
            loadScene(mLoadedScene.parent_path() / "waterCausticPhysical.pyscene");
            auto camera = mpScene->getCamera();
            camera->setPosition(position); camera->setTarget(target); camera->setUpVector(up); camera->setFocalLength(focal);
        }
        return;
    }
    if (version == kRestirPtPreset || version == kRestirPtNrdPreset || version == kPathTracerGtPreset)
    {
        mOptions.renderer = version == kRestirPtNrdPreset ? "restir-pt-nrd" :
            (version == kPathTracerGtPreset ? "pathtracer-gt" : "restir-pt");
        mOptions.display = "finalOutput";
        mOptions.denoise = (version == kRestirPtNrdPreset);
        mOptions.gameConsistentTransport = false;
        configurePipeline(getDevice()->getRenderContext());
        return;
    }
    if (version == kClassicSspmPreset)
    {
        const auto sceneName = mLoadedScene.filename().string();
        const bool bundledWater = sceneName == "waterCaustic.pyscene" || sceneName == "waterCausticPhysical.pyscene";
        const bool reloadLegacyWater = sceneName == "waterCausticPhysical.pyscene";
        const auto oldCamera = mpScene ? mpScene->getCamera() : nullptr;
        const float3 position = oldCamera ? oldCamera->getPosition() : float3(0);
        const float3 target = oldCamera ? oldCamera->getTarget() : float3(0);
        const float3 up = oldCamera ? oldCamera->getUpVector() : float3(0, 1, 0);
        const float focal = oldCamera ? oldCamera->getFocalLength() : 66.f;
        mOptions.renderer = "sspm";
        mOptions.display = "finalOutput";
        mOptions.denoise = false;
        mOptions.bilateral = false;
        mOptions.referenceFilmMean = false;
        mOptions.regenerateEveryFrame = true;
        mOptions.enableGlobal = mOptions.enableCaustic = true;
        mOptions.photonCount = 2600000;
        mOptions.photonMaxBounces = 24u;
        mOptions.samplingMode = bundledWater ? 1u : 0u;
        mOptions.gameConsistentTransport = false;
        mOptions.gameAdaptiveGuide = false;
        mOptions.gameSurfaceGlobal = false;
        mOptions.gameCausticFootprint = false;
        mOptions.gameReferenceAlignment = 0u;
        mOptions.gameWorldFootprint = 0u;
        if (reloadLegacyWater) mpScene.reset();
        configurePipeline(getDevice()->getRenderContext());
        if (reloadLegacyWater)
        {
            loadScene(mLoadedScene.parent_path() / "waterCaustic.pyscene");
            auto camera = mpScene->getCamera();
            camera->setPosition(position); camera->setTarget(target); camera->setUpVector(up); camera->setFocalLength(focal);
        }
        return;
    }
    const bool sslpm = version == kSslpmPreset;
    const bool o256Native = version == kO256NativePreset;
    const bool directionalShare = version == kDirectionalSharePreset;
    const bool realtimeScreen = version == kRealtimeScreenPreset;
    const bool screenCaustics = sslpm || directionalShare || realtimeScreen || version == kScreenCausticsPreset;
    if (screenCaustics) version = 14u; // Screen estimators consume G's world-space photon footprints.
    if (o256Native) version = 17u;
    const bool consistent = version >= 8u;
    const bool rgbCaustics = version == kRgbCausticsPreset;
    const bool planar = version == 17u || rgbCaustics;
    const bool fractional = planar || version == 18u;
    const auto sceneName = mLoadedScene.filename().string();
    const bool bundledWater = sceneName == "waterCaustic.pyscene" || sceneName == "waterCausticPhysical.pyscene";
    const bool reloadWater = bundledWater && consistent != mOptions.gameConsistentTransport;
    if (consistent && !mOptions.gameGeneralPbr && !bundledWater && mpScene) validateTransportMaterials(mpScene);
    const auto oldCamera = mpScene ? mpScene->getCamera() : nullptr;
    const float3 position = oldCamera ? oldCamera->getPosition() : float3(0);
    const float3 target = oldCamera ? oldCamera->getTarget() : float3(0);
    const float3 up = oldCamera ? oldCamera->getUpVector() : float3(0,1,0);
    const float focal = oldCamera ? oldCamera->getFocalLength() : 66.f;
    mOptions.renderer = "sspm-game";
    mOptions.display = "finalOutput";
    mOptions.denoise = false;
    mOptions.bilateral = false;
    mOptions.referenceFilmMean = false;
    mOptions.regenerateEveryFrame = true;
    mOptions.enableGlobal = mOptions.enableCaustic = true;
    mOptions.photonCount = 2600000;
    mOptions.photonMaxBounces = version >= 12u ? 24u : 10u;
    mOptions.gameConsistentTransport = consistent;
    mOptions.gameAdaptiveGuide = version >= 9u;
    mOptions.gameSurfaceGlobal = version >= 10u;
    mOptions.gameCausticFootprint = version >= 11u;
    mOptions.gameReferenceAlignment = version >= 12u ? 3u : 0u;
    mOptions.gameWorldFootprint = version >= 14u ? 2u : version >= 13u ? 1u : 0u;
    mOptions.gameBeamAggregation = false;
    mOptions.gameStructuredCaustics = 0u;
    mOptions.gameFluxField = planar ? 256u : version == 16u ? 1024u : version >= 15u ? 512u : 0u;
    mOptions.gameFluxFieldFractional = fractional;
    mOptions.gameFluxFieldMode = rgbCaustics ? SurfaceFluxField::kRgbTerminalMode : o256Native ? 11u : planar ? 8u : 0u;
    mOptions.gameCausticScanline = sslpm ? CausticScanline::kLinePyramidMode : directionalShare ? kDirectionalShareMode :
        realtimeScreen ? kRealtimeScreenMode : screenCaustics ? 12u : 0u;
    mOptions.gameTerminalFluxField = planar;
    mOptions.gameCacheReceiverGeometry = planar || screenCaustics;
    mOptions.gamePhotonWorkMode = (planar || sslpm) ? (1024u | 256u | 32u | 16u) : 0u;
    if (screenCaustics && !sslpm) mOptions.gamePhotonWorkMode = 32u | 16u;
    if (rgbCaustics || o256Native || sslpm) mOptions.gamePhotonWorkMode |= 2048u;
    mOptions.gamePhotonSplitDepth = planar || screenCaustics ? 6u : 0u;
    mOptions.gamePhotonTailPolicy = 0u;
    mOptions.gamePhotonPathStats = mOptions.gamePhotonTraceOnly = false;
    mOptions.gameGlobalRefractedSupport = fractional || screenCaustics;
    mOptions.gameGlobalPageHalo = fractional || screenCaustics;
    mOptions.gameFresnelReflection = sslpm;
    mOptions.gameDecoupledDirect = false;
    mOptions.gameGeneralPbr = false;
    mOptions.gamePureScreenGi = false;
    mOptions.gameTemporalReuse = false;
    mOptions.diagnosticBeamScale = 1.f;
    mOptions.samplingMode = consistent ? 0u : 1u;
    mOptions.gameCameraPolicy = consistent ? 1u : 2u;
    mOptions.gameCutawayCamera = false;
    mOptions.gamePhotonSequence = 2;
    mOptions.gameGlobalRetention = 1.f;
    mOptions.gameRouletteMode = 3;
    mOptions.gameEmissionStrata = 1;
    mOptions.gameStatisticsMode = 0;
    mOptions.gameSurfaceMode = 0;
    mOptions.gameIndependentDeposit = false;
    mOptions.gameGlobalComponent = 0;
    mOptions.gamePhotonDiagnostics = false;
    mOptions.gameScatterSampling = 0;
    mOptions.gameScatterCellSize = .05f;
    mOptions.gameSplitEstimate = true;
    mOptions.gameIndirectRadius = 7;
    mOptions.gameDepositMode = mOptions.gameDensityMode = mOptions.gameTraceMode = 0;
    mOptions.gameFastDensity = mOptions.gameCacheLightLayout = false;
    mOptions.gameSurfaceFlux = mOptions.gameSmoothGlobal = true;
    mOptions.gameSurfaceBoundary = consistent ? 7u : version;
    if (reloadWater) mpScene.reset();
    configurePipeline(getDevice()->getRenderContext());
    if (reloadWater)
    {
        loadScene(mLoadedScene.parent_path() / (consistent ? "waterCausticPhysical.pyscene" : "waterCaustic.pyscene"));
        auto camera = mpScene->getCamera();
        camera->setPosition(position);camera->setTarget(target);camera->setUpVector(up);camera->setFocalLength(focal);
    }
}

void HRenderApp::runSwitchingBenchmark(RenderContext* context)
{
    using ClockT = std::chrono::steady_clock;
    auto msBetween = [](ClockT::time_point a, ClockT::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto* pm = getDevice()->getProgramManager();
    context->submit(true);

    auto runOneRenderedFrame = [&]() {
        const auto updates = mpScene->update(context, getGlobalClock().getTime());
        if (mpQuality) mpQuality->notifySceneUpdates(updates);
        if (mpRealtime) mpRealtime->notifySceneUpdates(updates);
        if (mpFalcorGraph) mpFalcorGraph->notifySceneUpdates(context, updates);
        if (mpGameGI) mpGameGI->notifySceneUpdates(context, updates);
        if (mpSSPM && (mOptions.renderer == "sspm-game" || mOptions.renderer == "sspm-gi")) mpSSPM->notifySceneUpdates(updates);
        mpPipeline->execute(context, ++mRenderedFrames);
        context->submit(true);
    };

    nlohmann::ordered_json bench;
    const auto startupStats = pm->getCompilationStats();
    bench["startup"] = {
        {"slangVersions", startupStats.programVersionCount},
        {"slangKernels", startupStats.programKernelsCount},
        {"slangVersionSec", startupStats.programVersionTotalTime},
        {"slangKernelsSec", startupStats.programKernelsTotalTime},
    };
    bench["algorithmSwitches"] = nlohmann::ordered_json::array();
    bench["sceneSwitches"] = nlohmann::ordered_json::array();

    struct AlgoStep { uint32_t preset; const char* label; };
    const std::array<AlgoStep, 8> algoSteps = {{
        {100u, "Classic SSPM (1st switch)"},
        {104u, "SS-LPM Game GI (revisit)"},
        {103u, "PathTracer GT (1st switch)"},
        {104u, "SS-LPM Game GI (revisit 2)"},
        {103u, "PathTracer GT (revisit)"},
        {23u,  "SS-LPM Single-Frame (1st switch)"},
        {24u,  "O256 Planar Global (1st switch)"},
        {23u,  "SS-LPM Single-Frame (revisit)"},
    }};

    for (const auto& step : algoSteps)
    {
        const auto s0 = pm->getCompilationStats();
        const auto t0 = ClockT::now();
        applyGamePreset(step.preset);
        context->submit(true);
        const auto t1 = ClockT::now();
        runOneRenderedFrame();
        const auto t2 = ClockT::now();
        const auto s1 = pm->getCompilationStats();
        const double swMs = msBetween(t0, t1);
        const double f1Ms = msBetween(t1, t2);
        logInfo("[SwitchBench][Algo] {}: switch={:.1f}ms, firstFrame={:.1f}ms, total={:.1f}ms, slangVer={}, kernels={}",
                step.label, swMs, f1Ms, swMs + f1Ms,
                s1.programVersionCount - s0.programVersionCount,
                s1.programKernelsCount - s0.programKernelsCount);
        bench["algorithmSwitches"].push_back({
            {"label", step.label},
            {"preset", step.preset},
            {"switchMs", swMs},
            {"firstFrameMs", f1Ms},
            {"totalMs", swMs + f1Ms},
            {"slangVersions", s1.programVersionCount - s0.programVersionCount},
            {"slangKernels", s1.programKernelsCount - s0.programKernelsCount},
        });
    }

    // Restore default SS-LPM Game GI mode before measuring scene switches (matching baseline benchmark).
    applyGamePreset(104u);
    context->submit(true);
    runOneRenderedFrame();

    struct SceneStep { uint32_t presetIdx; const char* label; };
    const std::array<SceneStep, 5> sceneSteps = {{
        {6u,  "Stepped pool (1st load)"},
        {10u, "Bistro Interior Wine (1st load)"},
        {1u,  "Cornell box / water (revisit)"},
        {6u,  "Stepped pool (revisit)"},
        {10u, "Bistro Interior Wine (revisit)"},
    }};

    for (const auto& step : sceneSteps)
    {
        const auto path = step.presetIdx == kCornellPreset
            ? resolveScenePresetPath(cornellScene(mOptions))
            : resolveScenePresetPath(kScenePresets[step.presetIdx - 1u].path);
        if (path.empty()) continue;
        const auto s0 = pm->getCompilationStats();
        const auto t0 = ClockT::now();
        loadScene(path, true);
        context->submit(true);
        const auto t1 = ClockT::now();
        runOneRenderedFrame();
        const auto t2 = ClockT::now();
        const auto s1 = pm->getCompilationStats();
        const double ldMs = msBetween(t0, t1);
        const double f1Ms = msBetween(t1, t2);
        logInfo("[SwitchBench][Scene] {}: load={:.1f}ms, firstFrame={:.1f}ms, total={:.1f}ms, slangVer={}, kernels={}",
                step.label, ldMs, f1Ms, ldMs + f1Ms,
                s1.programVersionCount - s0.programVersionCount,
                s1.programKernelsCount - s0.programKernelsCount);
        bench["sceneSwitches"].push_back({
            {"label", step.label},
            {"presetIdx", step.presetIdx},
            {"loadMs", ldMs},
            {"firstFrameMs", f1Ms},
            {"totalMs", ldMs + f1Ms},
            {"slangVersions", s1.programVersionCount - s0.programVersionCount},
            {"slangKernels", s1.programKernelsCount - s0.programKernelsCount},
        });
    }

    if (!mOptions.switchBenchOut.parent_path().empty())
        std::filesystem::create_directories(mOptions.switchBenchOut.parent_path());
    std::ofstream out(mOptions.switchBenchOut);
    out << bench.dump(2) << '\n';
}

void HRenderApp::onGuiRender(Gui* gui)
{
    Gui::Window window(gui, "HRenderNew", {420, 540}, {10, 10});
    const double seconds = getFrameRate().getFrameCount() ? getFrameRate().getAverageFrameTime() : 0.;
    window.text(seconds > 0. && std::isfinite(seconds) ? fmt::format("FPS: {:.1f} | Frame: {:.2f} ms", 1. / seconds, seconds * 1000.) : "FPS: warming up");
    const auto tryLoadScene = [&](const std::filesystem::path& path)
    {
        try
        {
            loadScene(path, true);
            mSceneLoadFailed = false;
            logInfo("Scene picker loaded '{}' with {}.", path.generic_string(), mOptions.renderer);
        }
        catch (const std::exception& e)
        {
            logWarning("Could not load scene '{}': {}", path.generic_string(), e.what());
            mSceneLoadFailed = true;
        }
    };
    Gui::DropdownList scenes;
    if (mScenePreset == 0) scenes.push_back({0, "Custom scene"});
    for (uint32_t i = 0; i < kScenePresets.size(); ++i)
    {
        const auto resolved = resolveScenePresetPath(kScenePresets[i].path);
        if (!resolved.empty() || mScenePreset == i + 1)
            scenes.push_back({i + 1, kScenePresets[i].label});
    }
    uint32_t selectedScene = mScenePreset;
    if (window.dropdown("Scene", scenes, selectedScene) && selectedScene != 0)
    {
        const Options& options = mOptionsBeforePaperScene ? *mOptionsBeforePaperScene : mOptions;
        const auto path = selectedScene == kCornellPreset ? resolveScenePresetPath(cornellScene(options)) :
            resolveScenePresetPath(kScenePresets[selectedScene - 1].path);
        if (!path.empty()) tryLoadScene(path);
    }
    if (window.button("Load scene..."))
    {
        std::filesystem::path path;
        if (openFileDialog(Scene::getFileExtensionFilters(), path)) tryLoadScene(path);
    }
    if (mpScene && mLoadedScene.filename() == "BistroExterior.pyscene")
    {
        struct BistroPresetPose { const char* label; float3 pos; float3 target; float3 up; float focal; };
        const std::array<BistroPresetPose, 8> kBistroPoses = {{
            {"1. Classic Street: Librairie, Cobblestone & Pine", mSceneInitialCamPos, mSceneInitialCamTarget, mSceneInitialCamUp, mSceneInitialCamFocal},
            {"2. Shop: Bookcase, Pillars & Gate (35mm)",         {10.814481f, 2.135926f, -43.372235f}, {11.663462f, 2.173274f, -42.845133f}, {-0.031792f, 0.999302f, -0.019601f}, 35.f},
            {"3. Right: Wooden Cornice Bevel & C V TES (52mm)",  {12.671600f, 3.157000f, -46.073700f}, {11.820843f, 3.284100f, -45.548898f}, { 0.000000f, 1.000000f,  0.000000f}, 52.f},
            {"4. Left: Boulangerie Cyan Storefront (52mm)",      {12.671600f, 3.157000f, -46.073700f}, {12.358043f, 3.196100f, -45.124549f}, { 0.000000f, 1.000000f,  0.000000f}, 52.f},
            {"5. Windows: Stone Facade & Shutters (35mm)",       {17.886580f, 2.940000f, -55.855990f}, {18.744886f, 2.940000f, -55.342852f}, { 0.000000f, 1.000000f,  0.000000f}, 35.f},
            {"6. Side: Street Perspective & Doors (35mm)",       {22.005530f, 2.483871f, -66.150004f}, {22.163314f, 2.514335f, -65.163001f}, {-0.004819f, 0.999536f, -0.030081f}, 35.f},
            {"7. Lintel: Carved Stone Brackets (35mm)",          {21.381000f, 5.672800f, -48.234600f}, {21.673300f, 5.903900f, -47.306600f}, { 0.000300f, 1.000000f,  0.000900f}, 35.f},
            {"8. Tree: Street Canyon & Foliage (35mm)",          {12.671600f, 3.157000f, -46.073700f}, {12.039900f, 3.129100f, -45.299000f}, { 0.000600f, 1.000000f, -0.000700f}, 35.f},
        }};
        auto cam = mpScene->getCamera();
        uint32_t curView = 0u;
        if (cam)
        {
            for (uint32_t i = 0u; i < uint32_t(kBistroPoses.size()); ++i)
            {
                if (length(cam->getPosition() - kBistroPoses[i].pos) < 0.02f &&
                    length(cam->getTarget() - kBistroPoses[i].target) < 0.02f &&
                    std::abs(cam->getFocalLength() - kBistroPoses[i].focal) < 0.5f)
                {
                    curView = i + 1u;
                    break;
                }
            }
        }
        Gui::DropdownList viewList;
        viewList.push_back({0u, "Free Camera (WASD + Right Mouse)"});
        for (uint32_t i = 0u; i < uint32_t(kBistroPoses.size()); ++i)
            viewList.push_back({i + 1u, kBistroPoses[i].label});
        uint32_t pickedView = curView;
        if (window.dropdown("Bistro View", viewList, pickedView) && pickedView >= 1u && pickedView <= uint32_t(kBistroPoses.size()) && cam)
        {
            const auto& vp = kBistroPoses[pickedView - 1u];
            cam->setPosition(vp.pos);
            cam->setTarget(vp.target);
            cam->setUpVector(vp.up);
            cam->setFocalLength(vp.focal);
            mBatchCameraCut.frame = 0;
            if (mpVBuffer) mpVBuffer->resetTemporalState();
            if (mpSSPM) mpSSPM->resetEpisodeState(false);
            if (mpFalcorGraph) mpFalcorGraph->notifySceneUpdates(getDevice()->getRenderContext(), IScene::UpdateFlags::CameraSwitched);
            if (mpResources) mpResources->invalidateHistory();
        }
    }
    if (mSceneLoadFailed) window.text("Scene could not be loaded. See the log.");
    if (mOptionsBeforePaperScene) window.text("Paper scene uses classic SSPM.");
    if (mOptions.profileGpu) window.text("GPU benchmark enabled (synchronized)");

    constexpr uint32_t kRgbCausticsPreset = 19u;
    constexpr uint32_t kScreenCausticsPreset = 20u;
    constexpr uint32_t kRealtimeScreenPreset = 21u;
    constexpr uint32_t kDirectionalSharePreset = 22u;
    constexpr uint32_t kSslpmPreset = 23u;
    constexpr uint32_t kO256NativePreset = 24u;
    constexpr uint32_t kClassicSspmPreset = 100u;
    constexpr uint32_t kRestirPtPreset = 101u;
    constexpr uint32_t kRestirPtNrdPreset = 102u;
    constexpr uint32_t kPathTracerGtPreset = 103u;
    constexpr uint32_t kSspmGameGiPreset = 104u;
    constexpr uint32_t kRealtimeScreenMode = 40u;
    constexpr uint32_t kDirectionalShareMode = 45u;

    if (!mOptionsBeforePaperScene)
    {
        if (auto switcher = window.group("SSPM Algorithm Switcher", true))
        {
            uint32_t activeAlgo = 0u;
            if (mOptions.renderer == "sspm-gi") activeAlgo = kSspmGameGiPreset;
            else if (mOptions.renderer == "sspm") activeAlgo = kClassicSspmPreset;
            else if (mOptions.renderer == "restir-pt") activeAlgo = kRestirPtPreset;
            else if (mOptions.renderer == "restir-pt-nrd") activeAlgo = kRestirPtNrdPreset;
            else if (mOptions.renderer == "pathtracer-gt") activeAlgo = kPathTracerGtPreset;
            else if (mOptions.renderer == "sspm-game")
            {
                if (mOptions.gameCausticScanline == CausticScanline::kLinePyramidMode) activeAlgo = kSslpmPreset;
                else if (mOptions.gameCausticScanline == kDirectionalShareMode) activeAlgo = kDirectionalSharePreset;
                else if (mOptions.gameCausticScanline == kRealtimeScreenMode) activeAlgo = kRealtimeScreenPreset;
                else if (mOptions.gamePhotonWorkMode & 1024u) activeAlgo = kO256NativePreset;
            }
            const Gui::RadioButtonGroup algoButtons = {
                {kSspmGameGiPreset, "SS-LPM Game GI: Dual-Facet Screen VCM + 8-Level Emitter Tree (Ours)", false},
                {kRestirPtPreset, "ReSTIR PT: Spatiotemporal Path Resampling", false},
                {kRestirPtNrdPreset, "ReSTIR PT + NRD: Denoised Path Resampling", false},
                {kPathTracerGtPreset, "PathTracer GT: Progressive Unbiased Reference", false},
                {kSslpmPreset, "SS-LPM Single-Frame (2.6M Photons, Legacy)", false},
                {kO256NativePreset, "O256: World Planar Prefix-Sum (Old)", false},
                {kClassicSspmPreset, "Classic SSPM: Fixed 7x7 Screen Splat", false},
            };
            if (switcher.radioButtons(algoButtons, activeAlgo)) applyGamePreset(activeAlgo);
            switcher.checkbox("ACES ToneMapper + Camera EV", mOptions.tonemapDisplay);
            switcher.var("Display Exposure (EV)", mOptions.exposureStops, -12.f, 12.f, 0.1f);
            if (mpScene && mpScene->getAnimationController() && mpScene->getAnimationController()->hasAnimations())
            {
                if (switcher.checkbox("Animate Scene Props", mOptions.animateSceneProps))
                {
                    mpScene->toggleAnimations(mOptions.animateSceneProps);
                    mpScene->getCamera()->setIsAnimated(false);
                }
            }
            if ((mOptions.renderer == "sspm-game" || mOptions.renderer == "sspm-gi") && mOptions.gameConsistentTransport)
            {
                if (switcher.checkbox("Water / Glass Fresnel Reflection", mOptions.gameFresnelReflection))
                {
                    mpVBuffer->setFresnelReflection(mOptions.gameFresnelReflection);
                    if (mpSSPM)
                    {
                        auto s = mpSSPM->getSettings();
                        s.fresnelReflection = mOptions.gameFresnelReflection;
                        mpSSPM->setSettings(s);
                    }
                }
            }
        }
    }

    if (mpGameGI)
    {
        mpGameGI->renderUI(window);
    }
    if (mpSSPM)
    {
        mpSSPM->renderUI(window);
        if (mOptions.renderer == "sspm-game" || mOptions.renderer == "sspm-gi")
        {
            const auto& settings = mpSSPM->getSettings();
            mOptions.giSingleFrame = !settings.temporalReuse;
            if (mpVBuffer) mpVBuffer->setTemporalJitter(settings.generalPbrGI && settings.temporalReuse);
            mOptions.giRisCandidates = settings.directRisCandidates;
            mOptions.enableGlobal = settings.enableGlobal;
            mOptions.enableCaustic = settings.enableCaustic;
            if (mOptions.samplingMode != settings.samplingMode)
            {
                mOptions.samplingMode = settings.samplingMode;
                mpVBuffer->setSamplingMode(settings.samplingMode);
            }
            mOptions.photonCount=settings.photonCount;
            mOptions.photonMaxBounces=settings.maxBounces;
            mOptions.gamePhotonSequence=settings.photonSequence;
            mOptions.gameGlobalRetention = settings.rejectionProbability;
            mOptions.gameRouletteMode = settings.rouletteMode;
            mOptions.gameEmissionStrata = uint32_t(settings.stratifiedEmission);
            mOptions.gameStatisticsMode = settings.statisticsMode;
            mOptions.gameSurfaceMode = settings.surfaceMode;
            mOptions.gameGlobalComponent = settings.globalComponent;
            mOptions.gamePhotonDiagnostics = settings.photonDiagnostics;
            mOptions.gameScatterSampling=settings.scatterSampling;
            mOptions.gameScatterCellSize=settings.scatterCellSize;
            mOptions.gameSplitEstimate=settings.splitEstimate;
            mOptions.gameIndirectRadius=settings.indirectRadius;
            mOptions.gameDepositMode=settings.depositMode;
            mOptions.gameDensityMode=settings.densityMode;
            mOptions.gameTraceMode=settings.traceMode;
            mOptions.gameFastDensity=settings.fastDensity;
            mOptions.gameCacheLightLayout=settings.cacheLightLayout;
            mOptions.gameSurfaceFlux=settings.surfaceFlux;
            mOptions.gameSmoothGlobal=settings.smoothGlobal;
            mOptions.gameSurfaceBoundary=settings.surfaceBoundary;
            mOptions.gameIndependentDeposit = settings.independentDeposit;
            mpVBuffer->setGameReceiverMetadata(settings.surfaceMode != 0u || settings.splitEstimate);
        }
    }
    if (mpQuality) mpQuality->renderUI(window);
    if (mpRealtime) mpRealtime->renderUI(window);
    if (mpFalcorGraph)
    {
        window.text("Accumulated frames: " + std::to_string(mpFalcorGraph->getAccumulatedFrames()));
        if (auto fg = window.group("Falcor RenderGraph Settings")) mpFalcorGraph->renderUI(getDevice()->getRenderContext(), fg);
    }
    if (mpAdaptiveSSPM) { window.text("Native sampling; surface reconstruction; NRD disabled"); mpAdaptiveSSPM->renderUI(window); }
    if (mpAdaptiveSSPMV6)
    {
        window.text("Cross-fitted surface reconstruction; NRD disabled");
        if (window.checkbox("Original camera sampling", mOptions.legacyCameraSampling)) mpVBuffer->setSamplingMode(mOptions.legacyCameraSampling ? 1u : 0u);
        if (mOptions.legacyCameraSampling) window.text("Fixed reflection choices (biased compatibility)");
        mpAdaptiveSSPMV6->renderUI(window);
    }

    if (auto comparisons = mOptionsBeforePaperScene ? Gui::Group{} : window.group("Version comparisons"))
    {
        if (mOptions.renderer == "sspm-game")
        {
            uint32_t version = mOptions.gameFluxField == 1024u ? 16u : mOptions.gameFluxField ? 15u : mOptions.gameWorldFootprint>=2u ? 14u : mOptions.gameWorldFootprint ? 13u : mOptions.gameReferenceAlignment ? 12u : mOptions.gameCausticFootprint ? 11u : mOptions.gameSurfaceGlobal ? 10u : mOptions.gameAdaptiveGuide ? 9u : mOptions.gameConsistentTransport ? 8u : mOptions.gameSurfaceBoundary;
            if (mOptions.gamePhotonWorkMode & 1024u) version = mOptions.gameFluxFieldMode == 11u ? kO256NativePreset : 17u;
            else if (mOptions.gameGlobalPageHalo && mOptions.gameFluxFieldFractional && mOptions.gameFluxField == 512u &&
                !mOptions.gameTerminalFluxField) version = 18u;
            if (mOptions.gameFluxFieldMode == SurfaceFluxField::kRgbTerminalMode) version = kRgbCausticsPreset;
            if (mOptions.gameCausticScanline == 12u) version = kScreenCausticsPreset;
            if (mOptions.gameCausticScanline == kRealtimeScreenMode) version = kRealtimeScreenPreset;
            if (mOptions.gameCausticScanline == kDirectionalShareMode) version = kDirectionalSharePreset;
            if (mOptions.gameCausticScanline == CausticScanline::kLinePyramidMode) version = kSslpmPreset;
            Gui::DropdownList versions = {
                {kSslpmPreset, "SS-LPM / scale-space line pyramid (New)"},
                {kO256NativePreset, "O256 / planar Global (native atomics)"},
                {17, "O256 / planar Global (CAS compatibility)"},
                {kDirectionalSharePreset, "Mode 45 / directional sharing"},
                {kRealtimeScreenPreset, "Mode 40 / real-time receiver field"},
                {kScreenCausticsPreset, "Screen caustics / density-adaptive"},
                {kRgbCausticsPreset, "RGB caustics / experimental"},
                {18, "L / quality comparison"}, {15, "J512 / surface flux comparison"}, {16, "J1024 / finer field comparison"}, {14, "G / full-capacity comparison"}, {13, "F / previous world caustics"}, {12, "E / reference alignment"}, {11, "D / caustic footprint"}, {10, "C / surface Global"}, {9, "B / adaptive guiding"}, {8, "A / fixed guiding"}, {7, "V3 / thesis comparison"}, {4, "V2 / previous"}
            };
            if (version < 7u && version != 4u) versions.push_back({version, "Historical / custom"});
            if (comparisons.dropdown("Version", versions, version)) applyGamePreset(version);
            if (comparisons.button("Restore selected defaults")) applyGamePreset(version);
        }
        uint32_t renderer = mOptions.renderer == "sspm-game" ? 8u : mOptions.renderer == "sspm-realtime" ? 7u : mOptions.renderer == "sspm-quality" ? 6u : (mOptions.renderer == "preview" ? 0 : (mOptions.renderer == "vbuffer" ? 1 : (mOptions.renderer == "sspm" ? 2 : (mOptions.renderer == "rtpm" ? 3 : (mOptions.renderer == "sspm-v6" ? 5 : 4)))));
        const Gui::DropdownList renderers = {{8, "SSPM game"}, {0, "Material preview"}, {1, "VBuffer photon surface"}, {2, "SSPM legacy"}, {3, "RTPM"}, {4, "SSPM v5"}, {5, "SSPM v6"}, {6, "SSPM quality / Q0-Q6"}, {7, "SSPM realtime / RT0-RT2"}};
        if (comparisons.dropdown("Renderer", renderers, renderer))
        {
            if (renderer == 8u) applyGamePreset(kSslpmPreset);
            else
            {
                if (renderer == 2u && (mpAdaptiveSSPM || mpAdaptiveSSPMV6)) mOptions.samplingMode = 1;
                mOptions.renderer = renderer == 7 ? "sspm-realtime" : renderer == 6 ? "sspm-quality" : (renderer == 0 ? "preview" : (renderer == 1 ? "vbuffer" : (renderer == 2 ? "sspm" : (renderer == 3 ? "rtpm" : (renderer == 5 ? "sspm-v6" : "sspm-adaptive")))));
                mOptions.gameConsistentTransport = false;
                mOptions.gameAdaptiveGuide = false;
                mOptions.gameSurfaceGlobal = false;
                mOptions.gameCausticFootprint = false;
                mOptions.gameReferenceAlignment = 0u;
                mOptions.gameWorldFootprint = 0u;
                configurePipeline(getDevice()->getRenderContext());
            }
        }
        if (mpDenoise && mOptions.renderer != "sspm-game" && comparisons.checkbox("NRD", mOptions.denoise))
            mpDenoise->setEnabled(mOptions.denoise);
    }
    if (mpVBuffer)
    {
        if (mOptions.display != "finalOutput") window.text("Debug output: " + mOptions.display);
        if (auto debug = window.group("Display / debug"))
        {
            const Gui::DropdownList modes = {{0, "Falcor 9 native"}, {1, "HRender legacy importance"}, {2, "Straight-through reference"}};
            if (mOptions.renderer != "sspm-game" && !mpAdaptiveSSPM && !mpAdaptiveSSPMV6 && debug.dropdown("Sampling", modes, mOptions.samplingMode))
                configurePipeline(getDevice()->getRenderContext());
            Gui::DropdownList channels;
            for (uint32_t i = 0; i < mpResources->getTextureCount(); ++i)
            {
                auto texture = mpResources->getTexture(i);
                if (texture && getFormatType(texture->getFormat()) != FormatType::Uint) channels.push_back({i, mpResources->getTextureName(i)});
            }
            uint32_t selected = uint32_t(mpResources->getTextureIndex(mOptions.display));
            if (debug.dropdown("Display", channels, selected))
            {
                mOptions.display = mpResources->getTextureName(selected);
                if (mOptions.renderer == "sspm-game")
                    mpVBuffer->setMinimalVBuffer(mOptions.captureChannels.empty() && mOptions.display == "finalOutput" && mOptions.gameSurfaceMode < 3u);
            }
        }
    }
    if (mpScene)
        if (auto scene = window.group("Scene and camera")) mpScene->renderUI(scene);
}
bool HRenderApp::onKeyEvent(const KeyboardEvent& event) { return mpScene && mpScene->onKeyEvent(event); }
bool HRenderApp::onMouseEvent(const MouseEvent& event) { return mpScene && mpScene->onMouseEvent(event); }
void HRenderApp::onShutdown()
{
    if (mFastVideoFp)
    {
        std::fflush(mFastVideoFp);
        std::fclose(mFastVideoFp);
        mFastVideoFp = nullptr;
    }
    if (!mCompleted && !mOptions.report.empty()) saveEvidence(getTargetFbo());
}
} // namespace hrender

int runMain(int argc, char** argv)
{
    args::ArgumentParser parser("HRenderNew desktop photon renderer.");
    args::HelpFlag help(parser, "help", "Show usage.", {'h', "help"});
    args::Flag headless(parser, "", "Run without a window.", {"headless"});
    args::Flag clearOnly(parser, "", "Only validate application startup and clear the frame buffer.", {"clear-only"});
    args::Flag selfTest(parser, "", "Validate resource readback and the named material probe scene.", {"self-test"});
    args::Flag lifecycle(parser, "", "Exercise resize, camera movement and scene reload.", {"exercise-lifecycle"});
    args::Flag debugLayer(parser, "", "Enable graphics validation.", {"enable-debug-layer"});
    args::Flag noNrd(parser, "", "Bypass NRD.", {"no-nrd"});
    args::Flag captureNoRaw(parser, "", "Keep HDR captures without duplicate raw BIN files (float channels).", {"capture-no-raw"});
    args::Flag surfaceReplayInputs(parser, "", "Capture world-space beams for offline replay and the terminal field when present.", {"surface-replay-inputs"});
    args::ValueFlag<uint32_t> globalReplayInstance(parser, "instance", "Capture one instance's incoming Global photon deposits before surface projection.", {"global-replay-instance"});
    args::ValueFlag<uint32_t> gameCamera(parser, "policy", "Game S2: 0 thesis control, 1 radiance weight, 2 deterministic thesis weight (biased).", {"game-camera-policy"}, 2);
    args::Flag gameTransport(parser, "", "Transport A: Lambert receivers and consistent native BSDF/flux weights. Camera 1 or 3.", {"game-consistent-transport"});
    args::Flag gameAdaptiveGuide(parser, "", "Adaptive current-frame photon guiding on Transport A.", {"game-adaptive-guide"});
    args::Flag gameSurfaceGlobal(parser, "", "Estimate indirect Global on current-frame near-surface patches.", {"game-surface-global"});
    args::Flag gameCausticFootprint(parser, "", "Use continuous surface-aware primary caustic footprints.", {"game-caustic-footprint"});
    args::ValueFlag<uint32_t> gameReferenceAlignment(parser, "mode", "Reference alignment: bit 0 full-path sequence, bit 1 single beam reconstruction.", {"game-reference-alignment"}, 0u);
    args::ValueFlag<uint32_t> gameWorldFootprint(parser, "mode", "World caustics: 0 E, 1 historical F, 2 G, 3 full-capacity diagnostic control.", {"game-world-footprint"}, 0u);
    args::ValueFlag<float> diagnosticBeamScale(parser, "scale", "Diagnostic same-record footprint scale (0.5..4), not a rendering preset.", {"diagnostic-beam-scale"}, 1.f);
    args::ValueFlag<uint32_t> gameFluxField(parser, "resolution", "Surface flux field; 0 disabled, 256, 384, 512 or 1024.", {"game-flux-field"}, 0u);
    args::Flag gameFluxFieldFractional(parser, "", "K experimental fractional coverage for surface-field beams.", {"game-flux-field-fractional"});
    args::ValueFlag<uint32_t> gameFluxFieldMode(parser, "mode", "Field reconstruction: 0 reference, 1 native atomic, 2 three rectangles, 3 both, 4 two rectangles, 5 one rectangle, 6 terminal range culling, 7 shared plane transforms, 8 shared transforms and beam slots, 9 hybrid small footprints, 10 indexed hybrid, 11 indexed native atomics, 12 indexed wave merge, 13 wave merge with native atomics, 14 visible indexed native atomics, 15 native hybrid small footprints, 16 replay only rejected beams, 17 RGB field with rejected-beam replay.", {"game-flux-field-mode"}, 0u);
    args::Flag gameTerminalFluxField(parser, "", "Use complete caustic surface fields at the actual camera terminal.", {"game-terminal-flux-field"});
    args::ValueFlag<uint32_t> gameCausticScanline(parser, "mode",
        "Caustic comparison: 0 original, 1 pixel, 2 raster rows, 3 compute CAS, 4 compute native, 5 joined rows, 6 fine screen groups, 7 coarse screen groups, 8 tiled gather, 9/10 multiresolution screen grids, 11 density-adaptive deposits, 12 prefiltered residual, 13 cached projections, 14/15 shared screen basis with 4/8 line samples, 16 disk clipping, 17 hierarchical visible cells, 18 visible impacts, 19 held-out impact density, 20 projected-area residuals, 21 bounded area residuals, 22/23 sample one residual level on minor-axis/area grids, 24 residual grid from held-out local support, 25 receiver-area impact pyramid, 26/27 flux-conserving residual pyramid with box/tent reconstruction, 28/29/30 optical intervals along one/two/four film directions, 31/32 chord crossover, 33/34/35 shared receiver irradiance at 4/8/8 pixels, 36 projected support, 37 cached optical control, 38/39 stretch-limited support at 4/8 pixels."
        " 40 active receiver tiles, 41/42 diagnostic optical path folds, 43 four optical probes per tile,"
        " 44 native optical control, 45 directional sharing, 46 both axes must qualify, 47 optical-only directional sharing,"
        " 48 bilateral scale-space line-to-pyramid (SS-LPM).",
        {"game-caustic-scanline"}, 0u);
    args::Flag gameCacheReceiverGeometry(parser, "", "Reuse chart-cell geometry until a surface changes.", {"game-cache-receiver-geometry"});
    args::ValueFlag<uint32_t> gamePhotonWorkMode(parser, "mode", "Photon work bits: 1 beam bounds, 2 material hit groups, 4 reordering, 8 inline tracing, 16 emission order, 32 indexed deposits, 64 cache first hit, 128 cache first two hits, 256 skip empty density work, 512 share optical triangle data, 1024 planar Global atlas, 2048 native Global atomics.", {"game-photon-work-mode"}, 0u);
    args::ValueFlag<uint32_t> gamePhotonSplitDepth(parser, "depth", "Compact continuations: 0 disabled, 1 after the first diffuse hit, 3..12 after a fixed depth.", {"game-photon-split-depth"}, 0u);
    args::ValueFlag<uint32_t> gamePhotonTailPolicy(parser, "policy", "Extra sampling after the first diffuse hit: 0 disabled, 1 uniform, 2 current receiver demand.", {"game-photon-tail-policy"}, 0u);
    args::ValueFlag<float> gamePhotonTailRetention(parser, "fraction", "Base continuation probability for the selected tail policy.", {"game-photon-tail-retention"}, .5f);
    args::Flag gamePhotonPathStats(parser, "", "Measure ray segments, shading hits and diffuse arrivals by bounce (diagnostic).", {"game-photon-path-stats"});
    args::Flag gamePhotonTraceOnly(parser, "", "Suppress photon deposits for a timing control.", {"game-photon-trace-only"});
    args::Flag gameGlobalRefractedSupport(parser, "", "K experimental near-surface Global for coherent transmitted camera paths.", {"game-global-refracted-support"});
    args::Flag gameGlobalPageHalo(parser, "", "L experimental expansion of near-surface Global halos per chart page.", {"game-global-page-halo"});
    args::Flag gameFresnelReflection(parser, "", "Opt-in first-order dielectric Fresnel reflection composite on sspm-game.", {"game-fresnel-reflection"});
    args::Flag gameDecoupledDirect(parser, "", "Decouple exact bounce==0 NEE/RIS direct lighting onto VBufferPM and skip bounce==0 Global photon deposits.", {"game-decoupled-direct"});
    args::Flag gameGeneralPbr(parser, "", "Unlock general PBR materials, nested dielectrics, volume absorption, all light types and normal-mapped caustic beams on sspm-game.", {"game-general-pbr"});
    args::Flag gamePureScreenGi(parser, "", "Replace PlanarGlobalAtlas and BoundaryBuild with pure view-driven Screen + Tangent-Sheet Indirect GI.", {"game-pure-screen-gi"});
    args::Flag gameTemporalReuse(parser, "", "Enable scene-update-gated zero-boiling progressive temporal reuse on sspm-game.", {"game-temporal-reuse"});
    args::ValueFlag<uint32_t> gameStructuredCaustics(parser, "resolution", "I experimental source-domain caustic mesh; 0 disabled, 32..1024 grid.", {"game-structured-caustics"}, 0u);
    args::Flag gameBeamAggregation(parser, "", "H experimental interior kernel aggregation; retains G boundary evaluation.", {"game-beam-aggregation"});
    args::ValueFlag<uint32_t> gameBeamAggregationLimit(parser, "capacity", "H diagnostic effective boundary capacity, 1..33554432.", {"game-beam-aggregation-limit"}, 1u<<25);
    args::Flag transportProbe(parser, "", "GPU transport contracts; requires TransportProbe.pyscene.", {"transport-probe"});
    args::ValueFlag<uint32_t> photonBounces(parser,"count","SSPM photon segments; camera path limit is independent.",{"photon-max-bounces"},10u);
    args::ValueFlag<uint32_t> photonSequence(parser,"mode","0 legacy reset, 1 continuous, 2 stable light samples with fresh tracing.",{"game-photon-sequence"},0u);
    args::Flag cutawayCamera(parser,"","Camera skips opaque backfaces; photon occlusion is unchanged.",{"game-cutaway-camera"});
    args::Flag sequenceReport(parser,"","Record CPU sample ordinals and camera refresh flags for diagnostics.",{"game-sequence-report"});
    args::Flag roiSeries(parser,"","Diagnostic CPU HDR samples only; excludes performance timing.",{"game-roi-series"});
    args::ValueFlag<uint32_t> cameraMotionStart(parser,"frame","First frame with controlled camera step; zero is unrestricted.",{"camera-motion-start-frame"},0u);
    args::ValueFlag<uint32_t> cameraMotionEnd(parser,"frame","Last frame with controlled camera step; zero is unrestricted.",{"camera-motion-end-frame"},0u);
    args::ValueFlag<float> gameRetention(parser, "probability", "Game Global deposit retention (0,1].", {"game-global-retention"}, .3f);
    args::ValueFlag<uint32_t> gameRoulette(parser, "mode", "Game RR: 0 original, 1/2/3 delayed max RGB, 4 RGB L2, 5 quarter diffuse tail.", {"game-roulette-mode"}, 0);
    args::ValueFlag<uint32_t> gameStrata(parser, "mode", "Game analytic emission: 0 original random, 1 equal-area stratified.", {"game-emission-strata"}, 0);
    args::ValueFlag<uint32_t> gameStatistics(parser, "mode", "Game statistics: 0 off, 1 original atomics, 2 wave aggregation.", {"game-statistics-mode"}, 1);
    args::ValueFlag<uint32_t> gameSurface(parser, "mode", "Game receiver checks: 0 legacy, 1 deposits, 2 first layer, 3 two layers, 4 bounded sparse fallback.", {"game-surface-mode"}, 0);
    args::ValueFlag<uint32_t> gameSurfaceChange(parser, "frame", "Diagnostic: switch receiver mode before this one-based frame.", {"game-surface-change-at-frame"}, 0);
    args::ValueFlag<uint32_t> gameSurfaceTo(parser, "mode", "Diagnostic receiver mode after the controlled switch.", {"game-surface-change-to"}, 0);
    args::Flag gameIndependent(parser, "", "Separate purely diffuse arrival deposits from continuation sampling.", {"game-independent-deposit"});
    args::ValueFlag<uint32_t> gameGlobalComponent(parser, "component", "Global display contribution: 0 all, 1 direct first bounce, 2 indirect later bounces. Caustic selection is independent.", {"game-global-component"}, 0);
    args::Flag gamePhotonDiagnostics(parser, "", "Collect slow, sharded photon packet moments; exclude from performance measurements.", {"game-photon-diagnostics"});
    args::ValueFlag<uint32_t> gameScatter(parser,"mode","Photon scattering: 0 original, 1 cell rank, 2 photon rank, 3 first two diffuse directions.",{"game-scatter-sampling"},0);
    args::ValueFlag<float> gameScatterCell(parser,"world","Receiver-cell sampling extent.",{"game-scatter-cell"},.05f);
    args::Flag gameSplit(parser,"split","Separate indirect Global photon density.",{"game-split-estimate"});
    args::ValueFlag<uint32_t> gameDeposit(parser,"mode","Photon deposit: 0 original, 1 wave address aggregation.",{"game-deposit-mode"},0u);
    args::ValueFlag<uint32_t> gameDensity(parser,"mode","Indirect density: 0 Stage 1, 1 receiver-area normalization, 2 geometry boundary support.",{"game-density-mode"},0u);
    args::ValueFlag<uint32_t> gameTrace(parser,"mode","Photon trace: 0 original, 1 prepared, 2 Sobol, 3/4 specialized, 5 original prefix + indirect Sobol.",{"game-trace-mode"},0u);
    args::Flag gameFastDensity(parser,"fast","Separable identical 7x7 direct/caustic density.",{"game-fast-density"});
    args::Flag gameCacheLayout(parser,"cache","Reuse exactly identical emitter indices and quotas, never photon radiance.",{"game-cache-light-layout"});
    args::Flag gameSurfaceFlux(parser,"surface-flux","C1: actual emitter quotas and world receiver area; requires split density mode 0.",{"game-surface-flux"});
    args::Flag gameSmoothGlobal(parser,"smooth-global","Matched-second-moment smooth indirect photon density kernel; requires surface flux.",{"game-smooth-global"});
    args::ValueFlag<uint32_t> gameSurfaceBoundary(parser,"boundary","0 C1, 1 strict, 2 C2, 3 V1 charts, 4 narrow chart detail, 5 all-component scale experiment, 6 near-field support control, 7 guided near-field photons.",{"game-surface-boundary"},0u);
    args::ValueFlag<std::string> gameEvidenceSeeds(parser,"seeds","Headless quality diagnostics: independent photon seeds, reset sample index each frame.",{"game-evidence-seeds"});
    args::ValueFlag<std::string> videoPipe(parser,"pipe","Stream an eight-second dolly to a Windows named pipe.",{"dolly-video-pipe"});
    args::ValueFlag<std::string> videoRawOut(parser,"path","Fast BGRA8 framebuffer stream output (file or Windows named pipe; bypasses per-frame EXR/PNG/JSON overhead).",{"video-raw-out"});
    args::ValueFlag<uint32_t> videoStartFrame(parser,"frame","First 1-based frame written to --video-raw-out (default 1).",{"video-start-frame"},1u);
    args::ValueFlag<uint32_t> videoEndFrame(parser,"frame","Last 1-based frame written to --video-raw-out (0 = up to --frames).",{"video-end-frame"},0u);
    args::ValueFlag<std::string> switchBenchOut(parser,"path","Run in-process algorithm & scene switching latency benchmark and write JSON.",{"switch-bench"});
    args::ValueFlag<std::string> batchJobs(parser,"path","Run multiple verification/video jobs in one process from a JSON job array.",{"batch-jobs"});
    args::ValueFlag<std::string> screenshotOut(parser,"path","Save final display frame to PNG without full EXR/stats dump.",{"screenshot-out"});
    args::ValueFlag<uint32_t> dollyMotion(parser,"motion","0 cosine dolly, 1 translation with stops, 2 yaw with stops.",{"dolly-motion-mode"},0u);
    args::ValueFlag<uint32_t> gameIndirectRadius(parser,"pixels","Indirect Global support radius 3..7.",{"game-indirect-radius"},7u);
    args::Flag asProbe(parser, "", "Run the independent photon acceleration-structure GPU probe.", {"as-probe"});
    args::Flag auxPrecisionProbe(parser, "", "Run the independent auxiliary power GPU probe; requires --headless --clear-only.", {"aux-precision-probe"});
    args::Flag bilateral(parser, "", "Enable the optional SSPM diagnostic bilateral filter.", {"bilateral"});
    args::Flag causticOnly(parser, "", "Collect only caustic photons.", {"caustic-only"});
    args::Flag globalOnly(parser, "", "Collect only global photons.", {"global-only"});
    args::Flag profileGpu(parser, "", "Record synchronized per-pass GPU timestamps for benchmarks.", {"profile-gpu"});
    args::Flag regenerate(parser, "", "Generate a new photon batch every frame.", {"regenerate-every-frame"});
    args::Flag referenceTraversal(parser, "", "V6 reference: force any-hit traversal for opaque triangles too.", {"reference-photon-traversal"});
    args::Flag coupledBandwidth(parser, "", "V6 comparison: use the same photons to select bandwidth and estimate power.", {"v6-coupled-bandwidth"});
    args::Flag disableCoverage(parser, "", "V6 comparison: disable terminal coverage reconstruction.", {"v6-disable-coverage"});
    args::Flag legacyCameraSampling(parser, "", "V6 camera only: reproduce original fixed lobe choices (biased compatibility); photons retain native sampling.", {"legacy-camera-sampling"});
    args::Flag auxCellBins(parser, "", "V6 opt-in: share auxiliary cell deposits only when every original plane predicate accepts.", {"v6-aux-cell-bins"});
    args::ValueFlag<uint32_t> realtimeMode(parser, "mode", "Realtime: 0 raw control, 1 stratified emission, 2 experimental photon footprints.", {"realtime-mode"}, 0);
    args::Flag realtimeDensityInputs(parser, "", "Capture one frame of raw photons and camera terminals for offline density experiments.", {"realtime-density-inputs"});
    args::ValueFlag<uint32_t> densityGpu(parser, "mode", "Fixed-budget density: 1 importance, 2 shared residual, 3 paired exact ROI probe.", {"realtime-density-gpu"}, 0);
    args::ValueFlag<uint32_t> densityIndex(parser, "index", "Density index: 0 S1 lists, 1 local sparse grid, 2 Morton-ordered children.", {"realtime-density-index"}, 0);
    args::ValueFlag<uint32_t> densitySamples(parser, "count", "Fixed-budget density samples per receiver and component.", {"realtime-density-samples"}, 32);
    args::ValueFlag<float> densityCellScale(parser, "scale", "Photon range cell size as a fraction of the kernel radius (0.5 or 1).", {"realtime-density-cell-scale"}, .5f);
    args::Flag densityCooperative(parser, "", "Share sample draws among compatible tile receivers in a GPU wave.", {"realtime-density-cooperative"});
    args::Flag densityPool(parser, "", "Reuse weighted photon proposals in a tile with independent per-receiver stratified selection.", {"realtime-density-pool"});
    args::Flag densityAdaptive(parser, "", "Use normalized density-dependent bandwidth for caustic photon ranges.", {"realtime-density-adaptive"});
    args::Flag densityEarlyRoulette(parser, "", "Use compensated roulette after the first diffuse events.", {"realtime-density-early-roulette"});
    args::ValueFlag<std::string> densityProbe(parser, "x,y,width,height", "Paired exact density probe rectangle.", {"realtime-density-probe"});
    args::ValueFlag<uint32_t> realtimeCamera(parser, "policy", "Realtime camera: 0 original two paths, 1 legacy single, 2 native single, 3 weighted transmission, 4 transmission and a weighted Fresnel alternative.", {"realtime-camera-policy"}, 0);
    args::ValueFlag<uint32_t> sampleOffset(parser, "index", "Realtime deterministic initial camera/photon sample index.", {"realtime-sample-offset"}, 0);
    args::ValueFlag<float> footprintScale(parser, "scale", "Realtime light-domain cell footprint scale.", {"realtime-footprint-scale"}, 1.f);
    args::ValueFlag<float> footprintMaxRadius(parser, "world", "Realtime footprint maximum support bound.", {"realtime-max-radius"}, .06f);
    args::ValueFlag<float> cameraOffsetZ(parser, "world", "Initial camera and target z translation.", {"camera-offset-z"}, 0.f);
    args::ValueFlag<float> cameraStepZ(parser, "world", "Camera and target z translation per frame.", {"camera-step-z"}, 0.f);
    args::ValueFlag<float> cameraStepYaw(parser, "radians", "Rotate around the world Y axis per motion frame.", {"camera-step-yaw"}, 0.f);
    args::ValueFlag<uint32_t> qualityStage(parser, "stage", "Quality ablation stage Q1-Q6.", {"quality-stage"}, 6);
    args::ValueFlag<float> radiusC(parser, "world", "Quality caustic world-space bandwidth.", {"quality-radius-c"}, .025f);
    args::ValueFlag<float> radiusG(parser, "world", "Quality global world-space bandwidth.", {"quality-radius-g"}, .075f);
    args::Flag noSplit(parser, "", "Quality native stochastic camera control.", {"quality-no-split"});
    args::Flag noJitter(parser, "", "Quality pixel-center camera control.", {"quality-no-jitter"});
    args::Flag noAccumulation(parser, "", "Quality disable static unfiltered film mean.", {"quality-no-accumulate"});
    args::Flag fixedRadius(parser, "", "Quality fixed-bandwidth control.", {"quality-fixed-radius"});
    args::Flag noFilter(parser, "", "Quality disable spatial reconstruction.", {"quality-no-filter"});
    args::Flag noTemporal(parser, "", "Quality disable temporal reconstruction.", {"quality-no-temporal"});
    args::Flag isotropic(parser, "", "Quality isotropic footprint control.", {"quality-isotropic"});
    args::Flag noWorld(parser, "", "Quality disable world fallback control.", {"quality-no-world"});
    args::Flag noFast(parser, "", "Quality exact-query performance control.", {"quality-no-fast"});
    args::Flag adaptiveBudget(parser, "", "Quality reduce motion/change photon allocation with exact source normalization.", {"quality-adaptive-budget"});
    args::Flag previewReuse(parser, "", "Quality approximate adaptive preview queries; requires accumulation off.", {"quality-preview-reuse"});
    args::Flag nativeReceivers(parser, "", "Quality evaluate full native BSDF from photon directions.", {"quality-native-receivers"});
    args::Flag referenceMean(parser, "", "V6 comparison: average unchanged v6 outputs in a separate signal.", {"reference-film-mean"});
    args::ValueFlag<uint32_t> lightChange(parser, "frame", "Quality evidence: change light before this one-based frame.", {"light-change-at-frame"}, 0);
    args::ValueFlag<float> lightScale(parser, "scale", "Quality evidence: intensity multiplier.", {"light-scale"}, .25f);
    args::ValueFlag<uint32_t> waterChange(parser, "frame", "Quality evidence: deform water vertices before this frame.", {"water-change-at-frame"}, 0);
    args::ValueFlag<float> waterDeformation(parser, "world", "Quality evidence: bounded sinusoidal vertex warp.", {"water-deformation"}, .025f);
    args::Flag waterMotion(parser, "", "Continue controlled water vertex deformation each frame.", {"water-motion"});
    args::ValueFlag<uint32_t> auxBinCapacity(parser, "bins", "V6 diagnostic active bin capacity; allocated capacity remains fixed.",
        {"v6-aux-bin-capacity"}, hrender::ReceiverPatches::kMaxBins);
    args::ValueFlag<uint32_t> warmup(parser, "frames", "Warmup frames excluded by benchmark analysis.", {"benchmark-warmup"}, 8);
    args::ValueFlag<uint32_t> kernelMin(parser, "radius", "Adaptive minimum screen radius.", {"kernel-min-radius"}, 1);
    args::ValueFlag<uint32_t> kernelMax(parser, "radius", "Adaptive maximum screen radius, at most 7.", {"kernel-max-radius"}, 7);
    args::ValueFlag<uint32_t> kernelTarget(parser, "count", "Target photons per adaptive class footprint.", {"kernel-target-photons"}, 24);
    args::ValueFlag<float> normalThreshold(parser, "cosine", "Adaptive neighbor normal cosine threshold.", {"kernel-normal-threshold"}, .9f);
    args::ValueFlag<float> planeTolerance(parser, "factor", "Adaptive plane tolerance relative to pixel footprint.", {"kernel-plane-tolerance"}, .25f);
    args::ValueFlag<float> cameraStep(parser, "distance", "Translate camera and target along x each frame.", {"camera-step-x"}, 0.f);
    args::ValueFlag<float> cameraFocalLength(parser, "mm", "Camera focal length for photon renderers.", {"camera-focal-length"}, 66.f);
    args::Flag tonemapDisplay(parser, "", "Apply camera EV + ACES tonemapping to display/PNG preview while keeping linear EXR.", {"tonemap"});
    args::ValueFlag<float> exposureStops(parser, "stops", "Manual display exposure adjustment in EV stops.", {"exposure"}, 0.f);
    args::Flag animateProps(parser, "", "Enable imported scene prop animations each frame.", {"animate-props"});
    args::Flag giSingleFrame(parser, "", "Disable temporal reuse in sspm-gi for single-frame ablation.", {"gi-single-frame"});
    args::ValueFlag<uint32_t> giRisCandidates(parser, "count", "Direct RIS candidate count M in sspm-gi.", {"gi-ris-candidates"}, 8u);
    args::ValueFlag<float> giWorldRadius(parser, "world", "Override indirect world kernel radius in sspm-gi (0=auto).", {"gi-world-radius"}, 0.f);
    args::ValueFlag<float> cameraTargetY(parser, "height", "Override the camera target world y.", {"camera-target-y"});
    args::ValueFlag<float> cameraTargetZ(parser, "depth", "Override the camera target world z.", {"camera-target-z"});
    args::ValueFlag<std::string> renderer(parser, "name", "preview, vbuffer, sspm, sspm-game, sspm-gi, sspm-adaptive, sspm-v6, sspm-quality, sspm-realtime, rtpm, restir-pt, restir-pt-nrd or pathtracer-gt.", {"renderer"}, "preview");
    args::ValueFlag<std::string> display(parser, "channel", "Displayed resource name.", {"display"}, "finalOutput");
    args::ValueFlag<uint32_t> samplingMode(parser, "mode", "0 native, 1 legacy importance, 2 reference.", {"sampling-mode"}, 1);
    args::ValueFlag<uint32_t> photonCount(parser, "count", "Emitted photon budget.", {"photon-count"}, 3000000);
    args::ValueFlag<uint32_t> seed(parser, "seed", "Reproducible photon seed.", {"seed"}, 1337);
    args::ValueFlag<uint32_t> causticCapacity(parser, "count", "RTPM capacity, zero grows automatically.", {"caustic-capacity"}, 0);
    args::ValueFlag<uint32_t> globalCapacity(parser, "count", "RTPM capacity, zero grows automatically.", {"global-capacity"}, 0);
    args::ValueFlag<uint32_t> moveAtFrame(parser, "frame", "Translate camera +0.02 x before this one-based frame.", {"move-at-frame"}, 0);
    args::ValueFlag<float> cameraOffsetX(parser, "offset", "Initial camera and target translation along x.", {"camera-offset-x"}, 0.f);
    args::ValueFlag<std::string> captureFrames(parser, "frames", "Comma-separated frame snapshots.", {"capture-frames"});
    args::ValueFlag<std::string> captureChannels(parser, "channels", "Optional comma-separated evidence channels.", {"capture-channels"});
    args::ValueFlag<std::string> scene(parser, "path", "Scene path.", {"scene"});
    args::ValueFlag<std::string> report(parser, "path", "Write JSON validation evidence.", {"report"});
    args::ValueFlag<std::string> capture(parser, "path", "Capture the last frame.", {"capture-dir"});
    args::ValueFlag<uint32_t> frames(parser, "count", "Stop after this number of frames.", {"frames"});
    args::ValueFlag<uint32_t> width(parser, "pixels", "Frame width.", {"width"}, 1920);
    args::ValueFlag<uint32_t> height(parser, "pixels", "Frame height.", {"height"}, 1080);
    try { parser.ParseCLI(argc, argv); }
    catch (const args::Help&) { std::cout << parser; return 0; }
    catch (const args::ParseError& error) { std::cerr << error.what() << '\n' << parser; return 2; }
    SampleAppConfig config;
    config.windowDesc.title = "HRenderNew";
    config.windowDesc.resizableWindow = true;
    config.windowDesc.width = args::get(width);
    config.windowDesc.height = args::get(height);
    config.headless = bool(headless);
    config.showUI = !config.headless;
    config.pauseTime = true;
    config.deviceDesc.type = Device::Type::D3D12;
    config.deviceDesc.gpu = 0;
    // Debug and Release both run by default without optional Graphics Tools.
    config.deviceDesc.enableDebugLayer = bool(debugLayer);
    hrender::Options options;
    options.clearOnly = bool(clearOnly);
    options.selfTest = bool(selfTest);
    options.exerciseLifecycle = bool(lifecycle);
    options.renderer = args::get(renderer);
    options.gameCameraPolicy = args::get(gameCamera);
    options.gameConsistentTransport = bool(gameTransport);
    options.gameAdaptiveGuide = bool(gameAdaptiveGuide);
    options.gameSurfaceGlobal = bool(gameSurfaceGlobal);
    options.gameCausticFootprint = bool(gameCausticFootprint);
    options.gameReferenceAlignment = args::get(gameReferenceAlignment);
    options.gameWorldFootprint = args::get(gameWorldFootprint);
    options.gameStructuredCaustics = args::get(gameStructuredCaustics);
    options.gameFluxField = args::get(gameFluxField);
    options.gameFluxFieldFractional = bool(gameFluxFieldFractional);
    options.gameFluxFieldMode = args::get(gameFluxFieldMode);
    options.gameCausticScanline = args::get(gameCausticScanline);
    if (options.gameCausticScanline && options.renderer != "sspm-game")
        throw std::invalid_argument("Caustic scanline comparison requires sspm-game.");
    options.gameTerminalFluxField = bool(gameTerminalFluxField);
    options.gameCacheReceiverGeometry = bool(gameCacheReceiverGeometry);
    options.gamePhotonWorkMode = args::get(gamePhotonWorkMode);
    options.gamePhotonSplitDepth = args::get(gamePhotonSplitDepth);
    options.gamePhotonTailPolicy = args::get(gamePhotonTailPolicy);
    options.gamePhotonTailRetention = args::get(gamePhotonTailRetention);
    options.gamePhotonPathStats = bool(gamePhotonPathStats);
    options.gamePhotonTraceOnly = bool(gamePhotonTraceOnly);
    options.gameGlobalRefractedSupport = bool(gameGlobalRefractedSupport);
    options.gameGlobalPageHalo = bool(gameGlobalPageHalo);
    options.gameFresnelReflection = bool(gameFresnelReflection);
    if (options.gameFresnelReflection && options.renderer != "sspm-game")
        throw std::invalid_argument("--game-fresnel-reflection requires sspm-game.");
    options.gameDecoupledDirect = bool(gameDecoupledDirect);
    if (options.gameDecoupledDirect && options.renderer != "sspm-game")
        throw std::invalid_argument("--game-decoupled-direct requires sspm-game.");
    options.gameGeneralPbr = bool(gameGeneralPbr);
    if (options.gameGeneralPbr && options.renderer != "sspm-game")
        throw std::invalid_argument("--game-general-pbr requires sspm-game.");
    options.gamePureScreenGi = bool(gamePureScreenGi);
    if (options.gamePureScreenGi && options.renderer != "sspm-game")
        throw std::invalid_argument("--game-pure-screen-gi requires sspm-game.");
    options.gameTemporalReuse = bool(gameTemporalReuse);
    if (options.gameTemporalReuse && options.renderer != "sspm-game")
        throw std::invalid_argument("--game-temporal-reuse requires sspm-game.");
    options.diagnosticBeamScale = args::get(diagnosticBeamScale);
    options.gameBeamAggregation = bool(gameBeamAggregation);
    options.gameBeamAggregationLimit = args::get(gameBeamAggregationLimit);
    options.transportProbe = bool(transportProbe);
    if (options.gameConsistentTransport && !gameCamera) options.gameCameraPolicy = 1;
    options.photonMaxBounces=args::get(photonBounces);options.gamePhotonSequence=args::get(photonSequence);
    options.gameCutawayCamera=bool(cutawayCamera);options.gameSequenceReport=bool(sequenceReport);
    options.gameRoiSeries=bool(roiSeries);
    options.cameraMotionStart=args::get(cameraMotionStart);options.cameraMotionEnd=args::get(cameraMotionEnd);
    if(!options.photonMaxBounces || options.photonMaxBounces>64u || options.gamePhotonSequence>2u ||
       (options.cameraMotionEnd && options.cameraMotionStart>options.cameraMotionEnd))
        throw std::invalid_argument("Invalid photon bounce, sequence or controlled camera interval.");
    options.gameGlobalRetention = args::get(gameRetention);
    options.gameRouletteMode = args::get(gameRoulette);
    options.gameEmissionStrata = args::get(gameStrata);
    options.gameStatisticsMode = args::get(gameStatistics);
    options.gameSurfaceMode = args::get(gameSurface);
    options.gameSurfaceChangeAtFrame = args::get(gameSurfaceChange);
    options.gameSurfaceChangeTo = args::get(gameSurfaceTo);
    if (options.gameSurfaceChangeTo > 4u || ((bool(gameSurfaceChange) || bool(gameSurfaceTo)) && options.renderer != "sspm-game"))
        throw std::invalid_argument("Receiver mode changes require sspm-game and mode 0..4.");
    options.gameIndependentDeposit = bool(gameIndependent);
    options.gameGlobalComponent = args::get(gameGlobalComponent);
    options.gamePhotonDiagnostics = bool(gamePhotonDiagnostics);
    options.gameScatterSampling=args::get(gameScatter);
    options.gameScatterCellSize=args::get(gameScatterCell);
    options.gameSplitEstimate=bool(gameSplit);
    options.gameDepositMode=args::get(gameDeposit);
    options.gameDensityMode=args::get(gameDensity);
    options.gameTraceMode=args::get(gameTrace);
    options.gameFastDensity=bool(gameFastDensity);
    options.gameCacheLightLayout=bool(gameCacheLayout);
    options.gameSurfaceFlux=bool(gameSurfaceFlux);
    options.gameSmoothGlobal=bool(gameSmoothGlobal);
    options.gameSurfaceBoundary=args::get(gameSurfaceBoundary);
    if ((options.gameFastDensity && !options.gameSplitEstimate) || (options.gameTraceMode!=0u && options.gameScatterSampling!=0u))
        throw std::invalid_argument("Fast density requires split estimate; prepared materials require original scatter mode.");
    if (options.gameDepositMode>1u || options.gameDensityMode>2u || options.gameTraceMode>5u ||
        ((bool(gameDeposit)||bool(gameDensity)||bool(gameTrace)||bool(gameFastDensity)||bool(gameCacheLayout)) && options.renderer!="sspm-game") ||
        (options.gameDensityMode!=0u && !options.gameSplitEstimate))
        throw std::invalid_argument("Stage 2 modes require sspm-game; nonzero density needs split estimate.");
    if(gameEvidenceSeeds)
    {
        std::stringstream stream(args::get(gameEvidenceSeeds));std::string token;
        while(std::getline(stream,token,','))
        {
            size_t consumed=0;const auto parsedSeed=std::stoull(token,&consumed);
            if(consumed!=token.size() || parsedSeed>4294967295ull || options.gameEvidenceSeeds.size()>=64u)
                throw std::invalid_argument("Evidence seed list requires at most 64 uint32 values.");
            options.gameEvidenceSeeds.push_back(uint32_t(parsedSeed));
        }
        if(options.gameEvidenceSeeds.empty()) throw std::invalid_argument("Empty evidence seed list.");
    }
    if (videoPipe)
    {
        const auto pipe=args::get(videoPipe);
        const bool fixedBudget = options.renderer == "sspm-realtime" && args::get(densityGpu) >= 1u && args::get(densityGpu) <= 2u;
        if(pipe.rfind("\\\\.\\pipe\\",0)!=0u || (!fixedBudget && options.renderer!="sspm-game" && options.renderer!="sspm-gi") ||
            config.windowDesc.width!=1920u || config.windowDesc.height!=1080u)
            throw std::invalid_argument("Dolly recording requires sspm-game, sspm-gi or fixed-budget SSPM, 1920x1080 and a Windows named pipe.");
        options.videoPipe=pipe;
    }
    if (videoRawOut)
    {
        const auto rawStr = args::get(videoRawOut);
        options.videoRawOut = (rawStr.rfind("\\\\.\\pipe\\", 0) == 0u)
            ? std::filesystem::path(rawStr)
            : std::filesystem::absolute(rawStr);
        options.videoStartFrame = std::max(1u, args::get(videoStartFrame));
        options.videoEndFrame = args::get(videoEndFrame);
    }
    if (switchBenchOut)
        options.switchBenchOut = std::filesystem::absolute(args::get(switchBenchOut));
    if (batchJobs)
        options.batchJobsPath = std::filesystem::absolute(args::get(batchJobs));
    if (screenshotOut)
        options.screenshotOut = std::filesystem::absolute(args::get(screenshotOut));
    options.dollyMotion=args::get(dollyMotion);
    if(options.dollyMotion>2u || (bool(dollyMotion) && !videoPipe))
        throw std::invalid_argument("Dolly motion mode 0..2 requires a recording pipe.");
    options.gameIndirectRadius=args::get(gameIndirectRadius);
    if(options.gameIndirectRadius<3u || options.gameIndirectRadius>7u ||
        ((bool(gameSplit)||bool(gameIndirectRadius)) && options.renderer!="sspm-game") ||
        (options.gameSplitEstimate && options.gameSurfaceMode!=0u))
        throw std::invalid_argument("Split density requires sspm-game, legacy receiver mode and radius 3..7.");
    if (options.gameScatterSampling>3u || !std::isfinite(options.gameScatterCellSize) || options.gameScatterCellSize<=0.f ||
        ((bool(gameScatter)||bool(gameScatterCell)) && options.renderer!="sspm-game"))
        throw std::invalid_argument("Scatter sampling requires sspm-game, mode 0..3 and positive cell size.");
    if (options.gameGlobalComponent > 2u || ((bool(gameGlobalComponent) || bool(gamePhotonDiagnostics)) && options.renderer != "sspm-game"))
        throw std::invalid_argument("Global diagnostics require sspm-game and component 0..2.");
    options.captureRaw = !captureNoRaw;
    options.surfaceReplayInputs = bool(surfaceReplayInputs);
    if (globalReplayInstance) options.globalReplayInstance = args::get(globalReplayInstance);
    options.display = args::get(display);
    options.samplingMode = args::get(samplingMode);
    options.photonCount = args::get(photonCount);
    options.photonCountExplicit = bool(photonCount);
    options.seed = args::get(seed);
    options.causticCapacity = args::get(causticCapacity);
    options.globalCapacity = args::get(globalCapacity);
    options.moveAtFrame = args::get(moveAtFrame);
    options.cameraOffsetX = args::get(cameraOffsetX);
    options.bilateral = bool(bilateral);
    options.profileGpu = bool(profileGpu);
    options.regenerateEveryFrame = bool(regenerate);
    options.referencePhotonTraversal = bool(referenceTraversal);
    options.coupledV6Bandwidth = bool(coupledBandwidth);
    options.disableV6Coverage = bool(disableCoverage);
    options.legacyCameraSampling = bool(legacyCameraSampling);
    options.v6AuxCellBins = bool(auxCellBins);
    options.realtime.mode = args::get(realtimeMode);
    options.realtime.densityInputsOnly = bool(realtimeDensityInputs);
    options.realtime.density.mode = args::get(densityGpu);
    options.realtime.density.index = args::get(densityIndex);
    options.realtime.density.samples = args::get(densitySamples);
    options.realtime.density.cellScale = args::get(densityCellScale);
    options.realtime.density.cooperative = bool(densityCooperative);
    options.realtime.density.pool = bool(densityPool);
    options.realtime.density.adaptiveCaustic = bool(densityAdaptive);
    options.realtime.density.earlyRoulette = bool(densityEarlyRoulette);
    options.realtime.cameraPolicy = args::get(realtimeCamera);
    if (options.realtime.cameraPolicy > 4 || (realtimeCamera && options.renderer != "sspm-realtime"))
        FALCOR_THROW("--realtime-camera-policy requires sspm-realtime and a value in [0,4].");
    options.realtime.sampleOffset = args::get(sampleOffset);
    options.realtime.footprintScale = args::get(footprintScale);
    options.realtime.footprintMaxRadius = args::get(footprintMaxRadius);
    options.cameraOffsetZ = args::get(cameraOffsetZ); options.cameraStepZ = args::get(cameraStepZ);
    if (!std::isfinite(options.cameraOffsetZ) || !std::isfinite(options.cameraStepZ)) FALCOR_THROW("Camera z offset/step must be finite.");
    options.quality.stage = args::get(qualityStage);
    options.quality.fastQueries = !bool(noFast);
    options.quality.adaptiveBudget = bool(adaptiveBudget);
    options.quality.previewReuse = bool(previewReuse);
    options.quality.causticRadius = args::get(radiusC); options.quality.globalRadius = args::get(radiusG);
    options.quality.splitCamera = !noSplit; options.quality.jitter = !noJitter;
    options.quality.accumulate = !noAccumulation; options.quality.progressive = !fixedRadius;
    options.quality.spatial = !noFilter; options.quality.temporal = !noTemporal;
    options.quality.anisotropic = !isotropic; options.quality.worldFallback = !noWorld;
    options.quality.nativeReceivers = bool(nativeReceivers);
    options.referenceFilmMean = bool(referenceMean);
    options.lightChangeAtFrame = args::get(lightChange); options.lightScale = args::get(lightScale);
    options.waterChangeAtFrame = args::get(waterChange); options.waterDeformation = args::get(waterDeformation);
    options.waterMotion = bool(waterMotion);
    if (!std::isfinite(options.lightScale) || options.lightScale < 0.f || !std::isfinite(options.waterDeformation) ||
        std::abs(options.waterDeformation) > .1f || (options.waterMotion && !options.waterChangeAtFrame))
        FALCOR_THROW("Invalid controlled dynamic evidence options.");
    if (captureChannels)
    {
        std::stringstream stream(args::get(captureChannels));
        std::string name;
        while (std::getline(stream, name, ','))
        {
            if (name.empty() || name.find_first_of("/\\:") != std::string::npos) FALCOR_THROW("Invalid evidence channel name.");
            options.captureChannels.push_back(name);
        }
        if (options.captureChannels.empty()) FALCOR_THROW("Empty evidence channel list.");
    }
    options.v6AuxBinCapacity = args::get(auxBinCapacity);
    options.benchmarkWarmup = args::get(warmup);
    options.kernelMinRadius = args::get(kernelMin);
    options.kernelMaxRadius = args::get(kernelMax);
    options.kernelTargetPhotons = args::get(kernelTarget);
    options.kernelNormalThreshold = args::get(normalThreshold);
    options.kernelPlaneTolerance = args::get(planeTolerance);
    options.cameraStepX = args::get(cameraStep);
    options.cameraStepYaw = args::get(cameraStepYaw);
    if (!std::isfinite(options.cameraStepYaw)) FALCOR_THROW("Camera yaw step must be finite.");
    options.cameraFocalLength = args::get(cameraFocalLength);
    options.cameraFocalLengthExplicit = bool(cameraFocalLength);
    options.tonemapDisplay = bool(tonemapDisplay);
    options.exposureStops = args::get(exposureStops);
    options.animateSceneProps = bool(animateProps);
    options.giSingleFrame = bool(giSingleFrame);
    options.giRisCandidates = args::get(giRisCandidates);
    options.giWorldRadius = args::get(giWorldRadius);
    if (cameraTargetY) options.cameraTargetY = args::get(cameraTargetY);
    if (cameraTargetZ) options.cameraTargetZ = args::get(cameraTargetZ);
    if (!std::isfinite(options.cameraFocalLength) || options.cameraFocalLength <= 0.f ||
        (options.cameraTargetY && !std::isfinite(*options.cameraTargetY)) ||
        (options.cameraTargetZ && !std::isfinite(*options.cameraTargetZ))) FALCOR_THROW("Camera lens and target must be finite; focal length must be positive.");
    if (options.renderer == "sspm-adaptive" || options.renderer == "sspm-v6") options.samplingMode = 0;
    if (options.renderer == "sspm-quality" || options.renderer == "sspm-realtime")
    {
        options.samplingMode = 0;
        if (!photonCount) options.photonCount = 200000;
    }
    if (options.renderer == "sspm-realtime" && (noFast || noWorld || previewReuse || adaptiveBudget || referenceMean))
        FALCOR_THROW("Realtime RT2 requires current-frame world/fast queries, fixed budget, and no image reuse or film mean.");
    if (options.legacyCameraSampling && options.renderer != "sspm-v6") FALCOR_THROW("--legacy-camera-sampling requires --renderer sspm-v6.");
    // SSPM 单帧输出不变；仅允许无窗口诊断生成独立参考，禁止混入实时验收。
    if (options.referenceFilmMean && options.renderer != "sspm-v6" && !(options.renderer=="sspm-game" && config.headless))
        FALCOR_THROW("--reference-film-mean requires sspm-v6 or headless sspm-game reference diagnostics.");
    if (options.v6AuxCellBins && options.renderer != "sspm-v6") FALCOR_THROW("--v6-aux-cell-bins requires --renderer sspm-v6.");
    if (auxBinCapacity && options.renderer != "sspm-v6") FALCOR_THROW("--v6-aux-bin-capacity requires --renderer sspm-v6.");
    if (options.v6AuxBinCapacity == 0u || options.v6AuxBinCapacity > hrender::ReceiverPatches::kMaxBins)
        FALCOR_THROW("--v6-aux-bin-capacity must be in [1,1048576].");
    if (captureFrames)
    {
        std::stringstream stream(args::get(captureFrames));
        std::string token;
        while (std::getline(stream, token, ','))
        {
            size_t consumed = 0;
            auto value = std::stoul(token, &consumed);
            if (consumed != token.size() || !value || value > UINT32_MAX) FALCOR_THROW("Invalid capture frame '{}'.", token);
            options.captureFrames.push_back(uint32_t(value));
        }
    }
    options.denoise = !noNrd && options.renderer != "sspm-game";
    if (options.gameCameraPolicy > 3u || (gameCamera && options.renderer != "sspm-game"))
        FALCOR_THROW("--game-camera-policy requires sspm-game and a value of 0..3.");
    if (options.gameConsistentTransport && (options.renderer != "sspm-game" || !options.gameSurfaceFlux ||
        options.samplingMode != 0u || (options.gameCameraPolicy != 1u && options.gameCameraPolicy != 3u)))
        FALCOR_THROW("Transport A requires sspm-game, SurfaceFlux, native sampling and camera policy 1 or 3.");
    if (options.gameAdaptiveGuide && (!options.gameConsistentTransport || options.gameSurfaceBoundary != 7u))
        FALCOR_THROW("--game-adaptive-guide requires --game-consistent-transport and --game-surface-boundary 7.");
    if (options.gameSurfaceGlobal && !options.gameAdaptiveGuide)
        FALCOR_THROW("--game-surface-global requires --game-adaptive-guide.");
    if (options.gameCausticFootprint && !options.gameSurfaceGlobal)
        FALCOR_THROW("--game-caustic-footprint requires --game-surface-global.");
    if (options.gameReferenceAlignment > 3u || (options.gameReferenceAlignment && !options.gameCausticFootprint))
        FALCOR_THROW("--game-reference-alignment requires caustic footprints and mode 0..3.");
    if (options.gameWorldFootprint > 3u || (options.gameWorldFootprint && options.gameReferenceAlignment != 3u))
        FALCOR_THROW("--game-world-footprint requires reference alignment 3 and mode 0..3.");
    if (options.gameCameraPolicy == 3u && !options.gameConsistentTransport)
        FALCOR_THROW("Full radiance camera policy 3 requires --game-consistent-transport.");
    if (!std::isfinite(options.gameGlobalRetention) || options.gameGlobalRetention <= 0.f || options.gameGlobalRetention > 1.f ||
        options.gameRouletteMode > 5u || options.gameEmissionStrata > 1u || options.gameStatisticsMode > 2u || options.gameSurfaceMode > 4u ||
        ((bool(gameRetention) || bool(gameRoulette) || bool(gameStrata) || bool(gameStatistics) || bool(gameSurface) || bool(gameIndependent)) && options.renderer != "sspm-game"))
        FALCOR_THROW("Game photon options require sspm-game, retention in (0,1], RR 0..5 and emission 0..1.");
    options.asProbe = bool(asProbe);
    options.auxiliaryPrecisionProbe = bool(auxPrecisionProbe);
    if (options.auxiliaryPrecisionProbe && (!config.headless || !options.clearOnly || options.renderer != "preview" ||
        options.selfTest || options.asProbe || options.exerciseLifecycle))
        FALCOR_THROW("--aux-precision-probe requires --headless --clear-only with the preview renderer and no other probes/lifecycle.");
    if (!std::isfinite(options.cameraOffsetX) || !std::isfinite(options.cameraStepX)) FALCOR_THROW("Camera offset/step must be finite.");
    options.enableGlobal = !causticOnly;
    options.enableCaustic = !globalOnly;
    if (options.renderer != "preview" && options.renderer != "vbuffer" && options.renderer != "sspm" && options.renderer != "sspm-adaptive" && options.renderer != "sspm-v6" && options.renderer != "rtpm" && options.renderer != "sspm-quality" && options.renderer != "sspm-realtime" && options.renderer != "sspm-game" && options.renderer != "sspm-gi" && options.renderer != "restir-pt" && options.renderer != "restir-pt-nrd" && options.renderer != "pathtracer-gt")
        FALCOR_THROW("Unknown renderer '{}'.", options.renderer);
    if (options.samplingMode > 2 || !options.photonCount || (causticOnly && globalOnly))
        FALCOR_THROW("Invalid sampling mode, photon count or mutually exclusive photon selection.");
    options.frames = frames ? args::get(frames) : (config.headless ? 8 : 0);
    if(!options.gameEvidenceSeeds.empty() && (!config.headless || options.renderer!="sspm-game" ||
        options.frames!=options.gameEvidenceSeeds.size() || options.referenceFilmMean))
        throw std::invalid_argument("Evidence seeds require headless sspm-game, one frame per seed, no reference mean.");
    if (scene) options.scene = args::get(scene);
    if (report) options.report = std::filesystem::absolute(args::get(report));
    if (capture) options.captureDirectory = std::filesystem::absolute(args::get(capture));
    if (options.surfaceReplayInputs && (!config.headless || options.renderer != "sspm-game" || options.frames != 1 ||
        (!options.gameTerminalFluxField && !options.gameCausticScanline) || options.gameWorldFootprint != 2u || !options.enableCaustic ||
        options.clearOnly || options.captureDirectory.empty() || options.report.empty() || !options.captureFrames.empty() ||
        options.referenceFilmMean || options.exerciseLifecycle))
        FALCOR_THROW("Surface replay inputs require one headless sspm-game frame with world-space caustic beams, a terminal field or a screen caustic mode, --capture-dir and --report.");
    if (options.globalReplayInstance && (!config.headless || options.renderer != "sspm-game" || options.frames != 1 ||
        !options.enableGlobal || options.gameWorldFootprint != 2u || (options.gamePhotonWorkMode & 1024u) == 0u ||
        *options.globalReplayInstance == ~0u || options.clearOnly || options.captureDirectory.empty() ||
        options.report.empty() || !options.captureFrames.empty() || options.referenceFilmMean || options.exerciseLifecycle))
        FALCOR_THROW("Global replay requires one headless world-footprint sspm-game frame with planar Global, --capture-dir and --report.");
    auto& density = options.realtime.density;
    if (densityProbe)
    {
        std::istringstream input(args::get(densityProbe));
        char a, b, c;
        if (!(input >> density.roi.x >> a >> density.roi.y >> b >> density.roi.z >> c >> density.roi.w) ||
            a != ',' || b != ',' || c != ',' || !(input >> std::ws).eof() ||
            density.roi.z == 0 || density.roi.w == 0 || density.roi.z > 64 || density.roi.w > 64 ||
            uint64_t(density.roi.x) + density.roi.z > config.windowDesc.width ||
            uint64_t(density.roi.y) + density.roi.w > config.windowDesc.height)
            FALCOR_THROW("Density probe must be a rectangle within the frame, up to 64x64 pixels.");
    }
    if ((densityGpu || densityIndex || densitySamples || densityCellScale || densityProbe || densityCooperative || densityPool ||
        densityAdaptive || densityEarlyRoulette) &&
        (options.renderer != "sspm-realtime" || density.mode < 1 || density.mode > 3 || density.index > 2 ||
        (density.index && density.cooperative) || ((density.pool || density.adaptiveCaustic || density.earlyRoulette) && !density.index) ||
        options.realtime.mode > 1 || options.quality.nativeReceivers || options.clearOnly || options.exerciseLifecycle ||
        density.samples < 1 || density.samples > 128 || (density.cellScale != .5f && density.cellScale != 1.f) ||
        (density.mode == 3 && (!densityProbe ||
        !config.headless || options.frames != 1 || options.captureDirectory.empty() || options.report.empty() || !options.captureFrames.empty()))))
        FALCOR_THROW("Fixed-budget density requires sspm-realtime mode 0/1 and Lambert receivers. A paired probe requires one headless frame, --capture-dir and --report.");
    if (densityProbe && density.mode != 3 && (!density.index || !config.headless || !options.profileGpu ||
        !options.captureDirectory.empty() || options.report.empty() || videoPipe))
        FALCOR_THROW("A gather timing crop requires the local index, --headless --profile-gpu and --report.");
    if (realtimeDensityInputs && (!config.headless || options.renderer != "sspm-realtime" || options.frames != 1 ||
        options.realtime.mode > 1 || options.clearOnly || options.profileGpu || !options.captureFrames.empty() || (density.mode && density.mode != 3) ||
        options.quality.nativeReceivers || options.captureDirectory.empty() || options.report.empty()))
        FALCOR_THROW("Density inputs require headless sspm-realtime mode 0/1, one frame, Lambert receivers, --capture-dir and --report.");
    if (!config.windowDesc.width || !config.windowDesc.height || (config.headless && !options.frames))
        FALCOR_THROW("Positive frame dimensions and a bounded headless frame count are required.");
    if (options.exerciseLifecycle && (!config.headless || options.frames < 5))
        FALCOR_THROW("Lifecycle validation requires --headless and --frames of at least 5.");
    hrender::HRenderApp app(config, options);
    return app.run();
}
int main(int argc, char** argv) { return catchAndReportAllExceptions([&] { return runMain(argc, argv); }); }
