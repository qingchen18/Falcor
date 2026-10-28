#include "HRenderApp.h"
#include "Core/AssetResolver.h"
#include "Core/Pass/ComputePass.h"
#include "Utils/Timing/Clock.h"
#include "Passes/PhotonAccelerationStructure.h"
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
nlohmann::ordered_json toJson(const float4& v) { return {v.x, v.y, v.z, v.w}; }
void require(bool condition, const std::string& message)
{
    if (!condition) FALCOR_THROW("HRender validation failed: {}", message);
}
} // namespace

HRenderApp::HRenderApp(const SampleAppConfig& config, Options options) : SampleApp(config), mOptions(std::move(options))
{
    mReport = {{"stage", "P0-P2"}, {"renderer", "desktop-raster-material-preview"}, {"photonAlgorithmsMigrated", false},
               {"vrEnabled", false}, {"success", false}, {"sceneLoads", 0}, {"resizeEvents", 0}};
}

void HRenderApp::onLoad(RenderContext* context)
{
    auto& resolver = AssetResolver::getDefaultResolver();
    resolver.addSearchPath(getRuntimeDirectory());
    resolver.addSearchPath(getRuntimeDirectory() / "data");
    mpResources = std::make_shared<ResourceManager>(getDevice(), getTargetFbo()->getWidth(), getTargetFbo()->getHeight());
    mpResources->registerLegacyDesktopResources();
    mpResources->initializeResources();
    configurePipeline(context);
    mReport["adapter"] = getDevice()->getInfo().adapterName;
    if (!mOptions.clearOnly)
    {
        const char* defaultScene = mOptions.renderer == "preview" || mOptions.selfTest ? kDefaultScene :
            "data/HRender/scenes/water-caustic/waterCaustic.pyscene";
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
    mpPipeline = std::make_unique<RenderingPipeline>(mpResources);
    mpPipeline->setProfilingEnabled(mOptions.profileGpu);
    mpVBuffer.reset();
    mpSSPM.reset();
    mpAdaptiveSSPM.reset();
    mpRTPM.reset();
    mpDenoise.reset();
    if (mOptions.renderer == "preview")
    {
        mpPipeline->addPass(std::make_shared<PreviewPass>([this](RenderContext* renderContext)
        {
            if (!mpScene) return;
            mpPreview->getState()->setFbo(getTargetFbo());
            mpScene->rasterize(renderContext, mpPreview->getState().get(), mpPreview->getVars().get());
        }), context);
    }
    else
    {
        mpVBuffer = std::make_shared<VBufferPM>(getDevice());
        mpVBuffer->setAdaptiveSSPM(mOptions.renderer == "sspm-adaptive");
        if (mOptions.renderer == "sspm-adaptive") mOptions.samplingMode = 0;
        mpVBuffer->setSamplingMode(mOptions.samplingMode);
        mpPipeline->addPass(mpVBuffer, context);
        if (mOptions.renderer == "sspm")
        {
            SSPM::Settings settings;
            settings.photonCount = mOptions.photonCount;
            settings.randomSeed = mOptions.seed;
            settings.samplingMode = mOptions.samplingMode;
            settings.enableGlobal = mOptions.enableGlobal;
            settings.enableCaustic = mOptions.enableCaustic;
            settings.useBilateralFilter = mOptions.bilateral;
            settings.regenerateEveryFrame = mOptions.regenerateEveryFrame;
            mpSSPM = std::make_shared<SSPM>(settings);
            mpPipeline->addPass(mpSSPM, context);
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
        if (mpSSPM || mpRTPM)
        {
            mpDenoise = std::make_shared<DenoiseAndShade>(bool(mpRTPM));
            mpDenoise->setEnabled(mOptions.denoise);
            mpPipeline->addPass(mpDenoise, context);
        }
    }
    mpResources->clearAll(context); // Includes channels newly requested while initializing passes.
    if (mpScene) mpPipeline->setScene(mpScene);
    mpResources->invalidateHistory();
    mReport["stage"] = mpAdaptiveSSPM ? "SSPM optimization" : (mOptions.renderer == "preview" ? "P0-P2" : "P3-P6");
    mReport["renderer"] = mOptions.renderer;
    mReport["photonAlgorithmsMigrated"] = bool(mpSSPM || mpRTPM || mpAdaptiveSSPM);
    mReport["samplingMode"] = mOptions.samplingMode;
    mReport["denoise"] = mpAdaptiveSSPM ? false : mOptions.denoise;
    mReport["seed"] = mOptions.seed;
    mReport["photonCount"] = mOptions.photonCount;
}

void HRenderApp::loadScene(const std::filesystem::path& path)
{
    // Scene creation is transactional: retain the last working scene if loading fails.
    auto scene = Scene::create(getDevice(), path);
    auto camera = scene->getCamera();
    camera->setAspectRatio(float(getTargetFbo()->getWidth()) / getTargetFbo()->getHeight());
    camera->setIsAnimated(false);
    if (mOptions.renderer != "preview") camera->setFocalLength(18.f);
    if (mOptions.cameraOffsetX != 0.f)
    {
        camera->setPosition(camera->getPosition() + float3(mOptions.cameraOffsetX, 0, 0));
        camera->setTarget(camera->getTarget() + float3(mOptions.cameraOffsetX, 0, 0));
    }
    scene->setCameraController(Scene::CameraControllerType::FirstPerson);
    scene->setCameraSpeed(std::max(0.1f, scene->getSceneBounds().radius() * 0.25f));
    ProgramDesc desc;
    desc.addShaderModules(scene->getShaderModules());
    desc.addShaderLibrary("HRender/Shaders/DesktopPreview.3d.slang").vsEntry("vsMain").psEntry("psMain");
    desc.addTypeConformances(scene->getTypeConformances());
    auto preview = RasterPass::create(getDevice(), desc, scene->getSceneDefines());
    mpScene = scene;
    mpPreview = preview;
    mpPipeline->setScene(scene);
    mLoadedScene = path;
    mReport["scene"] = path.generic_string();
    mReport["materialCount"] = scene->getMaterialCount();
    mReport["sceneLoads"] = mReport["sceneLoads"].get<uint32_t>() + 1;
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
    if (mpScene && mOptions.cameraStepX != 0.f && mRenderedFrames > 0)
    {
        auto camera = mpScene->getCamera();
        camera->setPosition(camera->getPosition() + float3(mOptions.cameraStepX, 0, 0));
        camera->setTarget(camera->getTarget() + float3(mOptions.cameraStepX, 0, 0));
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
        const auto updates = mpScene->update(context, getGlobalClock().getTime());
        require(!is_set(updates, IScene::UpdateFlags::GeometryChanged), "static preview geometry changed");
        const auto historyChanges = IScene::UpdateFlags::MaterialsChanged | IScene::UpdateFlags::EmissiveMaterialsChanged |
            IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightIntensityChanged | IScene::UpdateFlags::LightPropertiesChanged |
            IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::LightCollectionChanged | IScene::UpdateFlags::RenderSettingsChanged |
            IScene::UpdateFlags::GeometryMoved | IScene::UpdateFlags::MeshesChanged |
            IScene::UpdateFlags::CameraSwitched | IScene::UpdateFlags::RecompileNeeded;
        if (is_set(updates, historyChanges)) mpResources->invalidateHistory();
        mpPipeline->execute(context, mRenderedFrames);
        if (mOptions.renderer != "preview")
        {
            const std::string channel = mOptions.renderer == "vbuffer" && mOptions.display == "finalOutput" ?
                "gDiffuseRadianceHitDist" : mOptions.display;
            auto texture = mpResources->getTexture(channel);
            require(bool(texture), "selected display channel exists: " + channel);
            if (getFormatType(texture->getFormat()) != FormatType::Uint)
                context->blit(texture->getSRV(), frameTarget->getColorTexture(0)->getRTV());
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
    }
    ++mRenderedFrames;
    if (!mOptions.captureDirectory.empty() && std::find(mOptions.captureFrames.begin(), mOptions.captureFrames.end(), mRenderedFrames) != mOptions.captureFrames.end())
        saveEvidence(frameTarget, true);
    if (mOptions.frames && mRenderedFrames >= mOptions.frames)
    {
        mCompleted = true;
        saveEvidence(frameTarget);
        shutdown();
    }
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

void HRenderApp::saveEvidence(const ref<Fbo>& target, bool snapshot)
{
    const auto captureDirectory = snapshot ? mOptions.captureDirectory / ("frame-" + std::to_string(mRenderedFrames)) : mOptions.captureDirectory;
    const auto reportPath = snapshot ? captureDirectory / "result.json" : mOptions.report;
    auto context = getDevice()->getRenderContext();
    mReport["samplingMode"] = mpVBuffer ? mpVBuffer->getSamplingMode() : mOptions.samplingMode;
    mReport["photonCount"] = mOptions.photonCount;
    mReport["denoise"] = mpAdaptiveSSPM ? false : (mpDenoise ? mpDenoise->isEnabled() : mOptions.denoise);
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
        mReport["photonCount"] = settings.photonCount;
        mReport["enableGlobal"] = settings.enableGlobal;
        mReport["enableCaustic"] = settings.enableCaustic;
        mpSSPM->readbackStats(context);
        const auto& s = mpSSPM->getStats();
        mReport["sspm"] = {{"generatedFrames", s.generatedFrames}, {"frameSinceReset", s.frameSinceReset},
            {"dispatchedPhotons", s.dispatchedPhotons}, {"allocatedPhotons", s.allocatedPhotons},
            {"analyticPhotons", s.analyticPhotons}, {"emissivePhotons", s.emissivePhotons},
            {"launchedPhotons", s.launchedPhotons}, {"eligiblePhotons", s.eligiblePhotons},
            {"causticHits", s.causticHits}, {"globalHits", s.globalHits}, {"screenDeposits", s.screenDeposits},
            {"invalidProjection", s.invalidProjection}, {"invalidSample", s.invalidSample}, {"depthRejected", s.depthRejected}};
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
        {"displayFps", averageSeconds > 0. ? 1. / averageSeconds : 0.}, {"displayFrameMs", averageSeconds * 1000.},
        {"fpsOverlay", true}, {"cameraStepX", mOptions.cameraStepX}};
    if (!captureDirectory.empty())
    {
        std::filesystem::create_directories(captureDirectory);
        target->getColorTexture(0)->captureToFile(0, 0, captureDirectory / "desktop-preview.png", Bitmap::FileFormat::PngFile,
                                                Bitmap::ExportFlags::None, false);
        if (mOptions.renderer != "preview")
        {
            nlohmann::ordered_json captures = nlohmann::ordered_json::array();
            std::vector<const char*> names = {"gDiffuseDepth", "gPosW", "gPathInfo", "gNormalWRoughnessMaterialID", "gLinDepth", "gMVec",
                "gDiffuseRadianceHitDist", "gThp", "gPhotonRadiance", "gPhotonRadianceFinal", "gPhotonImage",
                "gSpecularRadianceHitDist", "filteredDiffuseRadianceHitDist", "filteredSpecularRadianceHitDist", "finalOutput"};
            if (mpAdaptiveSSPM)
            {
                for (const char* name : {"gEmissive", "sspmReceiverPosition", "sspmReceiverNormalArea", "sspmReceiverSurface",
                    "sspmTerminalSurface", "sspmTerminalNormal", "sspmCausticFlux", "sspmGlobalFlux", "sspmIrradiance"})
                    names.push_back(name);
            }
            for (const char* name : names)
            {
                auto texture = mpResources->getTexture(name);
                if (!texture) continue;
                if (getFormatType(texture->getFormat()) != FormatType::Uint)
                    texture->captureToFile(0, 0, captureDirectory / (std::string(name) + ".exr"), Bitmap::FileFormat::ExrFile,
                        Bitmap::ExportFlags::None, false);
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
        mReport["camera"] = {{"position", {p.x, p.y, p.z}}, {"focalLength", camera->getFocalLength()}};
        if (mpAdaptiveSSPM)
        {
            auto rows = nlohmann::ordered_json::array();
            const auto& matrix = mpResources->getFrameState().viewProjection;
            for (uint32_t row = 0; row < 4; ++row)
                rows.push_back({matrix[row][0], matrix[row][1], matrix[row][2], matrix[row][3]});
            mReport["camera"]["viewProjectionIndexedRows"] = rows;
            mReport["camera"]["matrixLayout"] = "Falcor math::matrix rows; clip=mul(viewProjection,float4(world,1))";
        }
    }
    mReport["frames"] = mRenderedFrames;
    mReport["lifecycleCompleted"] = mOptions.exerciseLifecycle && mRenderedFrames >= 5;
    mReport["width"] = target->getWidth();
    mReport["height"] = target->getHeight();
    mReport["success"] = mCompleted || snapshot;
    mReport["snapshot"] = snapshot;
    if (!reportPath.empty())
    {
        if (!reportPath.parent_path().empty()) std::filesystem::create_directories(reportPath.parent_path());
        std::ofstream file(reportPath);
        require(bool(file), "open validation report");
        file << mReport.dump(2) << '\n';
    }
    logInfo("HRenderNew {} completed {} frame(s); scene={}, selfTest={}", mOptions.renderer, mRenderedFrames, !mOptions.clearOnly, mOptions.selfTest);
}

void HRenderApp::onGuiRender(Gui* gui)
{
    Gui::Window window(gui, "HRenderNew", {390, 460}, {10, 10});
    const double seconds = getFrameRate().getFrameCount() ? getFrameRate().getAverageFrameTime() : 0.;
    window.text(seconds > 0. && std::isfinite(seconds) ? fmt::format("FPS: {:.1f} | Frame: {:.2f} ms", 1. / seconds, seconds * 1000.) : "FPS: warming up");
    if (mOptions.profileGpu) window.text("GPU benchmark enabled (synchronized)");
    uint32_t renderer = mOptions.renderer == "preview" ? 0 : (mOptions.renderer == "vbuffer" ? 1 : (mOptions.renderer == "sspm" ? 2 : (mOptions.renderer == "rtpm" ? 3 : 4)));
    const Gui::DropdownList renderers = {{0, "Material preview"}, {1, "VBuffer photon surface"}, {2, "SSPM legacy / comparison"}, {3, "RTPM"}, {4, "SSPM adaptive / no NRD"}};
    if (window.dropdown("Renderer", renderers, renderer))
    {
        if (renderer == 2 && mpAdaptiveSSPM) mOptions.samplingMode = 1;
        mOptions.renderer = renderer == 0 ? "preview" : (renderer == 1 ? "vbuffer" : (renderer == 2 ? "sspm" : (renderer == 3 ? "rtpm" : "sspm-adaptive")));
        configurePipeline(getDevice()->getRenderContext());
    }
    if (mpDenoise && window.checkbox("NRD", mOptions.denoise)) mpDenoise->setEnabled(mOptions.denoise);
    if (mpSSPM) mpSSPM->renderUI(window);
    if (mpAdaptiveSSPM) { window.text("Native sampling; surface reconstruction; NRD disabled"); mpAdaptiveSSPM->renderUI(window); }
    if (mpVBuffer)
    {
        const Gui::DropdownList modes = {{0, "Falcor 9 native"}, {1, "HRender legacy importance"}, {2, "Straight-through reference"}};
        if (!mpAdaptiveSSPM && window.dropdown("Sampling", modes, mOptions.samplingMode)) configurePipeline(getDevice()->getRenderContext());
        Gui::DropdownList channels;
        for (uint32_t i = 0; i < mpResources->getTextureCount(); ++i)
        {
            auto texture = mpResources->getTexture(i);
            if (texture && getFormatType(texture->getFormat()) != FormatType::Uint) channels.push_back({i, mpResources->getTextureName(i)});
        }
        uint32_t selected = uint32_t(mpResources->getTextureIndex(mOptions.display));
        if (window.dropdown("Display", channels, selected)) mOptions.display = mpResources->getTextureName(selected);
    }
    if (window.button("Load scene"))
    {
        std::filesystem::path path;
        if (openFileDialog(Scene::getFileExtensionFilters(), path)) loadScene(path);
    }
    if (mpScene) mpScene->renderUI(window);
}
bool HRenderApp::onKeyEvent(const KeyboardEvent& event) { return mpScene && mpScene->onKeyEvent(event); }
bool HRenderApp::onMouseEvent(const MouseEvent& event) { return mpScene && mpScene->onMouseEvent(event); }
void HRenderApp::onShutdown() { if (!mCompleted && !mOptions.report.empty()) saveEvidence(getTargetFbo()); }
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
    args::Flag asProbe(parser, "", "Run the independent photon acceleration-structure GPU probe.", {"as-probe"});
    args::Flag bilateral(parser, "", "Enable the optional SSPM diagnostic bilateral filter.", {"bilateral"});
    args::Flag causticOnly(parser, "", "Collect only caustic photons.", {"caustic-only"});
    args::Flag globalOnly(parser, "", "Collect only global photons.", {"global-only"});
    args::Flag profileGpu(parser, "", "Record synchronized per-pass GPU timestamps for benchmarks.", {"profile-gpu"});
    args::Flag regenerate(parser, "", "Generate a new photon batch every frame.", {"regenerate-every-frame"});
    args::ValueFlag<uint32_t> warmup(parser, "frames", "Warmup frames excluded by benchmark analysis.", {"benchmark-warmup"}, 8);
    args::ValueFlag<uint32_t> kernelMin(parser, "radius", "Adaptive minimum screen radius.", {"kernel-min-radius"}, 1);
    args::ValueFlag<uint32_t> kernelMax(parser, "radius", "Adaptive maximum screen radius, at most 7.", {"kernel-max-radius"}, 7);
    args::ValueFlag<uint32_t> kernelTarget(parser, "count", "Target photons per adaptive class footprint.", {"kernel-target-photons"}, 24);
    args::ValueFlag<float> normalThreshold(parser, "cosine", "Adaptive neighbor normal cosine threshold.", {"kernel-normal-threshold"}, .9f);
    args::ValueFlag<float> planeTolerance(parser, "factor", "Adaptive plane tolerance relative to pixel footprint.", {"kernel-plane-tolerance"}, .25f);
    args::ValueFlag<float> cameraStep(parser, "distance", "Translate camera and target along x each frame.", {"camera-step-x"}, 0.f);
    args::ValueFlag<std::string> renderer(parser, "name", "preview, vbuffer, sspm, sspm-adaptive or rtpm.", {"renderer"}, "preview");
    args::ValueFlag<std::string> display(parser, "channel", "Displayed resource name.", {"display"}, "finalOutput");
    args::ValueFlag<uint32_t> samplingMode(parser, "mode", "0 native, 1 legacy importance, 2 reference.", {"sampling-mode"}, 1);
    args::ValueFlag<uint32_t> photonCount(parser, "count", "Emitted photon budget.", {"photon-count"}, 3000000);
    args::ValueFlag<uint32_t> seed(parser, "seed", "Reproducible photon seed.", {"seed"}, 1337);
    args::ValueFlag<uint32_t> causticCapacity(parser, "count", "RTPM capacity, zero grows automatically.", {"caustic-capacity"}, 0);
    args::ValueFlag<uint32_t> globalCapacity(parser, "count", "RTPM capacity, zero grows automatically.", {"global-capacity"}, 0);
    args::ValueFlag<uint32_t> moveAtFrame(parser, "frame", "Translate camera +0.02 x before this one-based frame.", {"move-at-frame"}, 0);
    args::ValueFlag<float> cameraOffsetX(parser, "offset", "Initial camera and target translation along x.", {"camera-offset-x"}, 0.f);
    args::ValueFlag<std::string> captureFrames(parser, "frames", "Comma-separated frame snapshots.", {"capture-frames"});
    args::ValueFlag<std::string> scene(parser, "path", "Scene path.", {"scene"});
    args::ValueFlag<std::string> report(parser, "path", "Write JSON validation evidence.", {"report"});
    args::ValueFlag<std::string> capture(parser, "path", "Capture the last frame.", {"capture-dir"});
    args::ValueFlag<uint32_t> frames(parser, "count", "Stop after this number of frames.", {"frames"});
    args::ValueFlag<uint32_t> width(parser, "pixels", "Frame width.", {"width"}, 960);
    args::ValueFlag<uint32_t> height(parser, "pixels", "Frame height.", {"height"}, 540);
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
    options.display = args::get(display);
    options.samplingMode = args::get(samplingMode);
    options.photonCount = args::get(photonCount);
    options.seed = args::get(seed);
    options.causticCapacity = args::get(causticCapacity);
    options.globalCapacity = args::get(globalCapacity);
    options.moveAtFrame = args::get(moveAtFrame);
    options.cameraOffsetX = args::get(cameraOffsetX);
    options.bilateral = bool(bilateral);
    options.profileGpu = bool(profileGpu);
    options.regenerateEveryFrame = bool(regenerate);
    options.benchmarkWarmup = args::get(warmup);
    options.kernelMinRadius = args::get(kernelMin);
    options.kernelMaxRadius = args::get(kernelMax);
    options.kernelTargetPhotons = args::get(kernelTarget);
    options.kernelNormalThreshold = args::get(normalThreshold);
    options.kernelPlaneTolerance = args::get(planeTolerance);
    options.cameraStepX = args::get(cameraStep);
    if (options.renderer == "sspm-adaptive") options.samplingMode = 0;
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
    options.denoise = !noNrd;
    options.asProbe = bool(asProbe);
    if (!std::isfinite(options.cameraOffsetX) || !std::isfinite(options.cameraStepX)) FALCOR_THROW("Camera offset/step must be finite.");
    options.enableGlobal = !causticOnly;
    options.enableCaustic = !globalOnly;
    if (options.renderer != "preview" && options.renderer != "vbuffer" && options.renderer != "sspm" && options.renderer != "sspm-adaptive" && options.renderer != "rtpm")
        FALCOR_THROW("Unknown renderer '{}'.", options.renderer);
    if (options.samplingMode > 2 || !options.photonCount || (causticOnly && globalOnly))
        FALCOR_THROW("Invalid sampling mode, photon count or mutually exclusive photon selection.");
    options.frames = frames ? args::get(frames) : (config.headless ? 8 : 0);
    if (scene) options.scene = args::get(scene);
    if (report) options.report = std::filesystem::absolute(args::get(report));
    if (capture) options.captureDirectory = std::filesystem::absolute(args::get(capture));
    if (!config.windowDesc.width || !config.windowDesc.height || (config.headless && !options.frames))
        FALCOR_THROW("Positive frame dimensions and a bounded headless frame count are required.");
    if (options.exerciseLifecycle && (!config.headless || options.frames < 5))
        FALCOR_THROW("Lifecycle validation requires --headless and --frames of at least 5.");
    hrender::HRenderApp app(config, options);
    return app.run();
}
int main(int argc, char** argv) { return catchAndReportAllExceptions([&] { return runMain(argc, argv); }); }
