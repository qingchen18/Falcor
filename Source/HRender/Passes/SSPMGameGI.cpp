#include "SSPMGameGI.h"
#include "Scene/Lights/LightCollection.h"
#include "Scene/Scene.h"
#include <algorithm>
#include <cmath>

using namespace Falcor;

namespace hrender
{
namespace
{
constexpr char kPrimaryShader[]  = "HRender/Shaders/SSPMGameGI/PrimaryAndDirect.cs.slang";
constexpr char kPhotonShader[]   = "HRender/Shaders/SSPMGameGI/GuidedPhotonTrace.cs.slang";
constexpr char kPyramidShader[]  = "HRender/Shaders/SSPMGameGI/ScreenPyramidResolve.cs.slang";
constexpr char kTemporalShader[] = "HRender/Shaders/SSPMGameGI/DualSpeedTemporal.cs.slang";

constexpr uint32_t kDisoccSlots = 262144u;
constexpr uint32_t kGuideBins   = 1024u;
constexpr uint32_t kMaxGroups   = 32u;
} // namespace

SSPMGameGI::SSPMGameGI(const Settings& settings)
    : RenderPass("SSPMGameGI"), mSettings(settings)
{
}

void SSPMGameGI::setSettings(const Settings& settings)
{
    if (mSettings.singleFrameMode != settings.singleFrameMode)
        mHistoryValid = false;
    mSettings = settings;
    refresh();
}

bool SSPMGameGI::initialize(RenderContext* context, const ResourceManager::SharedPtr& resources)
{
    if (!RenderPass::initialize(context, resources)) return false;

    auto device = resources->getDevice();
#if FALCOR_NVAPI_AVAILABLE
    mNativeAtomic = device->getType() == Device::Type::D3D12 &&
                    device->getInfo().adapterName.find("NVIDIA") != std::string::npos;
#endif

    resources->requestTextureResource("finalOutput", ResourceFormat::RGBA32Float);
    resources->initializeResources();

    Sampler::Desc sDesc;
    sDesc.setFilterMode(TextureFilteringMode::Linear, TextureFilteringMode::Linear, TextureFilteringMode::Point);
    sDesc.setAddressingMode(TextureAddressingMode::Clamp, TextureAddressingMode::Clamp, TextureAddressingMode::Clamp);
    mpLinearSampler = device->createSampler(sDesc);

    for (auto& t : mTimers) t = GpuTimer::create(device);

    // Fixed-size buffers independent of screen resolution
    mpVisibleBounds    = resources->createStructuredBuffer(sizeof(uint32_t), 32u);
    mpActiveCasterMask = resources->createStructuredBuffer(sizeof(uint32_t), 128u);
    mpDisoccKeys       = resources->createStructuredBuffer(sizeof(uint2), kDisoccSlots);
    mpDisoccFlux       = resources->createBuffer(kDisoccSlots * 12u);

    mpEmitterBounds    = resources->createStructuredBuffer(sizeof(float4), 2u);
    mpGuideHist        = resources->createStructuredBuffer(sizeof(uint32_t), kMaxGroups * kGuideBins);
    mpGuideCdf         = resources->createStructuredBuffer(sizeof(float), kMaxGroups * (kGuideBins + 2u));

    mpCausticArgs         = resources->createBuffer(16u);
    mpCausticIndirectArgs = resources->createBuffer(32u,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess | ResourceBindFlags::IndirectArg);

    allocateScreenResources();
    return true;
}

void SSPMGameGI::setScene(const ref<Scene>& scene)
{
    RenderPass::setScene(scene);
    mpEnvMapSampler.reset();
    mpEmissiveSampler.reset();
    mProgramsDirty = true;
    mLightingDirty = true;
    mHistoryValid = false;
    mFrameIndex = 0;

    if (mpScene)
    {
        const auto bounds = mpScene->getSceneBounds();
        mSceneCenter = bounds.center();
        const auto ext = bounds.extent();
        mSceneRadius = std::max(0.5f, 0.5f * length(ext));
    }
    allocateScreenResources();
}

void SSPMGameGI::resize(uint32_t width, uint32_t height)
{
    RenderPass::resize(width, height);
    mHistoryValid = false;
    allocateScreenResources();
}

void SSPMGameGI::refresh()
{
    RenderPass::refresh();
}

void SSPMGameGI::notifySceneUpdates(RenderContext* context, IScene::UpdateFlags updates)
{
    if (updates == IScene::UpdateFlags::None) return;
    if (is_set(updates, IScene::UpdateFlags::RecompileNeeded | IScene::UpdateFlags::GeometryChanged | IScene::UpdateFlags::MaterialsChanged))
        mProgramsDirty = true;
    const auto lightFlags = IScene::UpdateFlags::LightsMoved | IScene::UpdateFlags::LightIntensityChanged |
                            IScene::UpdateFlags::LightPropertiesChanged | IScene::UpdateFlags::LightCollectionChanged |
                            IScene::UpdateFlags::LightCountChanged | IScene::UpdateFlags::EmissiveMaterialsChanged |
                            IScene::UpdateFlags::EnvMapChanged | IScene::UpdateFlags::RenderSettingsChanged;
    if (is_set(updates, lightFlags))
        mLightingDirty = true;
    if (is_set(updates, IScene::UpdateFlags::CameraSwitched))
        mHistoryValid = false;
}

void SSPMGameGI::allocateScreenResources()
{
    if (!mpResources) return;
    const uint2 dim = mpResources->getScreenSize();
    if (dim.x == 0 || dim.y == 0) return;

    auto device = mpResources->getDevice();

    // Compute 8-level pyramid dimensions & offsets (L0..L7)
    uint32_t pyrRun = 0;
    uint32_t giRun = 0;
    for (uint32_t l = 0; l < 8u; ++l)
    {
        uint2 ld = (l == 0u) ? dim : uint2(std::max(1u, (mPyrDims[l - 1].x + 1u) / 2u),
                                           std::max(1u, (mPyrDims[l - 1].y + 1u) / 2u));
        mPyrDims[l] = ld;
        mPyrOffsets[l] = pyrRun;
        pyrRun += ld.x * ld.y;
        if (l >= 2u)
        {
            mGiOffsets[l - 2u] = giRun;
            giRun += ld.x * ld.y;
        }
    }
    mTotalPyrCells = pyrRun;
    mTotalGiCells = giRun;
    mPilotDim = uint2(std::max(1u, (dim.x + 1u) / 2u), std::max(1u, (dim.y + 1u) / 2u));

    const uint32_t causticCells = mPyrOffsets[7]; // L0..L6
    const uint32_t causticCoarseCells = causticCells - mPyrOffsets[1]; // L1..L6

    auto ensureStructured = [&](ref<Buffer>& buf, uint32_t stride, uint32_t count)
    {
        count = std::max(1u, count);
        if (!buf || buf->getSize() != size_t(stride) * count)
            buf = mpResources->createStructuredBuffer(stride, count);
    };
    auto ensureRaw = [&](ref<Buffer>& buf, size_t bytes)
    {
        bytes = std::max<size_t>(16u, bytes);
        if (!buf || buf->getSize() != bytes)
            buf = mpResources->createBuffer(bytes);
    };

    ensureStructured(mpPyrMeta, sizeof(uint2), mTotalPyrCells);
    ensureStructured(mpPyrArea, sizeof(float), mTotalPyrCells);
    ensureRaw(mpCausticMonoFlux, size_t(causticCells) * 4u);
    ensureRaw(mpCausticRgbFlux, size_t(causticCells) * 12u);
    ensureRaw(mpCausticPilotMoments, size_t(mPilotDim.x) * mPilotDim.y * 16u);
    ensureStructured(mpCausticCoarseIrrad, sizeof(float4), causticCoarseCells);

    ensureRaw(mpGiFluxSH1, size_t(mTotalGiCells) * 24u);
    ensureStructured(mpGiCoarseIrrad, sizeof(float4), mTotalGiCells);
    ensureStructured(mpGiCoarseSH1, sizeof(float4), mTotalGiCells);

    const uint32_t maxBeams = std::max(65536u, mSettings.photonBudget * 2u);
    ensureStructured(mpCausticBeams, 64u, maxBeams);

    const auto texFlags = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
    auto ensureTex = [&](ref<Texture>& tex, uint2 tdim, ResourceFormat fmt)
    {
        if (!tex || tex->getWidth() != tdim.x || tex->getHeight() != tdim.y || tex->getFormat() != fmt)
            tex = device->createTexture2D(tdim.x, tdim.y, fmt, 1, 1, nullptr, texFlags);
    };

    const ResourceFormat hitFmt = mpScene ? mpScene->getHitInfo().getFormat() : ResourceFormat::RGBA32Uint;
    ensureTex(mpCausticPilotSmooth, mPilotDim, ResourceFormat::RGBA32Float);

    ensureTex(mpTermHit, dim, hitFmt);
    ensureTex(mpTermPosW, dim, ResourceFormat::RGBA32Float);
    ensureTex(mpTermViewDir, dim, ResourceFormat::RGBA32Float);
    ensureTex(mpTermNormRough, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpTermGeoNormArea, dim, ResourceFormat::RGBA32Float);
    ensureTex(mpTermDiffAlbedo, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpTermSpecAlbedo, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpTermThp, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpTermEmissive, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpMVec, dim, ResourceFormat::RG16Float);

    ensureTex(mpReflHit, dim, hitFmt);
    ensureTex(mpReflPosW, dim, ResourceFormat::RGBA32Float);
    ensureTex(mpReflViewDir, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpReflGeoNorm, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpReflThp, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpReflAlbedo, dim, ResourceFormat::RGBA8Unorm);

    ensureTex(mpDirectOut, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpReflDirectOut, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpIndirectDiffOut, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpIndirectSpecOut, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpCausticIrradOut, dim, ResourceFormat::RGBA16Float);
    ensureTex(mpReflIndirectCausticOut, dim, ResourceFormat::RGBA16Float);

    for (uint32_t i = 0; i < 2u; ++i)
    {
        ensureTex(mpHistPosW[i], dim, ResourceFormat::RGBA32Float);
        ensureTex(mpHistGeoNorm[i], dim, ResourceFormat::RGBA16Float);
        ensureTex(mpHistDirect[i], dim, ResourceFormat::RGBA16Float);
        ensureTex(mpHistIndirectDiff[i], dim, ResourceFormat::RGBA16Float);
        ensureTex(mpHistIndirectSpec[i], dim, ResourceFormat::RGBA16Float);
        ensureTex(mpHistCaustic[i], dim, ResourceFormat::RGBA16Float);
    }
}

void SSPMGameGI::updateLighting(RenderContext* context)
{
    if (!mpScene) return;
    auto device = mpResources->getDevice();

    const bool prevHasEnv = (mpEnvMapSampler != nullptr);
    const bool prevHasEmi = (mpEmissiveSampler != nullptr);

    // 1. Environment map
    if (mpScene->useEnvLight() && mpScene->getEnvMap())
    {
        if (!mpEnvMapSampler || mpEnvMapSampler->getEnvMap() != mpScene->getEnvMap())
            mpEnvMapSampler = std::make_unique<EnvMapSampler>(device, mpScene->getEnvMap());
    }
    else
    {
        mpEnvMapSampler.reset();
    }

    // 2. Emissive triangle power sampler
    double totalEmissiveFlux = 0.0;
    if (mpScene->getRenderSettings().useEmissiveLights)
    {
        auto lightCol = mpScene->getILightCollection(context);
        lightCol->update(context);
        if (mpScene->useEmissiveLights() && lightCol->getActiveLightCount(context) > 0)
        {
            if (!mpEmissiveSampler)
                mpEmissiveSampler = std::make_unique<EmissivePowerSampler>(context, lightCol);
            mpEmissiveSampler->update(context, lightCol);

            auto concreteCol = mpScene->getLightCollection(context);
            for (const auto& tri : concreteCol->getMeshLightTriangles(context))
                if (tri.flux > 0.f && std::isfinite(tri.flux))
                    totalEmissiveFlux += tri.flux;
        }
        else
        {
            mpEmissiveSampler.reset();
        }
    }
    else
    {
        mpEmissiveSampler.reset();
    }

    if ((mpEnvMapSampler != nullptr) != prevHasEnv || (mpEmissiveSampler != nullptr) != prevHasEmi)
        mProgramsDirty = true;

    // 3. Analytic lights (Point, Spot, Directional, Area)
    mLocalAnalyticIds.clear();
    mDirAnalyticIds.clear();
    mAllAnalyticIds.clear();
    std::vector<double> analyticWeights;
    double totalAnalyticWeight = 0.0;

    if (mpScene->useAnalyticLights())
    {
        const uint32_t lightCount = mpScene->getLightCount();
        for (uint32_t i = 0; i < lightCount; ++i)
        {
            const auto& pLight = mpScene->getLight(i);
            if (!pLight || !pLight->isActive()) continue;
            const auto& ld = pLight->getData();
            const float maxInt = std::max({ld.intensity.x, ld.intensity.y, ld.intensity.z});
            if (maxInt <= 0.f) continue;

            double w = 0.0;
            if (pLight->getType() == LightType::Directional)
            {
                mDirAnalyticIds.push_back(i);
                // Effective power over a representative visible receiver disk
                double effR = std::min<double>(mSceneRadius, 12.0);
                w = double(maxInt) * 3.14159265 * effR * effR;
            }
            else
            {
                mLocalAnalyticIds.push_back(i);
                w = std::max<double>(pLight->getPower(), double(maxInt) * 4.0);
            }
            mAllAnalyticIds.push_back(i);
            analyticWeights.push_back(w);
            totalAnalyticWeight += w;
        }
    }

    mAllAnalyticPowerCdf.assign(mAllAnalyticIds.size() + 1u, 0.f);
    if (!mAllAnalyticIds.empty() && totalAnalyticWeight > 0.0)
    {
        double acc = 0.0;
        for (size_t i = 0; i < analyticWeights.size(); ++i)
        {
            acc += analyticWeights[i] / totalAnalyticWeight;
            mAllAnalyticPowerCdf[i + 1u] = float(acc);
        }
        mAllAnalyticPowerCdf.back() = 1.f;
    }

    auto uploadUintVec = [&](ref<Buffer>& buf, const std::vector<uint32_t>& vec)
    {
        std::vector<uint32_t> safe = vec.empty() ? std::vector<uint32_t>{0u} : vec;
        buf = mpResources->createStructuredBuffer(sizeof(uint32_t), uint32_t(safe.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, safe.data());
    };
    uploadUintVec(mpLocalAnalyticIdsBuf, mLocalAnalyticIds);
    uploadUintVec(mpDirAnalyticIdsBuf, mDirAnalyticIds);
    uploadUintVec(mpAllAnalyticIdsBuf, mAllAnalyticIds);

    mpAllAnalyticCdfBuf = mpResources->createStructuredBuffer(sizeof(float), uint32_t(mAllAnalyticPowerCdf.size()),
        ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, mAllAnalyticPowerCdf.data());

    // 4. Balanced source-class probabilities with defensive minimum share so indoor + outdoor lights coexist cleanly
    const bool hasAna = !mAllAnalyticIds.empty();
    const bool hasEmi = (mpEmissiveSampler != nullptr && totalEmissiveFlux > 0.0);
    const bool hasEnv = (mpEnvMapSampler != nullptr);

    double wAna = hasAna ? std::sqrt(std::max(1.0, totalAnalyticWeight)) : 0.0;
    double wEmi = hasEmi ? std::sqrt(std::max(1.0, totalEmissiveFlux)) : 0.0;
    double wEnv = 0.0;
    if (hasEnv)
    {
        double envI = mpScene->getEnvMap()->getIntensity();
        double effR = std::min<double>(mSceneRadius, 12.0);
        wEnv = std::sqrt(std::max(1.0, envI * 3.14159265 * effR * effR));
    }

    double wSum = wAna + wEmi + wEnv;
    if (wSum > 0.0)
    {
        mProbAnalytic = float(wAna / wSum);
        mProbEmissive = float(wEmi / wSum);
        mProbEnv      = float(wEnv / wSum);

        // Enforce 20% defensive floor per active class when multiple classes exist
        uint32_t activeClasses = uint32_t(hasAna) + uint32_t(hasEmi) + uint32_t(hasEnv);
        if (activeClasses >= 2u)
        {
            if (hasAna) mProbAnalytic = std::max(mProbAnalytic, 0.20f);
            if (hasEmi) mProbEmissive = std::max(mProbEmissive, 0.20f);
            if (hasEnv) mProbEnv      = std::max(mProbEnv, 0.20f);
            float renorm = mProbAnalytic + mProbEmissive + mProbEnv;
            mProbAnalytic /= renorm;
            mProbEmissive /= renorm;
            mProbEnv      /= renorm;
        }
    }
    else
    {
        mProbAnalytic = mProbEmissive = mProbEnv = 0.f;
    }

    // Auto-select physical indirect world radius proportional to scene scale unless overridden
    if (mSettings.indirectWorldRadius > 0.f)
        mEffectiveIndirectRadius = mSettings.indirectWorldRadius;
    else
        mEffectiveIndirectRadius = std::clamp(mSceneRadius * 0.035f, 0.09f, 0.55f);

    mLightingDirty = false;
}

void SSPMGameGI::createPrograms()
{
    if (!mpScene || !mpResources) return;
    auto device = mpResources->getDevice();

    DefineList sceneDefines;
    sceneDefines.add(mpScene->getSceneDefines());
    sceneDefines.add("GAME_GI_NEED_SCENE", "1");
    sceneDefines.add("USE_ENV_LIGHT", (mpEnvMapSampler != nullptr) ? "1" : "0");
    sceneDefines.add("USE_EMISSIVE_LIGHTS", (mpEmissiveSampler != nullptr) ? "1" : "0");
    sceneDefines.add("USE_ANALYTIC_LIGHTS", mpScene->useAnalyticLights() ? "1" : "0");
    sceneDefines.add("GAME_GI_NATIVE_ATOMIC", "0");
    if (mpEmissiveSampler)
        sceneDefines.add(mpEmissiveSampler->getDefines());

    TypeConformanceList conformances;
    mpScene->getTypeConformances(conformances);

    ProgramDesc sceneBase;
    mpScene->getShaderModules(sceneBase.shaderModules);
    sceneBase.addTypeConformances(conformances);
    sceneBase.setShaderModel(ShaderModel::SM6_6);

    auto makeSceneCS = [&](const char* file, const char* entry, bool nativeAtomic = false)
    {
        ProgramDesc d = sceneBase;
        d.addShaderLibrary(file).csEntry(entry);
        DefineList defs = sceneDefines;
        if (nativeAtomic && mNativeAtomic) defs.add("GAME_GI_NATIVE_ATOMIC", "1");
        return ComputePass::create(device, d, defs);
    };

    auto makePlainCS = [&](const char* file, const char* entry, bool nativeAtomic = false)
    {
        ProgramDesc d;
        d.addShaderLibrary(file).csEntry(entry).setShaderModel(ShaderModel::SM6_6);
        DefineList defs;
        defs.add("GAME_GI_NEED_SCENE", "0");
        defs.add("GAME_GI_NATIVE_ATOMIC", (nativeAtomic && mNativeAtomic) ? "1" : "0");
        return ComputePass::create(device, d, defs);
    };

    // Only the 3 actual raytracing kernels compile & bind gScene! All 16 other dispatches run pure plain compute!
    mpResetPerFrame       = makePlainCS(kPrimaryShader, "csResetPerFrame");
    mpTraceCamera         = makeSceneCS(kPrimaryShader, "csTraceCamera");
    mpRegisterDisoccluded = makePlainCS(kPrimaryShader, "csRegisterDisoccluded");
    mpDirectLightingGTAO  = makeSceneCS(kPrimaryShader, "csDirectLightingGTAO");

    mpClearPyramids       = makePlainCS(kPhotonShader, "csClearPyramids");
    mpBuildPyramidCoarse  = makePlainCS(kPhotonShader, "csBuildPyramidCoarse");
    mpMarkHomogQuads      = makePlainCS(kPhotonShader, "csMarkHomogQuads");
    mpPrepareGuideBounds  = makePlainCS(kPhotonShader, "csPrepareGuideBounds");
    mpBuildGuideCdf       = makePlainCS(kPhotonShader, "csBuildGuideCdf");
    mpTracePhotons        = makeSceneCS(kPhotonShader, "csTracePhotons", true);

    mpPrepareCausticDispatch = makePlainCS(kPyramidShader, "csPrepareCausticDispatch");
    mpCountCausticPilot      = makePlainCS(kPyramidShader, "csCountCausticPilot", true);
    mpSmoothCausticPilot     = makePlainCS(kPyramidShader, "csSmoothCausticPilot");
    mpScatterCausticBeams    = makePlainCS(kPyramidShader, "csScatterCausticBeams", true);
    mpSmoothCausticCoarse    = makePlainCS(kPyramidShader, "csSmoothCausticCoarse");
    mpSmoothGiCoarse         = makePlainCS(kPyramidShader, "csSmoothGiCoarse");
    mpResolveScreenLighting  = makePlainCS(kPyramidShader, "csResolveScreenLighting");

    mpTemporalAccumulate     = makePlainCS(kTemporalShader, "csTemporalAccumulate");
    mpSpatialCleanAndCompose = makePlainCS(kTemporalShader, "csSpatialCleanAndCompose");

    mProgramsDirty = false;
}

void SSPMGameGI::bindFrameCB(const ShaderVar& root) const
{
    auto perFrame = root.findMember("PerFrameCB");
    if (!perFrame.isValid()) return;
    auto cb = perFrame["gFrame"];

    const uint2 dim = mpResources->getScreenSize();
    const auto& camData = mpScene->getCamera()->getData();
    const auto& frameState = mpResources->getFrameState();

    const float camWLen = std::max(1e-6f, length(camData.cameraW));
    const float pxScaleX = (2.f * length(camData.cameraU)) / (camWLen * float(dim.x));
    const float pxScaleY = (2.f * length(camData.cameraV)) / (camWLen * float(dim.y));
    const float pxWorldScale = std::sqrt(0.5f * (pxScaleX * pxScaleX + pxScaleY * pxScaleY));

    cb["screenDim"]           = dim;
    cb["invScreenDim"]        = float2(1.f / float(dim.x), 1.f / float(dim.y));
    cb["viewProj"]            = camData.viewProjMatNoJitter;
    cb["prevViewProj"]        = mHistoryValid ? camData.prevViewProjMatNoJitter : camData.viewProjMatNoJitter;
    cb["viewMat"]             = camData.viewMat;
    cb["cameraPos"]           = camData.posW;
    cb["pixelWorldScale"]     = pxWorldScale;
    cb["cameraU"]             = camData.cameraU;
    cb["nearZ"]               = camData.nearZ;
    cb["cameraV"]             = camData.cameraV;
    cb["farZ"]                = camData.farZ;
    cb["cameraW"]             = camData.cameraW;
    cb["indirectWorldRadius"] = mEffectiveIndirectRadius;

    cb["pyrOffsets0"] = uint4(mPyrOffsets[0], mPyrOffsets[1], mPyrOffsets[2], mPyrOffsets[3]);
    cb["pyrOffsets1"] = uint4(mPyrOffsets[4], mPyrOffsets[5], mPyrOffsets[6], mPyrOffsets[7]);
    cb["giOffsets0"]  = uint4(mGiOffsets[0], mGiOffsets[1], mGiOffsets[2], mGiOffsets[3]);
    cb["giOffsets1"]  = uint2(mGiOffsets[4], mGiOffsets[5]);
    cb["pilotDim"]    = mPilotDim;

    cb["pyrDims01"] = uint4(mPyrDims[0].x, mPyrDims[0].y, mPyrDims[1].x, mPyrDims[1].y);
    cb["pyrDims23"] = uint4(mPyrDims[2].x, mPyrDims[2].y, mPyrDims[3].x, mPyrDims[3].y);
    cb["pyrDims45"] = uint4(mPyrDims[4].x, mPyrDims[4].y, mPyrDims[5].x, mPyrDims[5].y);
    cb["pyrDims67"] = uint4(mPyrDims[6].x, mPyrDims[6].y, mPyrDims[7].x, mPyrDims[7].y);

    cb["totalPyrCells"]   = mTotalPyrCells;
    cb["totalGiCells"]    = mTotalGiCells;
    cb["photonBudget"]    = mSettings.photonBudget;
    cb["pilotBudget"]     = mSettings.pilotBudget;

    cb["frameIndex"]      = mHistoryValid ? mFrameIndex : 0u;
    cb["randomSeed"]      = mSettings.randomSeed;
    cb["maxBounces"]      = mSettings.maxBounces;
    cb["singleFrameMode"] = uint32_t(mSettings.singleFrameMode || !frameState.historyValid);

    cb["causticBeamScale"]     = mSettings.causticBeamScale;
    cb["gtaoStrength"]         = mSettings.gtaoStrength;
    cb["temporalGiAlpha"]      = mSettings.temporalGiAlpha;
    cb["temporalCausticAlpha"] = mSettings.temporalCausticAlpha;

    cb["enableCaustics"]      = uint32_t(mSettings.enableCaustics);
    cb["enableGlobalGI"]      = uint32_t(mSettings.enableGlobalGI);
    cb["risCandidates"]       = mSettings.risCandidates;
    cb["activeAnalyticCount"] = uint32_t(mAllAnalyticIds.size());

    cb["sceneCenter"]       = mSceneCenter;
    cb["sceneRadius"]       = mSceneRadius;
    cb["probAnalytic"]      = mProbAnalytic;
    cb["probEmissive"]      = mProbEmissive;
    cb["probEnv"]           = mProbEnv;
    cb["guidedGroupCount"]  = kMaxGroups;

    if (mpEnvMapSampler && perFrame.hasMember("gEnvMapSampler"))
        mpEnvMapSampler->bindShaderData(perFrame["gEnvMapSampler"]);
    if (mpEmissiveSampler && perFrame.hasMember("gEmissiveSampler"))
        mpEmissiveSampler->bindShaderData(perFrame["gEmissiveSampler"]);
}

void SSPMGameGI::execute(RenderContext* context)
{
    if (!mpScene || !mpResources) return;
    const uint2 dim = mpResources->getScreenSize();
    if (dim.x == 0 || dim.y == 0) return;

    notifySceneUpdates(context, mpScene->getUpdates());
    if (mLightingDirty) updateLighting(context);
    if (mProgramsDirty) createPrograms();

    auto bindSceneRT = [&](const ref<ComputePass>& pass)
    {
        auto root = pass->getRootVar();
        mpScene->bindShaderData(root["gScene"]);
        mpScene->bindShaderDataForRaytracing(context, root["gScene"]);
        bindFrameCB(root);
        return root;
    };
    auto bindPlain = [&](const ref<ComputePass>& pass)
    {
        auto root = pass->getRootVar();
        bindFrameCB(root);
        return root;
    };

    // ========================================================================
    // Stage 1: Reset + Camera Specular Chain + Pyramid Build + Disocclusion Registration
    // ========================================================================
    if (mSettings.profile) mTimers[0]->begin();
    {
        auto r0 = bindPlain(mpResetPerFrame);
        r0["gDisoccKeys"]       = mpDisoccKeys;
        r0["gDisoccFlux"]       = mpDisoccFlux;
        r0["gActiveCasterMask"] = mpActiveCasterMask;
        r0["gVisibleBounds"]    = mpVisibleBounds;
        mpResetPerFrame->execute(context, uint3(kDisoccSlots, 1u, 1u));

        uint32_t maxClear = std::max({mPyrOffsets[7], mTotalGiCells, mPilotDim.x * mPilotDim.y});
        auto rClr = bindPlain(mpClearPyramids);
        rClr["gCausticMonoFlux"]     = mpCausticMonoFlux;
        rClr["gCausticRgbFlux"]      = mpCausticRgbFlux;
        rClr["gGiFluxSH1"]           = mpGiFluxSH1;
        rClr["gCausticPilotMoments"] = mpCausticPilotMoments;
        rClr["gCausticArgs"]         = mpCausticArgs;
        mpClearPyramids->execute(context, uint3(maxClear, 1u, 1u));

        context->uavBarrier(mpDisoccKeys.get());
        context->uavBarrier(mpDisoccFlux.get());
        context->uavBarrier(mpActiveCasterMask.get());
        context->uavBarrier(mpVisibleBounds.get());
        context->uavBarrier(mpCausticArgs.get());

        auto rCam = bindSceneRT(mpTraceCamera);
        rCam["gPyrMeta"]          = mpPyrMeta;
        rCam["gPyrArea"]          = mpPyrArea;
        rCam["gVisibleBounds"]    = mpVisibleBounds;
        rCam["gActiveCasterMask"] = mpActiveCasterMask;
        rCam["gTermHit"]          = mpTermHit;
        rCam["gTermPosW"]         = mpTermPosW;
        rCam["gTermViewDir"]      = mpTermViewDir;
        rCam["gTermNormRough"]    = mpTermNormRough;
        rCam["gTermGeoNormArea"]  = mpTermGeoNormArea;
        rCam["gTermDiffAlbedo"]   = mpTermDiffAlbedo;
        rCam["gTermSpecAlbedo"]   = mpTermSpecAlbedo;
        rCam["gTermThp"]          = mpTermThp;
        rCam["gTermEmissive"]     = mpTermEmissive;
        rCam["gMVec"]             = mpMVec;
        rCam["gReflHit"]          = mpReflHit;
        rCam["gReflPosW"]         = mpReflPosW;
        rCam["gReflViewDir"]      = mpReflViewDir;
        rCam["gReflGeoNorm"]      = mpReflGeoNorm;
        rCam["gReflThp"]          = mpReflThp;
        rCam["gReflAlbedo"]       = mpReflAlbedo;
        mpTraceCamera->execute(context, uint3(dim.x, dim.y, 1u));

        context->uavBarrier(mpPyrMeta.get());
        context->uavBarrier(mpPyrArea.get());
        context->uavBarrier(mpVisibleBounds.get());
        context->uavBarrier(mpActiveCasterMask.get());

        // Build coarse pyramid levels L1..L7
        for (uint32_t l = 1u; l < 8u; ++l)
        {
            auto rCoarse = bindPlain(mpBuildPyramidCoarse);
            rCoarse["TracePassCB"]["gCurrentLevel"] = l;
            rCoarse["gPyrMeta"] = mpPyrMeta;
            rCoarse["gPyrArea"] = mpPyrArea;
            mpBuildPyramidCoarse->execute(context, uint3(mPyrDims[l].x, mPyrDims[l].y, 1u));
            context->uavBarrier(mpPyrMeta.get());
            context->uavBarrier(mpPyrArea.get());
        }
        // Mark homogeneous 2x2 quads on L0..L6
        for (uint32_t l = 0u; l < 7u; ++l)
        {
            auto rHom = bindPlain(mpMarkHomogQuads);
            rHom["TracePassCB"]["gCurrentLevel"] = l;
            rHom["gPyrMeta"] = mpPyrMeta;
            mpMarkHomogQuads->execute(context, uint3(mPyrDims[l].x, mPyrDims[l].y, 1u));
        }
        context->uavBarrier(mpPyrMeta.get());

        // Register disoccluded pixels into Micro-Hash
        auto rDis = bindPlain(mpRegisterDisoccluded);
        rDis["gPyrMeta"]         = mpPyrMeta;
        rDis["gVisibleBounds"]   = mpVisibleBounds;
        rDis["gDisoccKeys"]      = mpDisoccKeys;
        rDis["gTermPosW"]        = mpTermPosW;
        rDis["gTermGeoNormArea"] = mpTermGeoNormArea;
        rDis["gReflPosW"]        = mpReflPosW;
        rDis["gReflViewDir"]     = mpReflViewDir;
        rDis["gReflGeoNorm"]     = mpReflGeoNorm;
        mpRegisterDisoccluded->execute(context, uint3(dim.x, dim.y, 1u));
        context->uavBarrier(mpDisoccKeys.get());
        context->uavBarrier(mpVisibleBounds.get());
    }
    if (mSettings.profile) mTimers[0]->end();

    // ========================================================================
    // Stage 2: Decoupled RIS + MIS Direct Lighting + Screen-Space GTAO
    // ========================================================================
    if (mSettings.profile) mTimers[1]->begin();
    {
        auto rDir = bindSceneRT(mpDirectLightingGTAO);
        rDir["DirectCountsCB"]["gLocalAnalyticCount"] = uint32_t(mLocalAnalyticIds.size());
        rDir["DirectCountsCB"]["gDirAnalyticCount"]   = uint32_t(mDirAnalyticIds.size());
        rDir["gLocalAnalyticIds"] = mpLocalAnalyticIdsBuf;
        rDir["gDirAnalyticIds"]   = mpDirAnalyticIdsBuf;
        rDir["gTermHit"]          = mpTermHit;
        rDir["gTermPosW"]         = mpTermPosW;
        rDir["gTermViewDir"]      = mpTermViewDir;
        rDir["gTermNormRough"]    = mpTermNormRough;
        rDir["gReflHit"]          = mpReflHit;
        rDir["gReflPosW"]         = mpReflPosW;
        rDir["gReflViewDir"]      = mpReflViewDir;
        rDir["gDirectOut"]        = mpDirectOut;
        rDir["gReflDirectOut"]    = mpReflDirectOut;
        mpDirectLightingGTAO->execute(context, uint3(dim.x, dim.y, 1u));
    }
    if (mSettings.profile) mTimers[1]->end();

    // ========================================================================
    // Stage 3: Pilot Guiding + Guided Photon Tracing (Indirect GI SH1 + Caustic Beams)
    // ========================================================================
    if (mSettings.profile) mTimers[2]->begin();
    if ((mSettings.enableGlobalGI || mSettings.enableCaustics) &&
        (mProbAnalytic + mProbEmissive + mProbEnv) > 0.f)
    {
        auto rPrep = bindPlain(mpPrepareGuideBounds);
        rPrep["gVisibleBounds"] = mpVisibleBounds;
        rPrep["gEmitterBounds"] = mpEmitterBounds;
        rPrep["gGuideHist"]     = mpGuideHist;
        mpPrepareGuideBounds->execute(context, uint3(kMaxGroups * kGuideBins, 1u, 1u));
        context->uavBarrier(mpEmitterBounds.get());
        context->uavBarrier(mpGuideHist.get());

        auto bindPhotonVars = [&](uint32_t phase)
        {
            auto rp = bindSceneRT(mpTracePhotons);
            rp["TracePassCB"]["gGuidePhase"]       = phase;
            rp["TracePassCB"]["gCausticCapacity"]  = uint32_t(mpCausticBeams->getElementCount());
            rp["TracePassCB"]["gAllAnalyticCount"] = uint32_t(mAllAnalyticIds.size());
            rp["gAllAnalyticIds"]      = mpAllAnalyticIdsBuf;
            rp["gAllAnalyticPowerCdf"] = mpAllAnalyticCdfBuf;
            rp["gPyrMeta"]             = mpPyrMeta;
            rp["gPyrArea"]             = mpPyrArea;
            rp["gGiFluxSH1"]           = mpGiFluxSH1;
            rp["gCausticBeams"]        = mpCausticBeams;
            rp["gCausticArgs"]         = mpCausticArgs;
            rp["gVisibleBounds"]       = mpVisibleBounds;
            rp["gActiveCasterMask"]    = mpActiveCasterMask;
            rp["gDisoccKeys"]          = mpDisoccKeys;
            rp["gDisoccFlux"]          = mpDisoccFlux;
            rp["gEmitterBounds"]       = mpEmitterBounds;
            rp["gGuideHist"]           = mpGuideHist;
            rp["gGuideCdf"]            = mpGuideCdf;
        };

        // Pilot pass
        if (mSettings.pilotBudget > 0u)
        {
            bindPhotonVars(1u);
            mpTracePhotons->execute(context, uint3(mSettings.pilotBudget, 1u, 1u));
            context->uavBarrier(mpGuideHist.get());
        }

        // Build 2D Guiding CDFs (1 group of 256 threads per guided group)
        auto rCdf = bindPlain(mpBuildGuideCdf);
        rCdf["gGuideHist"] = mpGuideHist;
        rCdf["gGuideCdf"]  = mpGuideCdf;
        mpBuildGuideCdf->execute(context, uint3(kMaxGroups * 256u, 1u, 1u));
        context->uavBarrier(mpGuideCdf.get());

        // Main guided photon pass
        bindPhotonVars(2u);
        mpTracePhotons->execute(context, uint3(mSettings.photonBudget, 1u, 1u));
        context->uavBarrier(mpGiFluxSH1.get());
        context->uavBarrier(mpCausticBeams.get());
        context->uavBarrier(mpCausticArgs.get());
        context->uavBarrier(mpDisoccFlux.get());
    }
    if (mSettings.profile) mTimers[2]->end();

    // ========================================================================
    // Stage 4: SS-LPM Caustic Line-to-Pyramid + SH1 GI Pyramid + Disocclusion Resolve
    // ========================================================================
    if (mSettings.profile) mTimers[3]->begin();
    {
        if (mSettings.enableCaustics)
        {
            auto rPrepC = bindPlain(mpPrepareCausticDispatch);
            rPrepC["gCausticArgs"]         = mpCausticArgs;
            rPrepC["gCausticIndirectArgs"] = mpCausticIndirectArgs;
            mpPrepareCausticDispatch->execute(context, uint3(1u, 1u, 1u));
            context->uavBarrier(mpCausticIndirectArgs.get());

            auto rPilotC = bindPlain(mpCountCausticPilot);
            rPilotC["gCausticArgs"]         = mpCausticArgs;
            rPilotC["gCausticBeams"]        = mpCausticBeams;
            rPilotC["gPyrMeta"]             = mpPyrMeta;
            rPilotC["gCausticPilotMoments"] = mpCausticPilotMoments;
            mpCountCausticPilot->executeIndirect(context, mpCausticIndirectArgs.get(), 16u);
            context->uavBarrier(mpCausticPilotMoments.get());

            auto rSmoothP = bindPlain(mpSmoothCausticPilot);
            rSmoothP["gCausticPilotMoments"]   = mpCausticPilotMoments;
            rSmoothP["gCausticPilotSmoothOut"] = mpCausticPilotSmooth;
            mpSmoothCausticPilot->execute(context, uint3(mPilotDim.x, mPilotDim.y, 1u));
            context->uavBarrier(mpCausticPilotSmooth.get());

            auto rScat = bindPlain(mpScatterCausticBeams);
            rScat["gCausticArgs"]        = mpCausticArgs;
            rScat["gCausticBeams"]       = mpCausticBeams;
            rScat["gPyrMeta"]            = mpPyrMeta;
            rScat["gCausticMonoFlux"]    = mpCausticMonoFlux;
            rScat["gCausticRgbFlux"]     = mpCausticRgbFlux;
            rScat["gCausticPilotSmooth"] = mpCausticPilotSmooth;
            rScat["gLinearSampler"]      = mpLinearSampler;
            mpScatterCausticBeams->executeIndirect(context, mpCausticIndirectArgs.get(), 0u);
            context->uavBarrier(mpCausticMonoFlux.get());
            context->uavBarrier(mpCausticRgbFlux.get());
            context->uavBarrier(mpCausticArgs.get());

            for (uint32_t l = 1u; l < 7u; ++l)
            {
                auto rSmC = bindPlain(mpSmoothCausticCoarse);
                rSmC["ResolveLevelCB"]["gCurrentLevel"] = l;
                rSmC["gPyrMeta"]            = mpPyrMeta;
                rSmC["gPyrArea"]            = mpPyrArea;
                rSmC["gCausticArgs"]        = mpCausticArgs;
                rSmC["gCausticMonoFlux"]    = mpCausticMonoFlux;
                rSmC["gCausticRgbFlux"]     = mpCausticRgbFlux;
                rSmC["gCausticCoarseIrrad"] = mpCausticCoarseIrrad;
                mpSmoothCausticCoarse->execute(context, uint3(mPyrDims[l].x, mPyrDims[l].y, 1u));
            }
            context->uavBarrier(mpCausticCoarseIrrad.get());
        }

        if (mSettings.enableGlobalGI)
        {
            for (uint32_t l = 2u; l < 8u; ++l)
            {
                auto rSmG = bindPlain(mpSmoothGiCoarse);
                rSmG["ResolveLevelCB"]["gCurrentLevel"] = l;
                rSmG["gPyrMeta"]       = mpPyrMeta;
                rSmG["gPyrArea"]       = mpPyrArea;
                rSmG["gGiFluxSH1"]     = mpGiFluxSH1;
                rSmG["gGiCoarseIrrad"] = mpGiCoarseIrrad;
                rSmG["gGiCoarseSH1"]   = mpGiCoarseSH1;
                mpSmoothGiCoarse->execute(context, uint3(mPyrDims[l].x, mPyrDims[l].y, 1u));
            }
            context->uavBarrier(mpGiCoarseIrrad.get());
            context->uavBarrier(mpGiCoarseSH1.get());
        }

        auto rRes = bindPlain(mpResolveScreenLighting);
        rRes["gPyrMeta"]               = mpPyrMeta;
        rRes["gPyrArea"]               = mpPyrArea;
        rRes["gCausticArgs"]           = mpCausticArgs;
        rRes["gCausticMonoFlux"]       = mpCausticMonoFlux;
        rRes["gCausticRgbFlux"]        = mpCausticRgbFlux;
        rRes["gCausticCoarseIrrad"]    = mpCausticCoarseIrrad;
        rRes["gGiCoarseIrrad"]         = mpGiCoarseIrrad;
        rRes["gGiCoarseSH1"]           = mpGiCoarseSH1;
        rRes["gDisoccKeys"]            = mpDisoccKeys;
        rRes["gDisoccFlux"]            = mpDisoccFlux;
        rRes["gTermPosW"]              = mpTermPosW;
        rRes["gTermViewDir"]           = mpTermViewDir;
        rRes["gTermNormRough"]         = mpTermNormRough;
        rRes["gTermGeoNormArea"]       = mpTermGeoNormArea;
        rRes["gTermSpecAlbedo"]        = mpTermSpecAlbedo;
        rRes["gDirectOut"]             = mpDirectOut;
        rRes["gReflPosW"]              = mpReflPosW;
        rRes["gReflViewDir"]           = mpReflViewDir;
        rRes["gReflGeoNorm"]           = mpReflGeoNorm;
        rRes["gIndirectDiffOut"]       = mpIndirectDiffOut;
        rRes["gIndirectSpecOut"]       = mpIndirectSpecOut;
        rRes["gCausticIrradOut"]       = mpCausticIrradOut;
        rRes["gReflIndirectCausticOut"] = mpReflIndirectCausticOut;
        mpResolveScreenLighting->execute(context, uint3(dim.x, dim.y, 1u));
        context->uavBarrier(mpIndirectDiffOut.get());
        context->uavBarrier(mpIndirectSpecOut.get());
        context->uavBarrier(mpCausticIrradOut.get());
        context->uavBarrier(mpReflIndirectCausticOut.get());
    }
    if (mSettings.profile) mTimers[3]->end();

    // ========================================================================
    // Stage 5: Dual-Speed Reactive Temporal Filter + Spatial Clean + Final HDR Compose
    // ========================================================================
    if (mSettings.profile) mTimers[4]->begin();
    {
        const uint32_t prevIdx = mHistPingPong;
        const uint32_t currIdx = 1u - mHistPingPong;

        auto rTemp = bindPlain(mpTemporalAccumulate);
        rTemp["gTermPosW"]             = mpTermPosW;
        rTemp["gTermGeoNormArea"]      = mpTermGeoNormArea;
        rTemp["gTermDiffAlbedo"]       = mpTermDiffAlbedo;
        rTemp["gTermSpecAlbedo"]       = mpTermSpecAlbedo;
        rTemp["gMVec"]                 = mpMVec;
        rTemp["gDirectOut"]            = mpDirectOut;
        rTemp["gIndirectDiffOut"]      = mpIndirectDiffOut;
        rTemp["gIndirectSpecOut"]      = mpIndirectSpecOut;
        rTemp["gCausticIrradOut"]      = mpCausticIrradOut;
        rTemp["gPrevPosW"]             = mpHistPosW[prevIdx];
        rTemp["gPrevGeoNorm"]          = mpHistGeoNorm[prevIdx];
        rTemp["gPrevDirect"]           = mpHistDirect[prevIdx];
        rTemp["gPrevIndirectDiff"]     = mpHistIndirectDiff[prevIdx];
        rTemp["gPrevIndirectSpec"]     = mpHistIndirectSpec[prevIdx];
        rTemp["gPrevCaustic"]          = mpHistCaustic[prevIdx];
        rTemp["gCurrHistPosW"]         = mpHistPosW[currIdx];
        rTemp["gCurrHistGeoNorm"]      = mpHistGeoNorm[currIdx];
        rTemp["gCurrHistDirect"]       = mpHistDirect[currIdx];
        rTemp["gCurrHistIndirectDiff"] = mpHistIndirectDiff[currIdx];
        rTemp["gCurrHistIndirectSpec"] = mpHistIndirectSpec[currIdx];
        rTemp["gCurrHistCaustic"]      = mpHistCaustic[currIdx];
        mpTemporalAccumulate->execute(context, uint3(dim.x, dim.y, 1u));

        context->uavBarrier(mpHistGeoNorm[currIdx].get());
        context->uavBarrier(mpHistDirect[currIdx].get());
        context->uavBarrier(mpHistIndirectDiff[currIdx].get());
        context->uavBarrier(mpHistIndirectSpec[currIdx].get());
        context->uavBarrier(mpHistCaustic[currIdx].get());

        auto finalTex = mpResources->getTexture("finalOutput");
        auto rComp = bindPlain(mpSpatialCleanAndCompose);
        rComp["gTermPosW"]               = mpTermPosW;
        rComp["gTermNormRough"]          = mpTermNormRough;
        rComp["gTermGeoNormArea"]        = mpTermGeoNormArea;
        rComp["gTermDiffAlbedo"]         = mpTermDiffAlbedo;
        rComp["gTermSpecAlbedo"]         = mpTermSpecAlbedo;
        rComp["gTermThp"]                = mpTermThp;
        rComp["gTermEmissive"]           = mpTermEmissive;
        rComp["gReflPosW"]               = mpReflPosW;
        rComp["gReflThp"]                = mpReflThp;
        rComp["gReflAlbedo"]             = mpReflAlbedo;
        rComp["gReflDirectOut"]          = mpReflDirectOut;
        rComp["gReflIndirectCausticOut"] = mpReflIndirectCausticOut;
        rComp["gCurrHistGeoNorm"]        = mpHistGeoNorm[currIdx];
        rComp["gCurrHistDirect"]         = mpHistDirect[currIdx];
        rComp["gCurrHistIndirectDiff"]   = mpHistIndirectDiff[currIdx];
        rComp["gCurrHistIndirectSpec"]   = mpHistIndirectSpec[currIdx];
        rComp["gCurrHistCaustic"]        = mpHistCaustic[currIdx];
        rComp["gFinalOutput"]            = finalTex;
        mpSpatialCleanAndCompose->execute(context, uint3(dim.x, dim.y, 1u));
        context->uavBarrier(finalTex.get());

        mHistPingPong = currIdx;
        mHistoryValid = !mSettings.singleFrameMode;
        ++mFrameIndex;
    }
    if (mSettings.profile)
    {
        mTimers[4]->end();
        for (auto& t : mTimers) t->resolve();
    }
    acknowledgeRefresh();
}

void SSPMGameGI::recordTimings()
{
    if (!mSettings.profile) return;
    double camMs  = mTimers[0]->getElapsedTime();
    double dirMs  = mTimers[1]->getElapsedTime();
    double phoMs  = mTimers[2]->getElapsedTime();
    double pyrMs  = mTimers[3]->getElapsedTime();
    double tmpMs  = mTimers[4]->getElapsedTime();
    mTimings.push_back({
        {"cameraAndPyrInitMs", camMs},
        {"directRisGtaoMs", dirMs},
        {"guidedPhotonTraceMs", phoMs},
        {"screenPyramidResolveMs", pyrMs},
        {"dualSpeedTemporalMs", tmpMs},
        {"totalSubpassesMs", camMs + dirMs + phoMs + pyrMs + tmpMs}
    });
}

nlohmann::ordered_json SSPMGameGI::getResourceStats() const
{
    uint64_t bufBytes = 0;
    for (const auto& b : {
        mpPyrMeta, mpPyrArea, mpVisibleBounds, mpActiveCasterMask, mpDisoccKeys, mpDisoccFlux,
        mpEmitterBounds, mpGuideHist, mpGuideCdf, mpCausticBeams, mpCausticArgs, mpCausticIndirectArgs,
        mpCausticMonoFlux, mpCausticRgbFlux, mpCausticPilotMoments, mpCausticCoarseIrrad,
        mpGiFluxSH1, mpGiCoarseIrrad, mpGiCoarseSH1})
    {
        if (b) bufBytes += b->getSize();
    }
    return {
        {"pureScreenSpace", true},
        {"planarGlobalAtlasBytes", 0},
        {"disocclusionMicroHashSlots", kDisoccSlots},
        {"disocclusionMicroHashBytes", kDisoccSlots * 20u},
        {"giPyramidSH1Bytes", mpGiFluxSH1 ? mpGiFluxSH1->getSize() : 0},
        {"totalBufferMiB", double(bufBytes) / (1024.0 * 1024.0)},
        {"photonBudget", mSettings.photonBudget},
        {"pilotBudget", mSettings.pilotBudget},
        {"singleFrameMode", mSettings.singleFrameMode},
        {"effectiveIndirectWorldRadius", mEffectiveIndirectRadius}
    };
}

void SSPMGameGI::renderUI(Gui::Widgets& widget)
{
    widget.text("Pure Screen-Space Scale-Space Photon Mapping GI");
    bool resetHist = false;
    resetHist |= widget.checkbox("Single-Frame Mode (Disable Temporal Reuse)", mSettings.singleFrameMode);
    widget.var("Photons / Frame", mSettings.photonBudget, 50000u, 3000000u, 25000u);
    widget.var("Pilot Rays / Frame", mSettings.pilotBudget, 0u, 65536u, 4096u);
    widget.var("Direct RIS Candidates (M)", mSettings.risCandidates, 1u, 32u, 1u);
    widget.var("Max Photon Bounces", mSettings.maxBounces, 2u, 16u, 1u);
    widget.var("Indirect World Radius (0=Auto)", mSettings.indirectWorldRadius, 0.f, 2.f, 0.01f);
    widget.var("Caustic Beam Scale", mSettings.causticBeamScale, 0.25f, 3.f, 0.05f);
    widget.var("Screen-Space GTAO Strength", mSettings.gtaoStrength, 0.f, 2.f, 0.05f);
    widget.var("Temporal GI Alpha", mSettings.temporalGiAlpha, 0.02f, 1.f, 0.01f);
    widget.var("Temporal Caustic Alpha", mSettings.temporalCausticAlpha, 0.05f, 1.f, 0.02f);
    widget.checkbox("Enable Multi-Bounce GI", mSettings.enableGlobalGI);
    widget.checkbox("Enable Caustics (SS-LPM)", mSettings.enableCaustics);
    if (resetHist) mHistoryValid = false;
}
} // namespace hrender
