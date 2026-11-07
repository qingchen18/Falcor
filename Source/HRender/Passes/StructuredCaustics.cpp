#include "StructuredCaustics.h"
#include <algorithm>
#include <cmath>
#include <cstring>

using namespace Falcor;
namespace hrender
{
StructuredCaustics::StructuredCaustics(ResourceManager::SharedPtr resources, ref<Scene> scene, uint32_t resolution)
    : mpResources(resources), mpScene(scene), mResolution(resolution)
{
    auto device = resources->getDevice();
    const uint32_t side = resolution * 2u + 1u;
    mpVertices = resources->createStructuredBuffer(48u, side * side);
    mpCells = resources->createStructuredBuffer(8u, resolution * resolution);
    mpTriangleFluxArea = resources->createStructuredBuffer(16u, resolution * resolution * 4u);
    mpNodeDensity = resources->createStructuredBuffer(12u, side * side);
    mpEnergySums = resources->createStructuredBuffer(12u, ((resolution*resolution+255u)/256u)*2u);
    mpAccepted = resources->createStructuredBuffer(4u, resolution * resolution);
    mpArgs = resources->createBuffer(64u, ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess | ResourceBindFlags::IndirectArg);
    ProgramDesc desc;
    desc.addShaderModules(scene->getShaderModules());
    desc.addShaderLibrary("HRender/Shaders/SSPM/StructuredTrace.rt.slang");
    desc.addTypeConformances(scene->getTypeConformances());
    desc.setMaxPayloadSize(64);
    desc.setMaxAttributeSize(scene->getRaytracingMaxAttributeSize());
    desc.setMaxTraceRecursionDepth(1);
    auto table = RtBindingTable::create(1, 1, scene->getGeometryCount());
    table->setRayGen(desc.addRayGen("rayGen"));
    table->setMiss(0, desc.addMiss("miss"));
    if (scene->hasGeometryType(Scene::GeometryType::TriangleMesh))
        table->setHitGroup(0, scene->getGeometryIDs(Scene::GeometryType::TriangleMesh), desc.addHitGroup("closestHit", "anyHit"));
    mpTrace = Program::create(device, desc, scene->getSceneDefines());
    mpTraceVars = RtProgramVars::create(device, mpTrace, table);
    const std::string path = "HRender/Shaders/SSPM/StructuredMesh.slang";
    mpClassify = ComputePass::create(device, path, "classify");
    mpNodes = ComputePass::create(device, path, "buildNodes");
    mpEnergy = ComputePass::create(device, path, "validateEnergy");
    mpRaster = RasterPass::create(device, path, "vsMain", "psMain");
    mpFbo = Fbo::create(device);
    auto state = mpRaster->getState();
    state->setVao(Vao::create(Vao::Topology::TriangleList, VertexLayout::create()));
    state->setRasterizerState(RasterizerState::create(RasterizerState::Desc().setCullMode(RasterizerState::CullMode::None)));
    state->setDepthStencilState(DepthStencilState::create(DepthStencilState::Desc().setDepthEnabled(false).setDepthWriteMask(false)));
    BlendState::Desc blend;
    blend.setRtBlend(0, true).setRtParams(0, BlendState::BlendOp::Add, BlendState::BlendOp::Add,
        BlendState::BlendFunc::One, BlendState::BlendFunc::One, BlendState::BlendFunc::Zero, BlendState::BlendFunc::One);
    blend.setRenderTargetWriteMask(0, true, true, true, false);
    state->setBlendState(BlendState::create(blend));
    for (auto& timer : mTimers) timer = GpuTimer::create(device);
}

void StructuredCaustics::generate(RenderContext* context, bool enabled, bool profile)
{
    mProfile = profile;
    mLightID = 0xffffffffu;
    mCellFlux = float3(0.f);
    // 首个硬边 spot；半影、多光源及其他材质不冒充已支持，继续走 G。
    const auto& lights = mpScene->getActiveAnalyticLights();
    if (enabled && mpScene->useAnalyticLights())
        for (uint32_t i = 0; i < lights.size(); ++i)
        {
            const auto& light = lights[i]->getData();
            if (lights[i]->getType() == LightType::Point && lights[i]->getPower() > 0.f &&
                light.openingAngle < 1.57079632679f && light.penumbraAngle == 0.f)
            {
                mLightID = i;
                mCellFlux = light.intensity * (6.28318530718f * (1.f - std::cos(light.openingAngle)) / float(mResolution * mResolution));
                break;
            }
        }
    const auto extent = mpScene->getSceneBounds().extent();
    mWorldEpsilon = 1e-5f * std::max({.01f, extent.x, extent.y, extent.z});
    if (mProfile) mTimers[0]->begin();
    context->clearUAV(mpArgs->getUAV().get(), uint4(0));
    auto trace = mpTraceVars->getRootVar();
    trace["StructuredFrame"]["resolution"] = mResolution;
    trace["StructuredFrame"]["lightID"] = mLightID;
    trace["vertices"] = mpVertices;
    mpScene->raytrace(context, mpTrace.get(), mpTraceVars, uint3(mResolution * 2u + 1u, mResolution * 2u + 1u, 1u));
    context->uavBarrier(mpVertices.get());
    context->uavBarrier(mpArgs.get());
    if (mProfile) { mTimers[0]->end(); mTimers[1]->begin(); }
    auto classify = mpClassify->getRootVar();
    classify["StructuredFrame"]["resolution"] = mResolution;
    classify["StructuredFrame"]["curvatureTolerance"] = .08f;
    classify["StructuredFrame"]["worldEpsilon"] = mWorldEpsilon;
    classify["StructuredFrame"]["cellFlux"] = mCellFlux;
    classify["triangleFluxArea"] = mpTriangleFluxArea;
    classify["vertices"] = mpVertices;
    classify["cells"] = mpCells;
    classify["acceptedCells"] = mpAccepted;
    classify["meshArgs"] = mpArgs;
    mpClassify->execute(context, uint3(mResolution, mResolution, 1u));
    context->uavBarrier(mpCells.get());
    context->uavBarrier(mpAccepted.get());
    context->uavBarrier(mpArgs.get());
    context->uavBarrier(mpTriangleFluxArea.get());
    auto nodes = mpNodes->getRootVar();
    nodes["StructuredFrame"]["resolution"] = mResolution;
    nodes["cells"] = mpCells;
    nodes["triangleFluxArea"] = mpTriangleFluxArea;
    nodes["nodeDensity"] = mpNodeDensity;
    mpNodes->execute(context,uint3(mResolution*2u+1u,mResolution*2u+1u,1u));
    context->uavBarrier(mpNodeDensity.get());
    if (mProfile) mTimers[1]->end();
}

void StructuredCaustics::bindGenerator(const ShaderVar& root) const
{
    root["PerFrame"]["gStructuredResolution"] = mResolution;
    root["PerFrame"]["gStructuredLightID"] = mLightID;
    root["gStructuredCells"] = mpCells;
}

void StructuredCaustics::rasterize(RenderContext* context, const ref<Texture>& flux)
{
    if (mProfile) mTimers[2]->begin();
    mpFbo->attachColorTarget(flux, 0);
    auto state = mpRaster->getState();
    state->setFbo(mpFbo);
    auto root = mpRaster->getRootVar();
    root["StructuredFrame"]["resolution"] = mResolution;
    root["StructuredFrame"]["worldEpsilon"] = mWorldEpsilon;
    root["StructuredFrame"]["viewProjMat"] = mpResources->getFrameState().viewProjection;
    root["StructuredFrame"]["screenDim"] = mpResources->getScreenSize();
    root["nodeDensity"] = mpNodeDensity;
    root["vertices"] = mpVertices;
    root["acceptedCells"] = mpAccepted;
    root["receiverPosition"] = mpResources->getTexture("gDiffuseDepth");
    root["receiverNormal"] = mpResources->getTexture("sspmReceiverNormalArea");
    root["receiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    context->drawIndirect(state.get(), mpRaster->getVars().get(), 1, mpArgs.get(), 0, nullptr, 0);
    context->uavBarrier(flux.get());
    if (mProfile) mTimers[2]->end();
}

void StructuredCaustics::resolveTimers() { if (mProfile) for (auto& timer : mTimers) timer->resolve(); }
nlohmann::ordered_json StructuredCaustics::timings() const
{
    return {{"traceMs",mTimers[0]->getElapsedTime()},{"classifyMs",mTimers[1]->getElapsedTime()},{"rasterMs",mTimers[2]->getElapsedTime()}};
}
uint64_t StructuredCaustics::storageBytes() const
{
    return mpVertices->getSize() + mpCells->getSize() + mpAccepted->getSize() + mpArgs->getSize() + mpTriangleFluxArea->getSize() + mpNodeDensity->getSize() + mpEnergySums->getSize();
}
nlohmann::ordered_json StructuredCaustics::statistics(RenderContext* context) const
{
    auto verify = mpEnergy->getRootVar();
    verify["StructuredFrame"]["resolution"] = mResolution;
    verify["cells"] = mpCells;
    verify["triangleFluxArea"] = mpTriangleFluxArea;
    verify["nodeDensity"] = mpNodeDensity;
    verify["energySums"] = mpEnergySums;
    mpEnergy->execute(context,uint3(mResolution*mResolution,1u,1u));
    context->uavBarrier(mpEnergySums.get());
    const auto energyBytes = mpResources->readBuffer(context,mpEnergySums);
    std::vector<float> energy(energyBytes.size()/sizeof(float));
    std::memcpy(energy.data(),energyBytes.data(),energyBytes.size());
    std::array<double,3> source={},reconstructed={};
    for(size_t i=0;i<energy.size();i+=6u) for(size_t c=0;c<3u;++c)
    { source[c]+=energy[i+c]; reconstructed[c]+=energy[i+c+3u]; }
    double energyError=0.;
    for(size_t c=0;c<3u;++c) energyError=std::max(energyError,std::abs(reconstructed[c]-source[c])/std::max(1e-20,source[c]));
    auto data = mpResources->readBuffer(context,mpArgs);
    uint32_t args[16];
    std::memcpy(args,data.data(),sizeof(args));
    return {{"enabled",true},{"resolution",mResolution},{"lightID",mLightID},
        {"tracedSourceSamples",(mResolution*2u+1u)*(mResolution*2u+1u)},{"maxSegmentsPerSample",2u},
        {"acceptedCells",args[1]},{"rejectedTopologyCells",args[4]},{"rejectedCurvatureCells",args[5]},
        {"triangles",4u*args[1]},{"storageBytes",storageBytes()},
        {"meshSourceFlux",source},{"meshIntegratedFlux",reconstructed},{"meshFluxRelativeError",energyError},
        {"scope","Uniform source grid with nine-point continuity checks; continuous piecewise-linear surface density with conservative nodal integration; single ideal transmission to Lambert primary receiver; G fallback for all other paths. No adaptive subdivision yet."}};
}
}
