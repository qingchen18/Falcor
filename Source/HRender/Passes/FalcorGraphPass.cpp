#include "FalcorGraphPass.h"
#include "RenderGraph/RenderPassStandardFlags.h"
#include <sstream>

using namespace Falcor;

namespace hrender
{
namespace
{
std::string passNameForMode(FalcorGraphPass::Mode mode)
{
    switch (mode)
    {
    case FalcorGraphPass::Mode::ReSTIRPT: return "ReSTIRPT";
    case FalcorGraphPass::Mode::ReSTIRPT_NRD: return "ReSTIRPT_NRD";
    case FalcorGraphPass::Mode::PathTracerGT: return "PathTracerGT";
    }
    return "FalcorGraph";
}
} // namespace

FalcorGraphPass::FalcorGraphPass(Mode mode, uint32_t maxBounces)
    : RenderPass(passNameForMode(mode)), mMode(mode), mMaxBounces(std::max(1u, maxBounces))
{
}

bool FalcorGraphPass::initialize(RenderContext* context, const ResourceManager::SharedPtr& resources)
{
    if (!RenderPass::initialize(context, resources)) return false;
    resources->requestTextureResource("finalOutput", ResourceFormat::RGBA32Float);
    resources->initializeResources();
    rebuildGraph();
    return true;
}

void FalcorGraphPass::rebuildGraph()
{
    if (!mpResources) return;
    auto finalTex = mpResources->getTexture("finalOutput");
    mpTargetFbo = Fbo::create(mpResources->getDevice(), {finalTex});

    std::ostringstream script;
    script << "from falcor import *\n";
    if (mMode == Mode::ReSTIRPT)
    {
        const uint32_t bounces = std::min(mMaxBounces, 10u);
        script << "g = RenderGraph('ReSTIRPT')\n"
               << "VBufferRT = createPass('VBufferRT', {'samplePattern': 'Center', 'sampleCount': 1, 'useAlphaTest': True})\n"
               << "g.addPass(VBufferRT, 'VBufferRT')\n"
               << "PathTracer = createPass('PathTracer', {\n"
               << "    'samplesPerPixel': 1,\n"
               << "    'tracePassMode': 'MinimalPayload',\n"
               << "    'useReSTIRPT': True,\n"
               << "    'emissiveSampler': 'Power',\n"
               << "    'maxSurfaceBounces': " << bounces << ",\n"
               << "    'maxDiffuseBounces': " << bounces << ",\n"
               << "    'maxSpecularBounces': " << bounces << ",\n"
               << "    'maxTransmissionBounces': " << bounces << ",\n"
               << "    'useRussianRoulette': True,\n"
               << "    'reSTIRPathTracingOptions': {'useAreaReservoirs': False}\n"
               << "})\n"
               << "g.addPass(PathTracer, 'PathTracer')\n"
               << "g.addEdge('VBufferRT.vbuffer', 'PathTracer.vbuffer')\n"
               << "g.addEdge('VBufferRT.viewW', 'PathTracer.viewW')\n"
               << "g.addEdge('VBufferRT.mvec', 'PathTracer.mvec')\n"
               << "g.markOutput('PathTracer.color')\n"
               << "m.addGraph(g)\n";
        mLinearOutputName = "PathTracer.color";
    }
    else if (mMode == Mode::ReSTIRPT_NRD)
    {
        const uint32_t bounces = std::min(mMaxBounces, 10u);
        script << "g = RenderGraph('ReSTIRPT_NRD')\n"
               << "GBufferRT = createPass('GBufferRT', {'samplePattern': 'Halton', 'sampleCount': 32, 'useAlphaTest': True})\n"
               << "g.addPass(GBufferRT, 'GBufferRT')\n"
               << "PathTracer = createPass('PathTracer', {\n"
               << "    'samplesPerPixel': 1,\n"
               << "    'tracePassMode': 'MinimalPayload',\n"
               << "    'useReSTIRPT': True,\n"
               << "    'emissiveSampler': 'Power',\n"
               << "    'maxSurfaceBounces': " << bounces << ",\n"
               << "    'maxDiffuseBounces': " << bounces << ",\n"
               << "    'maxSpecularBounces': " << bounces << ",\n"
               << "    'maxTransmissionBounces': " << bounces << ",\n"
               << "    'useRussianRoulette': True,\n"
               << "    'reSTIRPathTracingOptions': {'useAreaReservoirs': False}\n"
               << "})\n"
               << "g.addPass(PathTracer, 'PathTracer')\n"
               << "NRDDiffuseSpecular = createPass('NRD', {'maxIntensity': 250.0})\n"
               << "g.addPass(NRDDiffuseSpecular, 'NRDDiffuseSpecular')\n"
               << "NRDDeltaReflection = createPass('NRD', {'method': 'RelaxDiffuse', 'maxIntensity': 250.0, 'worldSpaceMotion': False, "
                  "'enableReprojectionTestSkippingWithoutMotion': True, 'spatialVarianceEstimationHistoryThreshold': 1})\n"
               << "g.addPass(NRDDeltaReflection, 'NRDDeltaReflection')\n"
               << "NRDDeltaTransmission = createPass('NRD', {'method': 'RelaxDiffuse', 'maxIntensity': 250.0, 'worldSpaceMotion': False, "
                  "'enableReprojectionTestSkippingWithoutMotion': True})\n"
               << "g.addPass(NRDDeltaTransmission, 'NRDDeltaTransmission')\n"
               << "NRDReflectionMotionVectors = createPass('NRD', {'method': 'SpecularReflectionMv', 'worldSpaceMotion': False})\n"
               << "g.addPass(NRDReflectionMotionVectors, 'NRDReflectionMotionVectors')\n"
               << "NRDTransmissionMotionVectors = createPass('NRD', {'method': 'SpecularDeltaMv', 'worldSpaceMotion': False})\n"
               << "g.addPass(NRDTransmissionMotionVectors, 'NRDTransmissionMotionVectors')\n"
               << "ModulateIllumination = createPass('ModulateIllumination', {'useResidualRadiance': False})\n"
               << "g.addPass(ModulateIllumination, 'ModulateIllumination')\n"
               << "g.addEdge('GBufferRT.vbuffer', 'PathTracer.vbuffer')\n"
               << "g.addEdge('GBufferRT.viewW', 'PathTracer.viewW')\n"
               << "g.addEdge('GBufferRT.mvec', 'PathTracer.mvec')\n"
               << "g.addEdge('PathTracer.nrdDiffuseRadianceHitDist', 'NRDDiffuseSpecular.diffuseRadianceHitDist')\n"
               << "g.addEdge('PathTracer.nrdSpecularRadianceHitDist', 'NRDDiffuseSpecular.specularRadianceHitDist')\n"
               << "g.addEdge('GBufferRT.mvecW', 'NRDDiffuseSpecular.mvec')\n"
               << "g.addEdge('GBufferRT.normWRoughnessMaterialID', 'NRDDiffuseSpecular.normWRoughnessMaterialID')\n"
               << "g.addEdge('GBufferRT.linearZ', 'NRDDiffuseSpecular.viewZ')\n"
               << "g.addEdge('PathTracer.nrdDeltaReflectionHitDist', 'NRDReflectionMotionVectors.specularHitDist')\n"
               << "g.addEdge('GBufferRT.linearZ', 'NRDReflectionMotionVectors.viewZ')\n"
               << "g.addEdge('GBufferRT.normWRoughnessMaterialID', 'NRDReflectionMotionVectors.normWRoughnessMaterialID')\n"
               << "g.addEdge('GBufferRT.mvec', 'NRDReflectionMotionVectors.mvec')\n"
               << "g.addEdge('PathTracer.nrdDeltaReflectionRadianceHitDist', 'NRDDeltaReflection.diffuseRadianceHitDist')\n"
               << "g.addEdge('NRDReflectionMotionVectors.reflectionMvec', 'NRDDeltaReflection.mvec')\n"
               << "g.addEdge('PathTracer.nrdDeltaReflectionNormWRoughMaterialID', 'NRDDeltaReflection.normWRoughnessMaterialID')\n"
               << "g.addEdge('PathTracer.nrdDeltaReflectionPathLength', 'NRDDeltaReflection.viewZ')\n"
               << "g.addEdge('GBufferRT.posW', 'NRDTransmissionMotionVectors.deltaPrimaryPosW')\n"
               << "g.addEdge('PathTracer.nrdDeltaTransmissionPosW', 'NRDTransmissionMotionVectors.deltaSecondaryPosW')\n"
               << "g.addEdge('GBufferRT.mvec', 'NRDTransmissionMotionVectors.mvec')\n"
               << "g.addEdge('PathTracer.nrdDeltaTransmissionRadianceHitDist', 'NRDDeltaTransmission.diffuseRadianceHitDist')\n"
               << "g.addEdge('NRDTransmissionMotionVectors.deltaMvec', 'NRDDeltaTransmission.mvec')\n"
               << "g.addEdge('PathTracer.nrdDeltaTransmissionNormWRoughMaterialID', 'NRDDeltaTransmission.normWRoughnessMaterialID')\n"
               << "g.addEdge('PathTracer.nrdDeltaTransmissionPathLength', 'NRDDeltaTransmission.viewZ')\n"
               << "g.addEdge('PathTracer.nrdEmission', 'ModulateIllumination.emission')\n"
               << "g.addEdge('PathTracer.nrdDiffuseReflectance', 'ModulateIllumination.diffuseReflectance')\n"
               << "g.addEdge('NRDDiffuseSpecular.filteredDiffuseRadianceHitDist', 'ModulateIllumination.diffuseRadiance')\n"
               << "g.addEdge('PathTracer.nrdSpecularReflectance', 'ModulateIllumination.specularReflectance')\n"
               << "g.addEdge('NRDDiffuseSpecular.filteredSpecularRadianceHitDist', 'ModulateIllumination.specularRadiance')\n"
               << "g.addEdge('PathTracer.nrdDeltaReflectionEmission', 'ModulateIllumination.deltaReflectionEmission')\n"
               << "g.addEdge('PathTracer.nrdDeltaReflectionReflectance', 'ModulateIllumination.deltaReflectionReflectance')\n"
               << "g.addEdge('NRDDeltaReflection.filteredDiffuseRadianceHitDist', 'ModulateIllumination.deltaReflectionRadiance')\n"
               << "g.addEdge('PathTracer.nrdDeltaTransmissionEmission', 'ModulateIllumination.deltaTransmissionEmission')\n"
               << "g.addEdge('PathTracer.nrdDeltaTransmissionReflectance', 'ModulateIllumination.deltaTransmissionReflectance')\n"
               << "g.addEdge('NRDDeltaTransmission.filteredDiffuseRadianceHitDist', 'ModulateIllumination.deltaTransmissionRadiance')\n"
               << "g.addEdge('PathTracer.nrdResidualRadianceHitDist', 'ModulateIllumination.residualRadiance')\n"
               << "g.markOutput('PathTracer.color')\n"
               << "g.markOutput('ModulateIllumination.output')\n"
               << "m.addGraph(g)\n";
        mLinearOutputName = "ModulateIllumination.output";
    }
    else
    {
        script << "g = RenderGraph('PathTracerGT')\n"
               << "VBufferRT = createPass('VBufferRT', {'samplePattern': 'Stratified', 'sampleCount': 1024, 'useAlphaTest': True})\n"
               << "g.addPass(VBufferRT, 'VBufferRT')\n"
               << "PathTracer = createPass('PathTracer', {\n"
               << "    'samplesPerPixel': 1,\n"
               << "    'tracePassMode': 'MinimalPayload',\n"
               << "    'useReSTIRPT': False,\n"
               << "    'emissiveSampler': 'Power',\n"
               << "    'maxSurfaceBounces': " << mMaxBounces << ",\n"
               << "    'maxDiffuseBounces': " << mMaxBounces << ",\n"
               << "    'maxSpecularBounces': " << mMaxBounces << ",\n"
               << "    'maxTransmissionBounces': " << mMaxBounces << ",\n"
               << "    'useRussianRoulette': True\n"
               << "})\n"
               << "g.addPass(PathTracer, 'PathTracer')\n"
               << "AccumulatePass = createPass('AccumulatePass', {'enabled': True, 'autoReset': False, 'precisionMode': 'Single'})\n"
               << "g.addPass(AccumulatePass, 'AccumulatePass')\n"
               << "g.addEdge('VBufferRT.vbuffer', 'PathTracer.vbuffer')\n"
               << "g.addEdge('VBufferRT.viewW', 'PathTracer.viewW')\n"
               << "g.addEdge('VBufferRT.mvec', 'PathTracer.mvec')\n"
               << "g.addEdge('PathTracer.color', 'AccumulatePass.input')\n"
               << "g.markOutput('AccumulatePass.output')\n"
               << "m.addGraph(g)\n";
        mLinearOutputName = "AccumulatePass.output";
    }

    mpGraph = RenderGraph::createFromString(mpResources->getDevice(), script.str());
    mpGraph->onResize(mpTargetFbo.get());
    if (mpScene) mpGraph->setScene(mpScene);
    mAccumulatedFrames = 0u;
}

void FalcorGraphPass::resize(uint32_t width, uint32_t height)
{
    RenderPass::resize(width, height);
    if (!mpGraph || !mpResources) return;
    mpTargetFbo = Fbo::create(mpResources->getDevice(), {mpResources->getTexture("finalOutput")});
    mpGraph->onResize(mpTargetFbo.get());
    mAccumulatedFrames = 0u;
}

void FalcorGraphPass::setScene(const ref<Scene>& scene)
{
    RenderPass::setScene(scene);
    if (scene && mMode == Mode::PathTracerGT)
        scene->setIsAnimated(false);
    if (mpGraph) mpGraph->setScene(scene);
    mAccumulatedFrames = 0u;
}

void FalcorGraphPass::notifySceneUpdates(RenderContext* context, IScene::UpdateFlags updates)
{
    if (mpGraph && updates != IScene::UpdateFlags::None)
    {
        mpGraph->onSceneUpdates(context, updates);
        if (is_set(updates, IScene::UpdateFlags::CameraMoved)) mAccumulatedFrames = 0u;
    }
}

void FalcorGraphPass::execute(RenderContext* context)
{
    if (!mpGraph || !mpScene) return;
    mpGraph->execute(context);
    mpGraph->getPassesDictionary()[kRenderPassRefreshFlags] = RenderPassRefreshFlags::None;
    auto outRes = mpGraph->getOutput(mLinearOutputName);
    if (outRes)
    {
        auto outTex = outRes->asTexture();
        auto dstTex = mpResources->getTexture("finalOutput");
        if (outTex && dstTex)
            context->blit(outTex->getSRV(), dstTex->getRTV());
    }
    ++mAccumulatedFrames;
    acknowledgeRefresh();
}

void FalcorGraphPass::renderUI(RenderContext* context, Gui::Widgets& widget)
{
    if (mpGraph) mpGraph->renderUI(context, widget);
}
} // namespace hrender
