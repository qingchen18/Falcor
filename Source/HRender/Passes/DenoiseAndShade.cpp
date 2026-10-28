#include "DenoiseAndShade.h"

using namespace Falcor;
namespace hrender
{
bool DenoiseAndShade::initialize(RenderContext* context, const ResourceManager::SharedPtr& resources)
{
    if (!RenderPass::initialize(context, resources)) return false;
    mpShade = ComputePass::create(resources->getDevice(), "HRender/Shaders/FinalShading.cs.slang");
    mpPrepare = ComputePass::create(resources->getDevice(), "HRender/Shaders/PrepareNRD.cs.slang");
    return true;
}

void DenoiseAndShade::rebuild()
{
    const auto device = mpResources->getDevice();
    const auto flags = ResourceManager::kDefaultFlags;
    mpAlbedo = device->createTexture2D(mpResources->getWidth(), mpResources->getHeight(), ResourceFormat::RGBA32Float, 1, 1, nullptr, flags);
    mpFlux = device->createTexture2D(mpResources->getWidth(), mpResources->getHeight(), ResourceFormat::RGBA32Float, 1, 1, nullptr, flags);
    mpViewZ = device->createTexture2D(mpResources->getWidth(), mpResources->getHeight(), ResourceFormat::R32Float, 1, 1, nullptr, flags);
    mpGraph = RenderGraph::create(device, "HRender NRD adapter");
    Properties props;
    props["method"] = "RelaxDiffuseSpecular";
    props["worldSpaceMotion"] = false; // gMVec contains normalized screen displacement.
    // Restore the frozen HRender NRDPass overrides rather than Falcor 9 defaults.
    props["specularPrepassBlurRadius"] = 50.f;
    props["disocclusionFixMaxRadius"] = 2.f;
    props["atrousIterationNum"] = 3u;
    props["depthThreshold"] = 0.01f;
    props["disocclusionThreshold"] = 0.01f;
    if (!mpGraph->createPass("Denoise", "NRD", props)) FALCOR_THROW("Cannot create NRD denoiser.");
    mpGraph->setScene(mpScene);
    mpGraph->markOutput("Denoise.filteredDiffuseRadianceHitDist");
    mpGraph->markOutput("Denoise.filteredSpecularRadianceHitDist");
    auto fbo = mpResources->createManagedFbo({"finalOutput"});
    mpGraph->onResize(fbo.get());
    mpGraph->setInput("Denoise.diffuseRadianceHitDist", mpAlbedo);
    mpGraph->setInput("Denoise.specularRadianceHitDist", mpFlux);
    mpGraph->setInput("Denoise.normWRoughnessMaterialID", mpResources->getTexture("gNormalWRoughnessMaterialID"));
    mpGraph->setInput("Denoise.viewZ", mpViewZ);
    mpGraph->setInput("Denoise.mvec", mpResources->getTexture("gMVec"));
    ++mHistoryResets;
}

void DenoiseAndShade::execute(RenderContext* context)
{
    if (!mpScene) return;
    auto albedo = mpResources->getTexture("gDiffuseRadianceHitDist");
    auto flux = mpResources->getTexture("gSpecularRadianceHitDist");
    auto filteredAlbedo = mpResources->getTexture("filteredDiffuseRadianceHitDist");
    auto filteredFlux = mpResources->getTexture("filteredSpecularRadianceHitDist");
    if (mEnabled)
    {
        if (!mpGraph || isRefreshRequested() || !mpResources->getFrameState().historyValid) rebuild();
        // NRD packs inputs in place. Keep the producer's raw albedo and flux intact for inspection.
        context->copyResource(mpAlbedo.get(), albedo.get());
        context->copyResource(mpFlux.get(), flux.get());
        auto prepare = mpPrepare->getRootVar();
        prepare["gSourceViewZ"] = mpResources->getTexture("gLinDepth");
        prepare["gPosition"] = mpResources->getTexture("gPosW");
        prepare["gViewZ"] = mpViewZ;
        mpPrepare->execute(context, mpResources->getWidth(), mpResources->getHeight());
        mpGraph->execute(context);
        context->blit(mpGraph->getOutput("Denoise.filteredDiffuseRadianceHitDist")->asTexture()->getSRV(), filteredAlbedo->getRTV());
        context->blit(mpGraph->getOutput("Denoise.filteredSpecularRadianceHitDist")->asTexture()->getSRV(), filteredFlux->getRTV());
    }
    else
    {
        context->blit(albedo->getSRV(), filteredAlbedo->getRTV());
        context->blit(flux->getSRV(), filteredFlux->getRTV());
    }
    auto var = mpShade->getRootVar();
    var["gAlbedo"] = filteredAlbedo;
    var["gFlux"] = mpResources->getTexture(getFinalFluxName());
    var["FinalShadingCB"]["gInputIsRadiance"] = uint32_t(mFluxIsRadiance);
    var["gPosition"] = mpResources->getTexture("gPosW");
    var["gViewZ"] = mpResources->getTexture("gLinDepth");
    var["gOutput"] = mpResources->getTexture("finalOutput");
    mpShade->execute(context, mpResources->getWidth(), mpResources->getHeight());
    acknowledgeRefresh();
}
}
