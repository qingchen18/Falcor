#include "SurfaceFluxField.h"
#include <algorithm>
#include <cstring>
#include <cmath>
using namespace Falcor;
namespace hrender
{
SurfaceFluxField::SurfaceFluxField(ResourceManager::SharedPtr resources,uint32_t resolution)
    : mpResources(resources),mResolution(resolution)
{
    mpOwners=resources->createStructuredBuffer(4u,128u);
    mpPlanes=resources->createStructuredBuffer(4u,128u);
    mpCounters=resources->createStructuredBuffer(4u,40u);
    mpFieldArgs=resources->createBuffer(48u,ResourceBindFlags::ShaderResource|ResourceBindFlags::UnorderedAccess|ResourceBindFlags::IndirectArg);
    const uint32_t cells=32u*8u*resolution*resolution;
    mpDifference=resources->createStructuredBuffer(4u,cells);
    mpScratch=resources->createStructuredBuffer(4u,cells);
    mpVerification=resources->createStructuredBuffer(16u,(cells+255u)/256u);
    const char* entries[]={"discover","allocate","scatter","scanRows","transposeField","resolve","validate","clearField"};
    DefineList defines;defines.add("FIELD_SIDE",std::to_string(resolution));
    for(size_t i=0;i<mPasses.size();++i)
        mPasses[i]=ComputePass::create(resources->getDevice(),"HRender/Shaders/SSPM/SurfaceFluxField.cs.slang",entries[i],defines);
    for(auto& timer:mTimers) timer=GpuTimer::create(resources->getDevice());
}
void SurfaceFluxField::bind(const ShaderVar& root) const
{
    // Entry points eliminate unused bindings. Bind only reflected resources.
    const auto resource=[&](const char* name,const auto& value){if(root.findMember(name).isValid())root[name]=value;};
    resource("beams",mpBeams);resource("drawArgs",mpArgs);resource("owners",mpOwners);
    resource("planeIDs",mpPlanes);resource("counters",mpCounters);resource("accepted",mpAccepted);
    resource("difference",mpDifference);resource("scratch",mpScratch);
    resource("verification",mpVerification);
    resource("expectedFlux",mpExpectedFlux);
    resource("fieldArgs",mpFieldArgs);
    resource("instanceBounds",mpInstanceBounds);
    auto cb=root.findMember("FieldFrame");
    if(cb.isValid())
    {
        const auto bounds=mpResources->getScene()->getSceneBounds();
        const auto extent=bounds.extent();
        const auto constant=[&](const char* name,const auto& value){if(cb.findMember(name).isValid())cb[name]=value;};
        constant("worldCenter",bounds.center());
        constant("worldSide",2.f*std::max({extent.x,extent.y,extent.z,.01f}));
        constant("capacity",uint32_t(mpBeams->getSize()/64u));
        constant("screenDim",mpResources->getScreenSize());
    }
}
void SurfaceFluxField::build(RenderContext* context,const ref<Buffer>& beams,const ref<Buffer>& args,bool profile)
{
    mpBeams=beams;mpArgs=args;mProfile=profile;
    const uint32_t capacity=uint32_t(beams->getSize()/64u);
    if(!mpAccepted || mpAccepted->getElementCount()!=capacity)
    {
        mpAccepted=mpResources->createStructuredBuffer(4u,capacity);
        mpExpectedFlux=mpResources->createStructuredBuffer(4u,capacity);
    }
    if(profile)mTimers[0]->begin();
    const auto scene=mpResources->getScene();
    const auto instanceCount=scene->getGeometryInstanceCount();
    if(!mpInstanceBounds || mpInstanceBounds->getElementCount()!=instanceCount)
        mpInstanceBounds=mpResources->createStructuredBuffer(32u,instanceCount);
    std::vector<float4> boundsData(instanceCount*2u);
    const auto& matrices=scene->getAnimationController()->getGlobalMatrices();
    for(uint32_t i=0;i<instanceCount;++i)
    {
        const auto& instance=scene->getGeometryInstance(i);
        if(instance.getType()!=Scene::GeometryType::TriangleMesh || instance.isDynamic())continue;
        const auto bounds=scene->getMeshBounds(instance.geometryID).transform(matrices[instance.globalMatrixID]);
        boundsData[2u*i]=float4(bounds.center(),1.f);boundsData[2u*i+1u]=float4(bounds.extent(),0.f);
    }
    context->updateBuffer(mpInstanceBounds.get(),boundsData.data());
    context->clearUAV(mpOwners->getUAV().get(),uint4(~0u));
    context->clearUAV(mpPlanes->getUAV().get(),uint4(~0u));
    context->clearUAV(mpCounters->getUAV().get(),uint4(0));
    context->clearUAV(mpAccepted->getUAV().get(),uint4(0));
    for(const auto& b:{mpOwners,mpPlanes,mpCounters,mpAccepted})context->uavBarrier(b.get());
    for(uint32_t i=0;i<3;++i)
    {
        bind(mPasses[i]->getRootVar());mPasses[i]->execute(context,uint3(i==1u?128u:capacity,1,1));
        for(const auto& b:{mpOwners,mpPlanes,mpCounters,mpAccepted,mpDifference})context->uavBarrier(b.get());
        if(i==1u)
        {
            context->uavBarrier(mpFieldArgs.get());bind(mPasses[7]->getRootVar());
            mPasses[7]->executeIndirect(context,mpFieldArgs.get(),0);context->uavBarrier(mpDifference.get());
        }
    }
    if(profile){mTimers[0]->end();mTimers[1]->begin();}
    // Coalesced row scan, tiled transpose, coalesced row scan. Final field is transposed.
    for(uint32_t i:{3u,4u,3u})
    {
        bind(mPasses[i]->getRootVar());
        mPasses[i]->executeIndirect(context,mpFieldArgs.get(),i==4u?24u:12u);
        context->uavBarrier(mpScratch.get());context->uavBarrier(mpDifference.get());
    }
    if(profile)mTimers[1]->end();
}
void SurfaceFluxField::resolve(RenderContext* context,const ref<Texture>& flux)
{
    if(mProfile)mTimers[2]->begin();
    auto root=mPasses[5]->getRootVar();bind(root);
    root["receiverPosition"]=mpResources->getTexture("gDiffuseDepth");
    root["receiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");
    root["receiverSurface"]=mpResources->getTexture("sspmReceiverSurface");root["outputFlux"]=flux;
    mPasses[5]->execute(context,uint3(mpResources->getScreenSize(),1));context->uavBarrier(flux.get());
    if(mProfile)mTimers[2]->end();
}
void SurfaceFluxField::resolveTimers(){if(mProfile)for(auto& t:mTimers)t->resolve();}
nlohmann::ordered_json SurfaceFluxField::timings() const
{return {{"scatterMs",mTimers[0]->getElapsedTime()},{"prefixMs",mTimers[1]->getElapsedTime()},{"sampleMs",mTimers[2]->getElapsedTime()}};}
uint64_t SurfaceFluxField::storageBytes() const
{return mpOwners->getSize()+mpPlanes->getSize()+mpCounters->getSize()+mpFieldArgs->getSize()+mpDifference->getSize()+mpScratch->getSize()+mpVerification->getSize()+(mpInstanceBounds?mpInstanceBounds->getSize():0)+(mpAccepted?mpAccepted->getSize()+mpExpectedFlux->getSize():0);}
nlohmann::ordered_json SurfaceFluxField::statistics(RenderContext* context) const
{
    const auto data=mpResources->readBuffer(context,mpCounters);uint32_t c[8];std::memcpy(c,data.data(),sizeof(c));
    bind(mPasses[6]->getRootVar());
    mPasses[6]->execute(context,uint3(32u*8u*mResolution*mResolution,1,1));
    context->uavBarrier(mpVerification.get());
    const auto sums=mpResources->readBuffer(context,mpVerification);
    std::vector<float> values(sums.size()/4u);std::memcpy(values.data(),sums.data(),sums.size());
    double source=0.,integral=0.,negative=0.,fullSource=0.;
    for(size_t i=0;i<values.size();i+=4u){source+=values[i];integral+=values[i+1u];negative+=values[i+2u];fullSource+=values[i+3u];}
    return {{"resolution",mResolution},{"planes",c[0]},{"acceptedBeams",c[1]},{"fallbackColor",c[2]},
        {"fallbackPlane",c[3]},{"fallbackSupport",c[4]},{"storageBytes",storageBytes()},
        {"orientations",8},{"rectanglesPerBeam",5},{"cornerWritesPerAcceptedBeam",20},
        {"sourceFluxInsideAtlas",source},{"fullAcceptedFlux",fullSource},{"integratedFieldFlux",integral},{"negativeFieldFlux",negative},
        {"fluxRelativeError",std::abs(integral-source)/std::max(1e-20,source)},
        {"scope","J experimental five-rectangle kernel, eight quantized world directions, per-frame plane field; colored/unsupported beams fully fall back to G; no history or image denoising."}};
}
}
