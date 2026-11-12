#include "SurfaceFluxField.h"
#include <algorithm>
#include <cstring>
#include <cmath>
using namespace Falcor;
namespace hrender
{
SurfaceFluxField::SurfaceFluxField(ResourceManager::SharedPtr resources, uint32_t resolution, bool fractionalCoverage, uint32_t mode, bool terminal)
    : mpResources(resources), mResolution(resolution), mFractionalCoverage(fractionalCoverage),
      mWaveMerge(mode == 12u || mode == 13u), mKernelBoxes(mode >= 5u ? 1u : mode == 4u ? 2u : mode >= 2u ? 3u : 5u),
      mIndexedBeams(mode == 8u || mode >= 10u), mRgbTerminal(mode == kRgbTerminalMode)
{
    const bool cullReceivers = mode == 6u || mode == 14u;
#if FALCOR_NVAPI_AVAILABLE
    const auto device = resources->getDevice();
    mNativeAtomic = (mode == 1u || mode == 3u || mode == 11u || mode >= 13u) && device->getType() == Device::Type::D3D12 &&
        device->getInfo().adapterName.find("NVIDIA") != std::string::npos;
#endif
    mpOwners=resources->createStructuredBuffer(4u,128u);
    mpPlanes=resources->createStructuredBuffer(4u,128u);
    if (mode == 7u || mIndexedBeams) mpPlaneTransforms = resources->createStructuredBuffer(32u, 128u * 8u);
    mpCounters=resources->createStructuredBuffer(4u,41u);
    mpFieldArgs=resources->createBuffer(terminal ? kFallbackArgsBytes : 36u,
        ResourceBindFlags::ShaderResource|ResourceBindFlags::UnorderedAccess|ResourceBindFlags::IndirectArg);
    const uint32_t cells=32u*8u*resolution*resolution;
    if (mode == 9u || mode == 10u || mode == 15u)
        mpLocalDensity = mNativeAtomic ? resources->createBuffer(size_t(cells)*4u) : resources->createStructuredBuffer(4u, cells);
    const uint32_t fieldCells = cells * (mRgbTerminal ? 3u : 1u);
    mpDifference=mNativeAtomic ? resources->createBuffer(size_t(fieldCells)*4u) : resources->createStructuredBuffer(4u,fieldCells);
    mpScratch=resources->createStructuredBuffer(4u,fieldCells);
    mpVerification=resources->createStructuredBuffer(16u,(cells+255u)/256u);
    const char* entries[]={"discover","allocate","scatter","scanRows","transposeField","resolve","validate","clearField"};
    DefineList defines;defines.add("FIELD_SIDE",std::to_string(resolution));
    defines.add("FIELD_FRACTIONAL_COVERAGE", fractionalCoverage ? "1" : "0");
    defines.add("FIELD_NATIVE_ATOMIC", mNativeAtomic ? "1" : "0");
    defines.add("FIELD_WAVE_MERGE", mWaveMerge ? "1" : "0");
    defines.add("FIELD_KERNEL_BOXES", std::to_string(mKernelBoxes));
    defines.add("FIELD_TERMINAL", terminal ? "1" : "0");
    defines.add("FIELD_PARTIAL_TERMINAL", mode >= kPartialTerminalMode ? "1" : "0");
    defines.add("FIELD_RGB", mRgbTerminal ? "1" : "0");
    defines.add("FIELD_CULL_TERMINAL_RANGE", cullReceivers ? "1" : "0");
    defines.add("FIELD_SHARED_TRANSFORMS", mpPlaneTransforms ? "1" : "0");
    defines.add("FIELD_INDEX_BEAMS", mIndexedBeams ? "1" : "0");
    defines.add("FIELD_LOCAL_DENSITY", mpLocalDensity ? "1" : "0");
    for(size_t i=0;i<mPasses.size();++i)
        mPasses[i]=ComputePass::create(resources->getDevice(),"HRender/Shaders/SSPM/SurfaceFluxField.cs.slang",entries[i],defines);
    if (terminal)
    {
        mpResolveTerminal = ComputePass::create(resources->getDevice(), "HRender/Shaders/SSPM/SurfaceFluxField.cs.slang", "resolveTerminal", defines);
        mpPrepareFallback = ComputePass::create(resources->getDevice(), "HRender/Shaders/SSPM/SurfaceFluxField.cs.slang", "prepareFallback", defines);
    }
    if (mode >= kPartialTerminalMode)
        mpCompactRejected = ComputePass::create(resources->getDevice(), "HRender/Shaders/SSPM/SurfaceFluxField.cs.slang", "compactRejected", defines);
    if (cullReceivers)
        mpGatherReceiverRange = ComputePass::create(resources->getDevice(), "HRender/Shaders/SSPM/SurfaceFluxField.cs.slang",
            "gatherReceiverRange", defines);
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
    resource("planeTransforms", mpPlaneTransforms);
    resource("beamSlots", mpBeamSlots);
    resource("localDensity", mpLocalDensity);
    resource("rejectedBeamIndices", mpRejected);
    resource("receiverMin",mpReceiverMin);
    resource("receiverMax",mpReceiverMax);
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
        if (mIndexedBeams) mpBeamSlots = mpResources->createStructuredBuffer(4u, capacity);
        if (mpCompactRejected) mpRejected = mpResources->createStructuredBuffer(4u, capacity);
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
    if (mpGatherReceiverRange)
    {
        if (!mpReceiverMin || mpReceiverMin->getElementCount() != instanceCount)
        {
            mpReceiverMin = mpResources->createStructuredBuffer(12u, instanceCount);
            mpReceiverMax = mpResources->createStructuredBuffer(12u, instanceCount);
        }
        context->clearUAV(mpReceiverMin->getUAV().get(), uint4(~0u));
        context->clearUAV(mpReceiverMax->getUAV().get(), uint4(0u));
        const auto gatherRange = [&](const char* position, const char* normal, const char* surface)
        {
            context->uavBarrier(mpReceiverMin.get());
            context->uavBarrier(mpReceiverMax.get());
            auto vars = mpGatherReceiverRange->getRootVar();
            bind(vars);
            vars["receiverPosition"] = mpResources->getTexture(position);
            vars["receiverNormal"] = mpResources->getTexture(normal);
            vars["receiverSurface"] = mpResources->getTexture(surface);
            mpGatherReceiverRange->execute(context, uint3(mpResources->getScreenSize(), 1u));
        };
        gatherRange("gDiffuseDepth", "sspmReceiverNormalArea", "sspmReceiverSurface");
        gatherRange("gPosW", "sspmTerminalNormal", "sspmTerminalSurface");
        context->uavBarrier(mpReceiverMin.get());
        context->uavBarrier(mpReceiverMax.get());
    }
    context->clearUAV(mpOwners->getUAV().get(),uint4(~0u));
    context->clearUAV(mpPlanes->getUAV().get(),uint4(~0u));
    context->clearUAV(mpCounters->getUAV().get(),uint4(0));
    context->clearUAV(mpAccepted->getUAV().get(),uint4(0));
    for(const auto& b:{mpOwners,mpPlanes,mpCounters,mpAccepted})context->uavBarrier(b.get());
    for(uint32_t i=0;i<3;++i)
    {
        bind(mPasses[i]->getRootVar());mPasses[i]->execute(context,uint3(i==1u?128u:capacity,1,1));
        for(const auto& b:{mpOwners,mpPlanes,mpCounters,mpAccepted,mpDifference})context->uavBarrier(b.get());
        if (i == 0u && mpBeamSlots) context->uavBarrier(mpBeamSlots.get());
        if(i==1u)
        {
            if (mpPlaneTransforms) context->uavBarrier(mpPlaneTransforms.get());
            context->uavBarrier(mpFieldArgs.get());bind(mPasses[7]->getRootVar());
            mPasses[7]->executeIndirect(context,mpFieldArgs.get(),0);context->uavBarrier(mpDifference.get());
            if (mpLocalDensity) context->uavBarrier(mpLocalDensity.get());
        }
    }
    if (mpLocalDensity) context->uavBarrier(mpLocalDensity.get());
    if (mpCompactRejected)
    {
        bind(mpCompactRejected->getRootVar());
        mpCompactRejected->execute(context, uint3(capacity, 1u, 1u));
        context->uavBarrier(mpRejected.get());
        context->uavBarrier(mpCounters.get());
    }
    if (mpPrepareFallback)
    {
        bind(mpPrepareFallback->getRootVar());
        mpPrepareFallback->execute(context, uint3(1));
        context->uavBarrier(mpFieldArgs.get());
    }
    if(profile){mTimers[0]->end();mTimers[1]->begin();}
    // Coalesced row scan, tiled transpose, coalesced row scan. Final field is transposed.
    const uint32_t scanPasses[] = {3u, 4u, 3u};
    for (uint32_t step = 0u; step < 3u; ++step)
    {
        const uint32_t i = scanPasses[step];
        auto root = mPasses[i]->getRootVar();
        bind(root);
        if (mpLocalDensity && i == 3u) root["FieldFrame"]["readLocalDensity"] = step == 2u;
        mPasses[i]->executeIndirect(context,mpFieldArgs.get(),i==4u?24u:12u);
        context->uavBarrier(mpScratch.get());context->uavBarrier(mpDifference.get());
    }
    if(profile)mTimers[1]->end();
}
void SurfaceFluxField::resolve(RenderContext* context,const ref<Texture>& flux)
{
    if(mProfile)mTimers[2]->begin();
    if (!mpCompactRejected)
    {
        auto root=mPasses[5]->getRootVar();bind(root);
        root["receiverPosition"]=mpResources->getTexture("gDiffuseDepth");
        root["receiverNormal"]=mpResources->getTexture("sspmReceiverNormalArea");
        root["receiverSurface"]=mpResources->getTexture("sspmReceiverSurface");root["outputFlux"]=flux;
        mPasses[5]->execute(context,uint3(mpResources->getScreenSize(),1));context->uavBarrier(flux.get());
    }
    if (mpResolveTerminal)
    {
        const auto size = mpResources->getScreenSize();
        if (!mpTerminalFlux || mpTerminalFlux->getWidth() != size.x || mpTerminalFlux->getHeight() != size.y)
            mpTerminalFlux = mpResources->getDevice()->createTexture2D(size.x, size.y,
                mRgbTerminal ? ResourceFormat::RGBA32Float : ResourceFormat::R32Float, 1, 1, nullptr,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        auto terminal = mpResolveTerminal->getRootVar();
        bind(terminal);
        terminal["receiverPosition"] = mpResources->getTexture("gPosW");
        terminal["receiverNormal"] = mpResources->getTexture("sspmTerminalNormal");
        terminal["receiverSurface"] = mpResources->getTexture("sspmTerminalSurface");
        terminal["terminalFlux"] = mpTerminalFlux;
        mpResolveTerminal->execute(context, uint3(size, 1u));
        context->uavBarrier(mpTerminalFlux.get());
    }
    if(mProfile)mTimers[2]->end();
}
void SurfaceFluxField::resolveTimers(){if(mProfile)for(auto& t:mTimers)t->resolve();}
nlohmann::ordered_json SurfaceFluxField::timings() const
{return {{"scatterMs",mTimers[0]->getElapsedTime()},{"prefixMs",mTimers[1]->getElapsedTime()},{"sampleMs",mTimers[2]->getElapsedTime()}};}
uint64_t SurfaceFluxField::storageBytes() const
{
    uint64_t bytes = mpOwners->getSize() + mpPlanes->getSize() + mpCounters->getSize() + mpFieldArgs->getSize() +
        mpDifference->getSize() + mpScratch->getSize() + mpVerification->getSize();
    if (mpInstanceBounds) bytes += mpInstanceBounds->getSize();
    if (mpPlaneTransforms) bytes += mpPlaneTransforms->getSize();
    if (mpBeamSlots) bytes += mpBeamSlots->getSize();
    if (mpLocalDensity) bytes += mpLocalDensity->getSize();
    if (mpRejected) bytes += mpRejected->getSize();
    if (mpAccepted) bytes += mpAccepted->getSize() + mpExpectedFlux->getSize();
    if (mpTerminalFlux) bytes += uint64_t(mpTerminalFlux->getWidth()) * mpTerminalFlux->getHeight() * sizeof(float) * (mRgbTerminal ? 4u : 1u);
    if (mpReceiverMin) bytes += mpReceiverMin->getSize() + mpReceiverMax->getSize();
    return bytes;
}
nlohmann::ordered_json SurfaceFluxField::statistics(RenderContext* context) const
{
    const auto data=mpResources->readBuffer(context,mpCounters);uint32_t c[41];std::memcpy(c,data.data(),sizeof(c));
    bind(mPasses[6]->getRootVar());
    mPasses[6]->execute(context,uint3(32u*8u*mResolution*mResolution,1,1));
    context->uavBarrier(mpVerification.get());
    const auto sums=mpResources->readBuffer(context,mpVerification);
    std::vector<float> values(sums.size()/4u);std::memcpy(values.data(),sums.data(),sums.size());
    double source=0.,integral=0.,negative=0.,fullSource=0.;
    for(size_t i=0;i<values.size();i+=4u){source+=values[i];integral+=values[i+1u];negative+=values[i+2u];fullSource+=values[i+3u];}
    const auto requested = mpResolveTerminal ? context->readBuffer<uint32_t>(mpArgs.get(), 4u, 1u).at(0) : 0u;
    const auto recorded = std::min(requested, uint32_t(mpBeams->getSize() / 64u));
    const uint32_t channels = mRgbTerminal && c[40] ? 3u : 1u;
    const uint32_t cornerWrites = mKernelBoxes * (mFractionalCoverage ? 16u : 4u);
    return {{"resolution",mResolution},{"planes",c[0]},{"acceptedBeams",c[1]},{"fallbackColor",c[2]},
        {"fallbackPlane",c[3]},{"fallbackSupport",c[4]},{"storageBytes",storageBytes()},
        {"orientations",8},{"rectanglesPerBeam",mKernelBoxes},
        {"cornerWritesPerAcceptedBeam",cornerWrites}, {"maxCornerWritesPerAcceptedBeam",cornerWrites * channels},
        {"nativeAtomic",mNativeAtomic}, {"waveMerge",mWaveMerge}, {"visibleReceiverCulling",bool(mpGatherReceiverRange)},
        {"sharedPlaneTransforms", bool(mpPlaneTransforms)}, {"indexedBeams", mIndexedBeams},
        {"localScatterBeams", c[6]},
        {"rangeCulledBeams", c[5]},
        {"recordedBeams", recorded}, {"replayBeamCount", mpCompactRejected ? c[7] : (c[1] != requested ? recorded : 0u)},
        {"partialTerminal", bool(mpCompactRejected)},
        {"rgbTerminal", mRgbTerminal}, {"activeFieldChannels", channels},
        {"terminalComplete",bool(mpResolveTerminal) && c[1] != 0u && c[1] == requested},
        {"fractionalCoverage",mFractionalCoverage},
        {"sourceFluxInsideAtlas",source},{"fullAcceptedFlux",fullSource},{"integratedFieldFlux",integral},{"negativeFieldFlux",negative},
        {"fluxRelativeError",std::abs(integral-source)/std::max(1e-20,source)},
        {"scope",mRgbTerminal
            ? "Per-frame RGB plane field with fractional cell overlap and eight world directions; only rejected beams fall back to G."
            : mFractionalCoverage
            ? "Rectangle kernel with fractional cell overlap, eight world directions, per-frame plane field; colored/unsupported beams fall back to G."
            : "J experimental five-rectangle kernel, eight quantized world directions, per-frame plane field; colored/unsupported beams fully fall back to G; no history or image denoising."}};
}
}
