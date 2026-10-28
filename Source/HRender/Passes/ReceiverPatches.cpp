#include "ReceiverPatches.h"
#include <algorithm>
#include <cstring>

using namespace Falcor;
namespace hrender
{
bool ReceiverPatches::initialize(RenderContext* context, const ResourceManager::SharedPtr& resources)
{
    if (!context || !resources) return false;
    mpResources = resources;
    for (const char* name : {"sspmV6AuxInfo", "sspmV6AuxCausticFlux", "sspmV6AuxGlobalFlux", "sspmV6QueryInfo",
                             "sspmV6QueryCoordinates"})
        resources->requestTextureResource(name, ResourceFormat::RGBA32Float);
    resources->requestTextureResource("sspmV6AuxHead", ResourceFormat::R32Uint);
    resources->requestTextureResource("sspmV6AuxGroupHead", ResourceFormat::R32Uint);
    resources->initializeResources();
    const auto device = resources->getDevice();
    mpBuild = ComputePass::create(device, "HRender/Shaders/SSPMAdaptiveV6/AuxBuild.cs.slang");
    mpResolve = ComputePass::create(device, "HRender/Shaders/SSPMAdaptiveV6/AuxResolve.cs.slang");
    mpGroup = ComputePass::create(device, "HRender/Shaders/SSPMAdaptiveV6/AuxGroupCells.cs.slang");
    mpPatches = resources->createStructuredBuffer(64u, kMaxPatches);
    mpNodes = resources->createStructuredBuffer(8u, kMaxNodes);
    mpCounters = resources->createStructuredBuffer(sizeof(uint32_t), kCounterCount);
    mpCausticBits = resources->createBuffer(size_t(kMaxPatches) * kPrivatePowerShards * 16u);
    mpGlobalBits = resources->createBuffer(size_t(kMaxPatches) * kPrivatePowerShards * 16u);
    mpBins = resources->createStructuredBuffer(48u, kMaxBins);
    mpMemberNext = resources->createStructuredBuffer(sizeof(uint32_t), kMaxNodes);
    mpBinCausticBits = resources->createBuffer(size_t(kMaxBins) * 16u);
    mpBinGlobalBits = resources->createBuffer(size_t(kMaxBins) * 16u);
    context->clearUAV(mpCounters->getUAV().get(), uint4(0));
    return true;
}

void ReceiverPatches::prepare(RenderContext* context, uint32_t maxRadius, float normalThreshold, float planeTolerance,
                              bool enabled, bool aggregateCells, uint32_t activeBinCapacity)
{
    if (activeBinCapacity == 0u || activeBinCapacity > kMaxBins) FALCOR_THROW("Invalid auxiliary bin capacity");
    mAggregationEnabled = enabled && aggregateCells;
    const auto dimensions = mpResources->getScreenSize();
    context->clearUAV(mpResources->getTexture("sspmV6AuxHead")->getUAV().get(), uint4(0xffffffffu));
    context->clearUAV(mpCounters->getUAV().get(), uint4(0));
    context->clearUAV(mpCausticBits->getUAV().get(), uint4(0));
    context->clearUAV(mpGlobalBits->getUAV().get(), uint4(0));
    mpResources->clearTexture(context, mpResources->getTexture("sspmV6AuxInfo"), float4(0.f));
    auto var = mpBuild->getRootVar();
    auto cb = var["AuxBuildCB"];
    cb["screenDim"] = dimensions;
    cb["viewProjMat"] = mpResources->getFrameState().viewProjection;
    cb["normalThreshold"] = normalThreshold;
    cb["planeTolerance"] = planeTolerance;
    cb["maxRadius"] = std::min(maxRadius, 7u);
    cb["enabled"] = enabled ? 1u : 0u;
    cb["maxPatches"] = kMaxPatches;
    cb["maxNodes"] = kMaxNodes;
    for (const char* name : {"gPosW", "gPathInfo", "sspmTerminalNormal", "sspmTerminalSurface",
                            "sspmV6TerminalTriangle0", "sspmV6TerminalTriangle1", "sspmV6TerminalTriangle2", "sspmV6TerminalPrimitive"})
        var[name] = mpResources->getTexture(name);
    var["gReceiverPosition"] = mpResources->getTexture("sspmReceiverPosition");
    var["gReceiverNormalArea"] = mpResources->getTexture("sspmReceiverNormalArea");
    var["gReceiverSurface"] = mpResources->getTexture("sspmReceiverSurface");
    var["gAuxHeads"] = mpResources->getTexture("sspmV6AuxHead");
    var["gAuxInfo"] = mpResources->getTexture("sspmV6AuxInfo");
    var["gAuxNodes"] = mpNodes;
    var["gAuxPatches"] = mpPatches;
    var["gAuxCounters"] = mpCounters;
    mpBuild->execute(context, uint3(dimensions, 1));
    context->uavBarrier(mpResources->getTexture("sspmV6AuxHead").get());
    context->uavBarrier(mpResources->getTexture("sspmV6AuxInfo").get());
    context->uavBarrier(mpNodes.get());
    context->uavBarrier(mpPatches.get());
    context->uavBarrier(mpCounters.get());
    if (mAggregationEnabled)
    {
        context->clearUAV(mpResources->getTexture("sspmV6AuxGroupHead")->getUAV().get(), uint4(0xffffffffu));
        context->clearUAV(mpBinCausticBits->getUAV().get(), uint4(0));
        context->clearUAV(mpBinGlobalBits->getUAV().get(), uint4(0));
        auto group = mpGroup->getRootVar();
        group["AuxGroupCB"]["screenDim"] = dimensions;
        group["AuxGroupCB"]["maxBins"] = activeBinCapacity;
        group["gAuxHeads"] = mpResources->getTexture("sspmV6AuxHead");
        group["gAuxNodes"] = mpNodes;
        group["gAuxPatches"] = mpPatches;
        group["gAuxGroupHeads"] = mpResources->getTexture("sspmV6AuxGroupHead");
        group["gAuxBins"] = mpBins;
        group["gAuxMemberNext"] = mpMemberNext;
        group["gAuxCounters"] = mpCounters;
        mpGroup->execute(context, uint3(dimensions, 1));
        context->uavBarrier(mpResources->getTexture("sspmV6AuxGroupHead").get());
        context->uavBarrier(mpBins.get());
        context->uavBarrier(mpMemberNext.get());
        context->uavBarrier(mpCounters.get());
    }
}

void ReceiverPatches::bindGenerate(ShaderVar var) const
{
    var["gAuxHeads"] = mpResources->getTexture("sspmV6AuxHead");
    var["gAuxNodes"] = mpNodes;
    var["gAuxPatches"] = mpPatches;
    var["gAuxCausticBits"] = mpCausticBits;
    var["gAuxGlobalBits"] = mpGlobalBits;
    var["gAuxCounters"] = mpCounters;
    var["gAuxGroupHeads"] = mpResources->getTexture("sspmV6AuxGroupHead");
    var["gAuxBins"] = mpBins;
    var["gAuxMemberNext"] = mpMemberNext;
    var["gAuxBinCausticBits"] = mpBinCausticBits;
    var["gAuxBinGlobalBits"] = mpBinGlobalBits;
}

void ReceiverPatches::resolve(RenderContext* context)
{
    context->uavBarrier(mpCausticBits.get());
    context->uavBarrier(mpGlobalBits.get());
    context->uavBarrier(mpCounters.get());
    if (mAggregationEnabled)
    {
        context->uavBarrier(mpBinCausticBits.get());
        context->uavBarrier(mpBinGlobalBits.get());
    }
    auto var = mpResolve->getRootVar();
    var["AuxResolveCB"]["screenDim"] = mpResources->getScreenSize();
    var["AuxResolveCB"]["aggregationEnabled"] = mAggregationEnabled;
    var["gAuxInfo"] = mpResources->getTexture("sspmV6AuxInfo");
    var["gAuxCausticBits"] = mpCausticBits;
    var["gAuxGlobalBits"] = mpGlobalBits;
    var["gAuxGroupHeads"] = mpResources->getTexture("sspmV6AuxGroupHead");
    var["gAuxPatches"] = mpPatches;
    var["gAuxBins"] = mpBins;
    var["gAuxBinCausticBits"] = mpBinCausticBits;
    var["gAuxBinGlobalBits"] = mpBinGlobalBits;
    var["gAuxCausticFlux"] = mpResources->getTexture("sspmV6AuxCausticFlux");
    var["gAuxGlobalFlux"] = mpResources->getTexture("sspmV6AuxGlobalFlux");
    mpResolve->execute(context, uint3(mpResources->getScreenSize(), 1));
    context->uavBarrier(mpResources->getTexture("sspmV6AuxCausticFlux").get());
    context->uavBarrier(mpResources->getTexture("sspmV6AuxGlobalFlux").get());
}

ReceiverPatches::Statistics ReceiverPatches::readbackStats(RenderContext* context) const
{
    const auto values = context->readBuffer<uint32_t>(mpCounters.get());
    if (values.size() != kCounterCount) FALCOR_THROW("ReceiverPatches statistics layout mismatch");
    Statistics result;
    static_assert(sizeof(result) == kCounterCount * sizeof(uint32_t));
    std::memcpy(&result, values.data(), sizeof(result));
    // The reference path has exactly one physical write per logical deposit;
    // derive this identity instead of adding a diagnostic atomic to that path.
    if (!mAggregationEnabled) result.physicalDeposits = result.auxDeposits;
    return result;
}
}
