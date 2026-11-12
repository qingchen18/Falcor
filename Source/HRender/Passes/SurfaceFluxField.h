#pragma once
#include "Pipeline/ResourceManager.h"
#include "Core/API/GpuTimer.h"
#include <nlohmann/json.hpp>
#include <array>

namespace hrender
{
// J: bounded-work reconstruction experiment. It never changes photon tracing.
class SurfaceFluxField
{
public:
    SurfaceFluxField(ResourceManager::SharedPtr resources, uint32_t resolution, bool fractionalCoverage, uint32_t mode, bool terminal);
    void build(Falcor::RenderContext* context, const Falcor::ref<Falcor::Buffer>& beams,
               const Falcor::ref<Falcor::Buffer>& args, bool profile);
    void resolve(Falcor::RenderContext* context, const Falcor::ref<Falcor::Texture>& flux);
    const Falcor::ref<Falcor::Buffer>& accepted() const { return mpAccepted; }
    const Falcor::ref<Falcor::Buffer>& rejected() const { return mpRejected; }
    const Falcor::ref<Falcor::Buffer>& counters() const { return mpCounters; }
    const Falcor::ref<Falcor::Texture>& terminalFlux() const { return mpTerminalFlux; }
    const Falcor::ref<Falcor::Buffer>& fallbackArgs() const { return mpFieldArgs; }
    static constexpr uint32_t kClassifyArgsOffset = 36u;
    static constexpr uint32_t kMaskArgsOffset = 48u;
    static constexpr uint32_t kUpsampleArgsOffset = 64u;
    static constexpr uint32_t kReplayArgsOffset = 80u;
    static constexpr uint32_t kFallbackArgsBytes = 92u;
    static constexpr uint32_t kPartialTerminalMode = 16u;
    static constexpr uint32_t kRgbTerminalMode = 17u;
    void resolveTimers();
    nlohmann::ordered_json timings() const;
    nlohmann::ordered_json statistics(Falcor::RenderContext* context) const;
    uint64_t storageBytes() const;
private:
    void bind(const Falcor::ShaderVar& root) const;
    ResourceManager::SharedPtr mpResources;
    Falcor::ref<Falcor::Buffer> mpBeams, mpArgs, mpOwners, mpPlanes, mpCounters, mpAccepted, mpExpectedFlux, mpDifference, mpScratch, mpVerification;
    Falcor::ref<Falcor::Buffer> mpFieldArgs;
    Falcor::ref<Falcor::Buffer> mpInstanceBounds;
    Falcor::ref<Falcor::Buffer> mpPlaneTransforms, mpBeamSlots;
    Falcor::ref<Falcor::Buffer> mpLocalDensity;
    Falcor::ref<Falcor::Buffer> mpRejected;
    Falcor::ref<Falcor::ComputePass> mpResolveTerminal, mpPrepareFallback, mpCompactRejected;
    Falcor::ref<Falcor::ComputePass> mpGatherReceiverRange;
    Falcor::ref<Falcor::Buffer> mpReceiverMin, mpReceiverMax;
    Falcor::ref<Falcor::Texture> mpTerminalFlux;
    std::array<Falcor::ref<Falcor::ComputePass>, 8> mPasses;
    std::array<Falcor::ref<Falcor::GpuTimer>, 3> mTimers;
    uint32_t mResolution;
    bool mFractionalCoverage;
    bool mNativeAtomic = false;
    bool mWaveMerge = false;
    uint32_t mKernelBoxes;
    bool mIndexedBeams;
    bool mRgbTerminal;
    bool mProfile = false;
};
}
