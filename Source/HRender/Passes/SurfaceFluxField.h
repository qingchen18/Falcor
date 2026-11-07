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
    SurfaceFluxField(ResourceManager::SharedPtr resources, uint32_t resolution);
    void build(Falcor::RenderContext* context, const Falcor::ref<Falcor::Buffer>& beams,
               const Falcor::ref<Falcor::Buffer>& args, bool profile);
    void resolve(Falcor::RenderContext* context, const Falcor::ref<Falcor::Texture>& flux);
    const Falcor::ref<Falcor::Buffer>& accepted() const { return mpAccepted; }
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
    std::array<Falcor::ref<Falcor::ComputePass>, 8> mPasses;
    std::array<Falcor::ref<Falcor::GpuTimer>, 3> mTimers;
    uint32_t mResolution;
    bool mProfile = false;
};
}
