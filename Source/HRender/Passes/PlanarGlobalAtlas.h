#pragma once
#include "Pipeline/ResourceManager.h"
#include <nlohmann/json.hpp>

namespace hrender
{
class PlanarGlobalAtlas
{
public:
    PlanarGlobalAtlas(ResourceManager::SharedPtr resources, bool smoothKernel, bool profile, bool generalPbr = false);
    void invalidate() { mDirty = true; }
    void prepare(Falcor::RenderContext* context);
    void clear(Falcor::RenderContext* context);
    void synchronize(Falcor::RenderContext* context);
    void resolve(Falcor::RenderContext* context);
    void bind(const Falcor::ShaderVar& vars) const;
    bool allReceiversMapped() const { return !mDirty && mAllMapped; }
    nlohmann::ordered_json statistics(Falcor::RenderContext* context) const;
    uint64_t storageBytes() const;

private:
    ResourceManager::SharedPtr mpResources;
    Falcor::ref<Falcor::ComputePass> mpPrepare, mpHorizontal, mpVertical;
    Falcor::ref<Falcor::Buffer> mpRanges, mpReady, mpState, mpFaces, mpCounts;
    Falcor::ref<Falcor::Buffer> mpFlux, mpDensityHorizontal;
    Falcor::ref<Falcor::Texture> mpDensity;
    Falcor::ref<Falcor::Sampler> mpSampler;
    uint32_t mInstances = 0u, mFaces = 0u;
    bool mDirty = true;
    bool mAllMapped = false;
    bool mProfile;
    bool mGeneralPbr = false;
};
}
