#pragma once
#include "RenderPass.h"
#include <vector>

namespace hrender
{
// Application-owned, single-camera pass scheduling. No RenderGraph or stereo state.
class RenderingPipeline
{
public:
    explicit RenderingPipeline(ResourceManager::SharedPtr resources) : mpResources(std::move(resources)) {}
    void addPass(const std::shared_ptr<RenderPass>& pass, Falcor::RenderContext* context);
    void setScene(const Falcor::ref<Falcor::Scene>& scene);
    void resize(uint32_t width, uint32_t height);
    void execute(Falcor::RenderContext* context, uint64_t frameIndex);
    size_t getPassCount() const { return mPasses.size(); }
private:
    ResourceManager::SharedPtr mpResources;
    std::vector<std::shared_ptr<RenderPass>> mPasses;
};
} // namespace hrender
