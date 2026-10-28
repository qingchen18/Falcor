#include "RenderingPipeline.h"
#include <algorithm>

namespace hrender
{
void RenderingPipeline::addPass(const std::shared_ptr<RenderPass>& pass, Falcor::RenderContext* context)
{
    if (!pass || !pass->initialize(context, mpResources)) FALCOR_THROW("Failed to initialize desktop pass");
    pass->setScene(mpResources->getScene());
    mPasses.push_back(pass);
}
void RenderingPipeline::setScene(const Falcor::ref<Falcor::Scene>& scene)
{
    mpResources->setScene(scene);
    for (const auto& pass : mPasses) pass->setScene(scene);
}
void RenderingPipeline::resize(uint32_t width, uint32_t height)
{
    mpResources->resize(width, height);
    for (const auto& pass : mPasses) pass->resize(width, height);
}
void RenderingPipeline::execute(Falcor::RenderContext* context, uint64_t frameIndex)
{
    if (std::any_of(mPasses.begin(), mPasses.end(), [](const auto& pass) { return pass->isRefreshRequested(); }))
        mpResources->invalidateHistory();
    if (const auto& scene = mpResources->getScene()) mpResources->beginFrame(*scene->getCamera(), frameIndex);
    for (const auto& pass : mPasses)
    {
        if (!pass->isInitialized()) FALCOR_THROW("Desktop pass '{}' is not initialized", pass->getName());
        pass->execute(context);
    }
    mpResources->resetDirtyFlag();
}
} // namespace hrender
