#include "RenderingPipeline.h"
#include <algorithm>

namespace hrender
{
void RenderingPipeline::addPass(const std::shared_ptr<RenderPass>& pass, Falcor::RenderContext* context)
{
    if (!pass || !pass->initialize(context, mpResources)) FALCOR_THROW("Failed to initialize desktop pass");
    pass->setScene(mpResources->getScene());
    mPasses.push_back(pass);
    mTimers.push_back(Falcor::GpuTimer::create(mpResources->getDevice()));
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
    for (size_t i = 0; i < mPasses.size(); ++i)
    {
        const auto& pass = mPasses[i];
        if (!pass->isInitialized()) FALCOR_THROW("Desktop pass '{}' is not initialized", pass->getName());
        if (mProfilingEnabled) mTimers[i]->begin();
        pass->execute(context);
        if (mProfilingEnabled) mTimers[i]->end();
    }
    if (mProfilingEnabled)
    {
        // Benchmark mode only: one synchronization after all passes, never per pass.
        for (const auto& timer : mTimers) timer->resolve();
        context->submit(true);
        FrameTiming timing;
        timing.frame = frameIndex + 1;
        for (size_t i = 0; i < mPasses.size(); ++i)
        {
            const double milliseconds = mTimers[i]->getElapsedTime();
            timing.passes.emplace_back(mPasses[i]->getName(), milliseconds);
            timing.totalMs += milliseconds;
        }
        if (mFrameTimings.size() < 10000) mFrameTimings.push_back(std::move(timing));
    }
    mpResources->resetDirtyFlag();
}
} // namespace hrender
