#include "RenderPass.h"

namespace hrender
{
bool RenderPass::initialize(Falcor::RenderContext* context, const ResourceManager::SharedPtr& resources)
{
    if (!context || !resources || mInitialized) return false;
    mpResources = resources;
    mpScene = resources->getScene();
    mInitialized = true;
    refresh();
    return true;
}
} // namespace hrender
