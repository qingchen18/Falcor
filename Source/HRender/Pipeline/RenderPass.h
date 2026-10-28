#pragma once

#include "ResourceManager.h"
#include <memory>
#include <string>
#include <utility>

namespace hrender
{
/** Application-owned pass interface. GPU programs/resources use Falcor::ref; this class uses std::shared_ptr. */
class RenderPass
{
public:
    explicit RenderPass(std::string name) : mName(std::move(name)) {}
    virtual ~RenderPass() = default;
    RenderPass(const RenderPass&) = delete;
    RenderPass& operator=(const RenderPass&) = delete;
    virtual bool initialize(Falcor::RenderContext* context, const ResourceManager::SharedPtr& resources);
    virtual void execute(Falcor::RenderContext* context) = 0;
    virtual void resize(uint32_t width, uint32_t height) { refresh(); }
    virtual void setScene(const Falcor::ref<Falcor::Scene>& scene) { mpScene = scene; refresh(); }
    virtual void refresh() { mRefreshRequested = true; }
    const std::string& getName() const { return mName; }
    bool isInitialized() const { return mInitialized; }
    bool isRefreshRequested() const { return mRefreshRequested; }

protected:
    void acknowledgeRefresh() { mRefreshRequested = false; }
    ResourceManager::SharedPtr mpResources;
    Falcor::ref<Falcor::Scene> mpScene;

private:
    std::string mName;
    bool mInitialized = false;
    bool mRefreshRequested = true;
};
} // namespace hrender
