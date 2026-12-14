#pragma once

#include "Falcor.h"
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace hrender
{
/** CPU-owned registry for the desktop pipeline. All GPU objects belong to the explicit device. */
class ResourceManager
{
public:
    using SharedPtr = std::shared_ptr<ResourceManager>;
    static constexpr const char* kOutputChannel = "PipelineOutput";
    static constexpr const char* kEnvironmentMap = "EnvironmentMap";
    static constexpr Falcor::ResourceBindFlags kDefaultFlags = Falcor::ResourceBindFlags::AllColorViews;
    static constexpr Falcor::ResourceBindFlags kDepthBufferFlags = Falcor::ResourceBindFlags::AllDepthViews;

    struct FrameState
    {
        Falcor::float4x4 inverseProjection = Falcor::float4x4::identity();
        Falcor::float4x4 inverseView = Falcor::float4x4::identity();
        Falcor::float4x4 viewProjection = Falcor::float4x4::identity();
        Falcor::float4x4 previousViewProjection = Falcor::float4x4::identity();
        uint64_t frameIndex = 0;
        bool historyValid = false;
    };

    struct TextureContract
    {
        std::string name;
        Falcor::ResourceFormat format;
        Falcor::ResourceBindFlags bindFlags;
        Falcor::int2 size = {-1, -1}; // Both -1: follow the desktop framebuffer. Otherwise fixed.
        Falcor::float4 clearColor = Falcor::float4(0.f);
    };

    ResourceManager(Falcor::ref<Falcor::Device> device, uint32_t width, uint32_t height);
    int32_t requestTextureResource(
        const std::string& name,
        Falcor::ResourceFormat format = Falcor::ResourceFormat::RGBA32Float,
        Falcor::ResourceBindFlags flags = kDefaultFlags,
        int32_t width = -1,
        int32_t height = -1
    );
    int32_t manageTextureResource(const std::string& name, const Falcor::ref<Falcor::Texture>& texture);
    void updateTextureSize(const std::string& name, int32_t width = -1, int32_t height = -1);
    void registerLegacyDesktopResources();
    void initializeResources();
    void resize(uint32_t width, uint32_t height);

    Falcor::ref<Falcor::Texture> getTexture(const std::string& name) const;
    Falcor::ref<Falcor::Texture> getTexture(int32_t index) const;
    int32_t getTextureIndex(const std::string& name) const;
    std::string getTextureName(int32_t index) const;
    uint32_t getTextureCount() const { return static_cast<uint32_t>(mTextures.size()); }
    const std::vector<TextureContract>& getTextureContracts() const { return mContracts; }

    void clearTexture(Falcor::RenderContext* context, const Falcor::ref<Falcor::Texture>& texture, const Falcor::float4& color) const;
    Falcor::ref<Falcor::Texture> getClearedTexture(Falcor::RenderContext* context, const std::string& name, const Falcor::float4& color);
    void clearAll(Falcor::RenderContext* context) const;
    Falcor::ref<Falcor::Fbo> createManagedFbo(const std::vector<std::string>& colors, const std::string& depth = "") const;
    Falcor::ref<Falcor::Fbo> createFbo(uint32_t width, uint32_t height, const std::vector<Falcor::ResourceFormat>& colors, bool depth = false) const;
    bool updateEnvironmentMap(Falcor::RenderContext* context, const std::filesystem::path& path);
    const std::filesystem::path& getEnvironmentMapName() const { return mEnvironmentPath; }

    Falcor::ref<Falcor::Buffer> createBuffer(
        size_t size,
        Falcor::ResourceBindFlags flags = Falcor::ResourceBindFlags::ShaderResource | Falcor::ResourceBindFlags::UnorderedAccess,
        Falcor::MemoryType memoryType = Falcor::MemoryType::DeviceLocal,
        const void* initialData = nullptr
    ) const;
    Falcor::ref<Falcor::Buffer> createStructuredBuffer(
        uint32_t stride,
        uint32_t count,
        Falcor::ResourceBindFlags flags = Falcor::ResourceBindFlags::ShaderResource | Falcor::ResourceBindFlags::UnorderedAccess,
        Falcor::MemoryType memoryType = Falcor::MemoryType::DeviceLocal,
        const void* initialData = nullptr,
        bool createCounter = false
    ) const;
    std::vector<uint8_t> readBuffer(Falcor::RenderContext* context, const Falcor::ref<Falcor::Buffer>& buffer, size_t offset = 0, size_t byteCount = 0) const;
    std::vector<uint8_t> readTexture(Falcor::RenderContext* context, const Falcor::ref<Falcor::Texture>& texture, uint32_t subresource = 0) const;

    void setScene(const Falcor::ref<Falcor::Scene>& scene);
    const Falcor::ref<Falcor::Scene>& getScene() const { return mpScene; }
    const Falcor::ref<Falcor::Device>& getDevice() const { return mpDevice; }
    void beginFrame(const Falcor::Camera& camera, uint64_t frameIndex, bool resetHistory = false);
    const FrameState& getFrameState() const { return mFrameState; }
    void invalidateHistory() { mHistoryPendingReset = true; }
    bool isInitialized() const { return mInitialized; }
    bool haveResourcesChanged() const { return mDirty; }
    void resetDirtyFlag() { mDirty = false; }
    uint32_t getWidth() const { return mWidth; }
    uint32_t getHeight() const { return mHeight; }
    Falcor::uint2 getScreenSize() const { return {mWidth, mHeight}; }
    void setCameraJitter(Falcor::float2 jitterPx, bool motionActive) { mCameraJitter = jitterPx; mMotionJitterActive = motionActive; }
    Falcor::float2 getCameraJitter() const { return mCameraJitter; }
    bool isMotionJitterActive() const { return mMotionJitterActive; }

private:
    Falcor::ref<Falcor::Texture> allocate(const TextureContract& contract) const;
    Falcor::ref<Falcor::Device> mpDevice;
    Falcor::ref<Falcor::Scene> mpScene;
    std::vector<TextureContract> mContracts;
    std::vector<Falcor::ref<Falcor::Texture>> mTextures;
    std::filesystem::path mEnvironmentPath;
    uint32_t mWidth;
    uint32_t mHeight;
    bool mInitialized = false;
    bool mDirty = true;
    bool mHaveFrame = false;
    bool mHistoryPendingReset = true;
    FrameState mFrameState;
    Falcor::float2 mCameraJitter = {0.f, 0.f};
    bool mMotionJitterActive = false;
};
} // namespace hrender
