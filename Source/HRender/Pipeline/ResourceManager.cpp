#include "ResourceManager.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

using namespace Falcor;

namespace hrender
{
namespace
{
int2 normalizedSize(int32_t width, int32_t height)
{
    if (width < 0 || height < 0) return {-1, -1};
    if (width == 0 || height == 0) throw std::invalid_argument("Texture dimensions must be positive or -1.");
    return {width, height};
}

void requireContext(RenderContext* context)
{
    if (!context) throw std::invalid_argument("A render context is required.");
}
} // namespace

ResourceManager::ResourceManager(ref<Device> device, uint32_t width, uint32_t height)
    : mpDevice(std::move(device)), mWidth(width), mHeight(height)
{
    if (!mpDevice) throw std::invalid_argument("ResourceManager requires an explicit Falcor device.");
}

int32_t ResourceManager::getTextureIndex(const std::string& name) const
{
    for (size_t i = 0; i < mContracts.size(); ++i)
        if (mContracts[i].name == name) return static_cast<int32_t>(i);
    return -1;
}

int32_t ResourceManager::requestTextureResource(const std::string& name, ResourceFormat format, ResourceBindFlags flags, int32_t width, int32_t height)
{
    if (name.empty()) throw std::invalid_argument("Texture channel name is empty.");
    const auto size = normalizedSize(width, height);
    const auto existing = getTextureIndex(name);
    if (existing >= 0)
    {
        const auto& contract = mContracts[existing];
        if (contract.format != format || any(contract.size != size) || (contract.bindFlags & flags) != flags) return -1;
        return existing;
    }
    TextureContract contract{name, format, flags, size, float4(0.f)};
    auto texture = mInitialized ? allocate(contract) : nullptr;
    mContracts.push_back(std::move(contract));
    mTextures.push_back(std::move(texture));
    mDirty = true;
    return static_cast<int32_t>(mTextures.size() - 1);
}

ref<Texture> ResourceManager::allocate(const TextureContract& contract) const
{
    const auto width = contract.size.x < 0 ? mWidth : static_cast<uint32_t>(contract.size.x);
    const auto height = contract.size.y < 0 ? mHeight : static_cast<uint32_t>(contract.size.y);
    if (width == 0 || height == 0) return nullptr; // Minimized window: defer allocation until a nonzero resize.
    auto texture = mpDevice->createTexture2D(width, height, contract.format, 1, 1, nullptr, contract.bindFlags);
    texture->setName("HRender." + contract.name);
    return texture;
}

int32_t ResourceManager::manageTextureResource(const std::string& name, const ref<Texture>& texture)
{
    if (name.empty() || !texture) throw std::invalid_argument("Managed texture requires a name and a texture.");
    if (texture->getDevice() != mpDevice) throw std::invalid_argument("Cannot share a texture from a different device.");
    if (texture->getType() != Resource::Type::Texture2D || texture->getArraySize() != 1 || texture->getSampleCount() != 1)
        throw std::invalid_argument("Managed channels must be single-sample, single-slice 2D textures.");
    auto index = getTextureIndex(name);
    TextureContract contract{name, texture->getFormat(), texture->getBindFlags(), int2(texture->getWidth(), texture->getHeight()), float4(0.f)};
    if (index < 0)
    {
        index = static_cast<int32_t>(mTextures.size());
        mContracts.push_back(std::move(contract));
        mTextures.push_back(texture);
    }
    else
    {
        mContracts[index] = std::move(contract);
        mTextures[index] = texture;
    }
    mDirty = true;
    return index;
}

void ResourceManager::initializeResources()
{
    for (size_t i = 0; i < mTextures.size(); ++i)
        if (!mTextures[i]) mTextures[i] = allocate(mContracts[i]);
    mInitialized = true;
    mDirty = true;
}

void ResourceManager::resize(uint32_t width, uint32_t height)
{
    if (width == mWidth && height == mHeight) return;
    mWidth = width;
    mHeight = height;
    invalidateHistory();
    if (width == 0 || height == 0) return;
    if (!mInitialized) { initializeResources(); return; }
    for (size_t i = 0; i < mTextures.size(); ++i)
        if (mContracts[i].size.x < 0) mTextures[i] = allocate(mContracts[i]);
    mDirty = true;
}

void ResourceManager::updateTextureSize(const std::string& name, int32_t width, int32_t height)
{
    const auto index = getTextureIndex(name);
    if (index < 0) throw std::invalid_argument("Unknown texture channel: " + name);
    const auto size = normalizedSize(width, height);
    if (all(mContracts[index].size == size)) return;
    auto contract = mContracts[index];
    contract.size = size;
    auto replacement = mInitialized ? allocate(contract) : nullptr;
    mContracts[index] = std::move(contract);
    mTextures[index] = std::move(replacement);
    mDirty = true;
    invalidateHistory();
}

ref<Texture> ResourceManager::getTexture(const std::string& name) const { return getTexture(getTextureIndex(name)); }
ref<Texture> ResourceManager::getTexture(int32_t index) const
{
    return index < 0 || static_cast<size_t>(index) >= mTextures.size() ? nullptr : mTextures[index];
}
std::string ResourceManager::getTextureName(int32_t index) const
{
    return index < 0 || static_cast<size_t>(index) >= mContracts.size() ? "" : mContracts[index].name;
}

void ResourceManager::clearTexture(RenderContext* context, const ref<Texture>& texture, const float4& color) const
{
    requireContext(context);
    if (!texture) throw std::invalid_argument("Cannot clear an absent texture.");
    if (texture->getDevice() != mpDevice) throw std::invalid_argument("Cannot clear a texture from a different device.");
    const auto type = getFormatType(texture->getFormat());
    if (type == FormatType::Uint || type == FormatType::Sint)
    {
        if ((texture->getBindFlags() & ResourceBindFlags::UnorderedAccess) == ResourceBindFlags::None)
            throw std::invalid_argument("Integer clear requires an unordered-access view.");
        uint4 value;
        for (uint32_t i = 0; i < 4; ++i)
        {
            if (!std::isfinite(color[i]) || color[i] != 0.f)
                throw std::invalid_argument("Use explicit typed UAV clears for nonzero integer values.");
            value[i] = 0;
        }
        context->clearUAV(texture->getUAV().get(), value);
    }
    else context->clearTexture(texture.get(), color);
}

ref<Texture> ResourceManager::getClearedTexture(RenderContext* context, const std::string& name, const float4& color)
{
    auto texture = getTexture(name);
    clearTexture(context, texture, color);
    return texture;
}

void ResourceManager::clearAll(RenderContext* context) const
{
    for (size_t i = 0; i < mTextures.size(); ++i)
        if (mTextures[i] && ((mContracts[i].bindFlags & (ResourceBindFlags::RenderTarget | ResourceBindFlags::UnorderedAccess | ResourceBindFlags::DepthStencil)) != ResourceBindFlags::None))
            clearTexture(context, mTextures[i], mContracts[i].clearColor);
}

ref<Fbo> ResourceManager::createManagedFbo(const std::vector<std::string>& colors, const std::string& depth) const
{
    if (colors.size() > Fbo::getMaxColorTargetCount()) throw std::invalid_argument("Too many color targets.");
    auto fbo = Fbo::create(mpDevice);
    uint2 dimensions(0);
    bool attached = false;
    auto checkDimensions = [&dimensions](const ref<Texture>& texture)
    {
        const uint2 size(texture->getWidth(), texture->getHeight());
        if (dimensions.x != 0 && any(dimensions != size)) throw std::invalid_argument("Framebuffer target dimensions differ.");
        dimensions = size;
    };
    for (uint32_t i = 0; i < colors.size(); ++i)
    {
        if (colors[i].empty()) continue;
        auto texture = getTexture(colors[i]);
        if (!texture || isDepthStencilFormat(texture->getFormat()) || (texture->getBindFlags() & ResourceBindFlags::RenderTarget) == ResourceBindFlags::None)
            throw std::invalid_argument("Invalid color target: " + colors[i]);
        checkDimensions(texture);
        fbo->attachColorTarget(texture, i);
        attached = true;
    }
    if (!depth.empty())
    {
        auto texture = getTexture(depth);
        if (!texture || !isDepthStencilFormat(texture->getFormat()) || (texture->getBindFlags() & ResourceBindFlags::DepthStencil) == ResourceBindFlags::None)
            throw std::invalid_argument("Invalid depth target: " + depth);
        checkDimensions(texture);
        fbo->attachDepthStencilTarget(texture);
        attached = true;
    }
    if (!attached) throw std::invalid_argument("Framebuffer has no attachments.");
    return fbo;
}

ref<Fbo> ResourceManager::createFbo(uint32_t width, uint32_t height, const std::vector<ResourceFormat>& colors, bool depth) const
{
    if (colors.size() > Fbo::getMaxColorTargetCount()) throw std::invalid_argument("Too many color targets.");
    Fbo::Desc desc;
    for (uint32_t i = 0; i < colors.size(); ++i) desc.setColorTarget(i, colors[i], true);
    if (depth) desc.setDepthStencilTarget(ResourceFormat::D32FloatS8Uint);
    return Fbo::create2D(mpDevice, width, height, desc);
}

bool ResourceManager::updateEnvironmentMap(RenderContext* context, const std::filesystem::path& path)
{
    ref<Texture> replacement;
    if (path.empty() || path == "Black")
    {
        requireContext(context);
        replacement = mpDevice->createTexture2D(128, 128, ResourceFormat::RGBA32Float, 1, 1, nullptr, kDefaultFlags);
        clearTexture(context, replacement, path.empty() ? float4(0.5f, 0.5f, 0.8f, 1.f) : float4(0.f, 0.f, 0.f, 1.f));
    }
    else
    {
        replacement = Texture::createFromFile(mpDevice, path, false, false);
        if (!replacement) return false; // Keep the previous environment on a failed load.
    }
    manageTextureResource(kEnvironmentMap, replacement);
    mEnvironmentPath = path;
    invalidateHistory();
    return true;
}

ref<Buffer> ResourceManager::createBuffer(size_t size, ResourceBindFlags flags, MemoryType memoryType, const void* initialData) const
{
    if (size == 0) throw std::invalid_argument("A buffer must contain at least one byte.");
    return mpDevice->createBuffer(size, flags, memoryType, initialData);
}

ref<Buffer> ResourceManager::createStructuredBuffer(uint32_t stride, uint32_t count, ResourceBindFlags flags, MemoryType memoryType, const void* initialData, bool createCounter) const
{
    if (stride == 0 || count == 0) throw std::invalid_argument("Structured buffer stride and count must be nonzero.");
    return mpDevice->createStructuredBuffer(stride, count, flags, memoryType, initialData, createCounter);
}

std::vector<uint8_t> ResourceManager::readBuffer(RenderContext* context, const ref<Buffer>& buffer, size_t offset, size_t byteCount) const
{
    requireContext(context);
    if (!buffer || buffer->getDevice() != mpDevice) throw std::invalid_argument("Readback requires a buffer on the registry device.");
    if (offset > buffer->getSize()) throw std::out_of_range("Buffer readback offset.");
    if (byteCount == 0) byteCount = buffer->getSize() - offset;
    if (byteCount > buffer->getSize() - offset) throw std::out_of_range("Buffer readback size.");
    std::vector<uint8_t> result(byteCount);
    if (byteCount != 0) context->readBuffer(buffer.get(), result.data(), offset, byteCount);
    return result;
}

std::vector<uint8_t> ResourceManager::readTexture(RenderContext* context, const ref<Texture>& texture, uint32_t subresource) const
{
    requireContext(context);
    if (!texture || texture->getDevice() != mpDevice) throw std::invalid_argument("Readback requires a texture on the registry device.");
    if (subresource >= texture->getArraySize() * texture->getMipCount()) throw std::out_of_range("Texture readback subresource.");
    return context->readTextureSubresource(texture.get(), subresource);
}

void ResourceManager::setScene(const ref<Scene>& scene)
{
    if (scene && scene->getDevice() != mpDevice) throw std::invalid_argument("Scene belongs to another device.");
    mpScene = scene;
    invalidateHistory();
}

void ResourceManager::beginFrame(const Camera& camera, uint64_t frameIndex, bool resetHistory)
{
    // Scene's CameraPropertiesChanged also contains the benign History/Jitter
    // bookkeeping flags. Reset only for actual optical changes.
    const auto optics = Camera::Changes::Frustum | Camera::Changes::Aperture | Camera::Changes::Exposure | Camera::Changes::FocalDistance;
    if (is_set(camera.getChanges(), optics)) mHistoryPendingReset = true;
    const auto current = camera.getViewProjMatrix();
    const bool valid = mHaveFrame && !mHistoryPendingReset && !resetHistory && frameIndex == mFrameState.frameIndex + 1;
    mFrameState.previousViewProjection = valid ? mFrameState.viewProjection : current;
    mFrameState.viewProjection = current;
    mFrameState.inverseProjection = inverse(camera.getProjMatrix());
    mFrameState.inverseView = inverse(camera.getViewMatrix());
    mFrameState.frameIndex = frameIndex;
    mFrameState.historyValid = valid;
    mHaveFrame = true;
    mHistoryPendingReset = false;
}

void ResourceManager::registerLegacyDesktopResources()
{
    const auto add = [this](const char* name, ResourceFormat format, float4 clear = float4(0.f), ResourceBindFlags flags = kDefaultFlags)
    {
        const auto index = requestTextureResource(name, format, flags);
        if (index < 0) throw std::runtime_error(std::string("Conflicting legacy texture contract: ") + name);
        mContracts[index].clearColor = clear;
    };
    add(kOutputChannel, ResourceFormat::RGBA32Float);
    add("gDiffuseDepth", ResourceFormat::RGBA32Float, float4(0.f, 0.f, 0.f, 1.f));
    add("gVBuffer", ResourceFormat::RGBA32Uint);
    for (const char* name : {"gViewWorld", "gThp", "gEmissive", "gPosW", "gNormalWRoughnessMaterialID", "gDiffuseRadianceHitDist", "SVGF_NormalW"})
        add(name, ResourceFormat::RGBA32Float);
    add("gLinDepth", ResourceFormat::R32Float);
    add("gMVec", ResourceFormat::RG32Float);
    add("SVGF_NormalFwidth", ResourceFormat::RG32Float);
    add("gRayMask", ResourceFormat::R8Uint);
    for (const char* name : {"gRadiance2x", "gRadiance4x", "gRadiance8x", "gSpecularRadianceHitDist", "gPhotonImage", "gPhotonRadiance", "gPhotonRadianceFinal", "gFilteredImage", "finalOutput"})
        add(name, ResourceFormat::RGBA32Float);
    add("filteredDiffuseRadianceHitDist", ResourceFormat::RGBA16Float);
    add("filteredSpecularRadianceHitDist", ResourceFormat::RGBA16Float);
    add("reflectionMvec", ResourceFormat::RG16Float);
    add("deltaMvec", ResourceFormat::RG16Float);
    add("SVGF_filteredImage", ResourceFormat::RGBA32Float);
    add("SVGF_Previous Linear Z and Packed Normal", ResourceFormat::RGBA32Float, float4(0.f), ResourceBindFlags::RenderTarget | ResourceBindFlags::ShaderResource);
}
} // namespace hrender
