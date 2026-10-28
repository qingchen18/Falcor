#include "PhotonAccelerationStructure.h"
#include "Core/Program/RtBindingTable.h"
#include <algorithm>
#include <stdexcept>

using namespace Falcor;

namespace hrender
{
namespace
{
uint64_t alignedSize(uint64_t size)
{
    return std::max(kAccelerationStructureByteAlignment,
        (size + kAccelerationStructureByteAlignment - 1) & ~(kAccelerationStructureByteAlignment - 1));
}

RtGeometryDesc geometryFor(const PhotonAccelerationStructure::PhotonInput& input)
{
    RtGeometryDesc geometry = {};
    geometry.type = RtGeometryType::ProcedurePrimitives;
    // A photon may contribute at most once to an any-hit collection query.
    geometry.flags = RtGeometryFlags::NoDuplicateAnyHitInvocation;
    geometry.content.proceduralAABBs = {input.count, input.aabbs->getGpuAddress(), PhotonAccelerationStructure::kAabbStride};
    return geometry;
}
} // namespace

PhotonAccelerationStructure::PhotonAccelerationStructure(ref<Device> device) : mpDevice(std::move(device))
{
    if (!mpDevice) throw std::invalid_argument("Photon AS requires a device.");
    if (!mpDevice->isFeatureSupported(Device::SupportedFeatures::Raytracing))
        throw std::invalid_argument("Photon AS requires ray tracing support.");
}

void PhotonAccelerationStructure::requireContext(RenderContext* context) const
{
    if (!context || context->getDevice() != mpDevice)
        throw std::invalid_argument("Photon AS requires a context on its device.");
}

void PhotonAccelerationStructure::validateInput(const PhotonInput& input, uint32_t slot) const
{
    const std::string prefix = "Photon AS slot " + std::to_string(slot) + ": ";
    if (input.count > input.capacity) throw std::out_of_range(prefix + "count exceeds capacity.");
    if (!input.aabbs)
    {
        if (input.capacity != 0) throw std::invalid_argument(prefix + "nonzero capacity requires an AABB buffer.");
        return;
    }
    if (input.aabbs->getDevice() != mpDevice) throw std::invalid_argument(prefix + "AABB buffer belongs to another device.");
    if (input.aabbs->getSize() < uint64_t(input.capacity) * kAabbStride)
        throw std::out_of_range(prefix + "AABB buffer is shorter than capacity * 24 bytes.");
    if (input.aabbs->getStructSize() != 0 && input.aabbs->getStructSize() != kAabbStride)
        throw std::invalid_argument(prefix + "AABB structured-buffer stride must be 24 bytes.");
    if (input.aabbs->getMemoryType() != MemoryType::DeviceLocal)
        throw std::invalid_argument(prefix + "AABB buffer must be device-local.");
    if (!is_set(input.aabbs->getBindFlags(), ResourceBindFlags::ShaderResource))
        throw std::invalid_argument(prefix + "AABB buffer requires ShaderResource binding.");
}

bool PhotonAccelerationStructure::needsStorage(const Storage& storage, const RtAccelerationStructurePrebuildInfo& info) const
{
    return !storage.object || !storage.result || !storage.scratch ||
        storage.result->getSize() < alignedSize(info.resultDataMaxSize) ||
        storage.scratch->getSize() < alignedSize(info.scratchDataSize);
}

void PhotonAccelerationStructure::allocateStorage(Storage& storage, RtAccelerationStructureKind kind,
    const RtAccelerationStructurePrebuildInfo& info, const std::string& name)
{
    if (info.resultDataMaxSize == 0) throw std::runtime_error("Photon AS prebuild returned zero result size.");
    if (!needsStorage(storage, info)) return;
    storage = {};
    storage.result = mpDevice->createBuffer(alignedSize(info.resultDataMaxSize), ResourceBindFlags::AccelerationStructure);
    storage.result->setName(name + " result");
    storage.scratch = mpDevice->createBuffer(alignedSize(info.scratchDataSize), ResourceBindFlags::UnorderedAccess);
    storage.scratch->setName(name + " scratch");
    RtAccelerationStructure::Desc desc;
    desc.setKind(kind).setBuffer(storage.result, 0, storage.result->getSize());
    storage.object = RtAccelerationStructure::create(mpDevice, desc);
}

void PhotonAccelerationStructure::recordBuild(RenderContext* context, Storage& storage,
    const RtAccelerationStructureBuildInputs& inputs)
{
    context->resourceBarrier(storage.result.get(), Resource::State::AccelerationStructure);
    context->resourceBarrier(storage.scratch.get(), Resource::State::UnorderedAccess);
    if (storage.built)
    {
        context->uavBarrier(storage.result.get());
        context->uavBarrier(storage.scratch.get());
    }
    RtAccelerationStructure::BuildDesc desc = {};
    desc.inputs = inputs;
    desc.dest = storage.object.get();
    desc.scratchData = storage.scratch->getGpuAddress();
    // Deliberately rebuild: photon count/order/position can all change per frame.
    context->buildAccelerationStructure(desc, 0, nullptr);
    context->uavBarrier(storage.result.get());
    storage.built = true;
}

void PhotonAccelerationStructure::build(RenderContext* context, const PhotonInput& caustic, const PhotonInput& global)
{
    requireContext(context);
    const std::array<PhotonInput, kSlotCount> inputs = {caustic, global};
    // Check both counts first: overflow never records commands or alters a valid AS.
    for (uint32_t i = 0; i < kSlotCount; ++i)
        if (inputs[i].count > inputs[i].capacity) throw std::out_of_range("Photon AS count exceeds capacity in slot " + std::to_string(i));
    for (uint32_t i = 0; i < kSlotCount; ++i) validateInput(inputs[i], i);

    std::array<RtGeometryDesc, kSlotCount> geometry = {};
    std::array<RtAccelerationStructureBuildInputs, kSlotCount> blasInputs = {};
    std::array<RtAccelerationStructurePrebuildInfo, kSlotCount> blasInfo = {};
    bool retireStorage = false;
    for (uint32_t i = 0; i < kSlotCount; ++i)
    {
        if (inputs[i].aabbs != mSlots[i].input.aabbs || inputs[i].capacity != mSlots[i].input.capacity)
            retireStorage = true;
        if (inputs[i].count == 0) continue;
        geometry[i] = geometryFor(inputs[i]);
        blasInputs[i].kind = RtAccelerationStructureKind::BottomLevel;
        blasInputs[i].flags = RtAccelerationStructureBuildFlags::PreferFastBuild;
        blasInputs[i].descCount = 1;
        blasInputs[i].geometryDescs = &geometry[i];
        blasInfo[i] = RtAccelerationStructure::getPrebuildInfo(mpDevice.get(), blasInputs[i]);
        retireStorage |= needsStorage(mSlots[i].storage, blasInfo[i]);
    }

    RtAccelerationStructureBuildInputs tlasInputs = {};
    tlasInputs.kind = RtAccelerationStructureKind::TopLevel;
    tlasInputs.flags = RtAccelerationStructureBuildFlags::PreferFastBuild;
    tlasInputs.descCount = kSlotCount;
    const auto tlasInfo = RtAccelerationStructure::getPrebuildInfo(mpDevice.get(), tlasInputs);
    retireStorage |= needsStorage(mTlas, tlasInfo);
    // Buffer/AS destruction is never allowed to race previous queued consumers.
    if (retireStorage && mBuildSerial != 0) context->submit(true);

    mValid = false;
    for (uint32_t i = 0; i < kSlotCount; ++i)
    {
        mSlots[i].input = inputs[i]; // Retain AABB resources across queued builds.
        if (inputs[i].count == 0) continue;
        allocateStorage(mSlots[i].storage, RtAccelerationStructureKind::BottomLevel, blasInfo[i], "Photon AS BLAS " + std::to_string(i));
        context->uavBarrier(inputs[i].aabbs.get());
        context->resourceBarrier(inputs[i].aabbs.get(), Resource::State::NonPixelShader);
        recordBuild(context, mSlots[i].storage, blasInputs[i]);
    }
    allocateStorage(mTlas, RtAccelerationStructureKind::TopLevel, tlasInfo, "Photon AS TLAS");

    std::array<RtInstanceDesc, kSlotCount> instances = {};
    for (uint32_t i = 0; i < kSlotCount; ++i)
    {
        // RtInstanceDesc::setTransform() is not exported by the Falcor9 DLL.
        // Use the public POD transform fields; photons already live in world space.
        instances[i].transform[0][0] = 1.f;
        instances[i].transform[1][1] = 1.f;
        instances[i].transform[2][2] = 1.f;
        instances[i].instanceID = i;
        instances[i].instanceContributionToHitGroupIndex = 0;
        instances[i].flags = RtGeometryInstanceFlags::None;
        // Null BLAS references are inactive instances; never compact the slots.
        instances[i].instanceMask = inputs[i].count == 0 ? 0 : i + 1;
        instances[i].accelerationStructure = inputs[i].count == 0 ? 0 : mSlots[i].storage.object->getGpuAddress();
    }
    if (!mpInstanceDescs)
    {
        mpInstanceDescs = mpDevice->createBuffer(sizeof(instances), ResourceBindFlags::None);
        mpInstanceDescs->setName("Photon AS instance descriptions");
    }
    // Device-local upload records a copy, avoiding overwriting CPU upload memory
    // while an earlier TLAS build is still reading the same descriptions.
    context->updateBuffer(mpInstanceDescs.get(), instances.data(), 0, sizeof(instances));
    context->resourceBarrier(mpInstanceDescs.get(), Resource::State::NonPixelShader);
    tlasInputs.instanceDescs = mpInstanceDescs->getGpuAddress();
    recordBuild(context, mTlas, tlasInputs);
    mCounts = {caustic.count, global.count};
    ++mBuildSerial;
    mValid = true;
}

const ref<RtAccelerationStructure>& PhotonAccelerationStructure::getTlas() const
{
    if (!mValid) throw std::logic_error("Photon AS has no successfully recorded build.");
    return mTlas.object;
}

PhotonAccelerationStructure::ProbeResult PhotonAccelerationStructure::runProbe(RenderContext* context) const
{
    requireContext(context);
    PhotonAccelerationStructure probe(mpDevice);
    ProbeResult result;
    // CPU float arrays have exactly the DXR/Vulkan 24-byte procedural AABB layout.
    struct ProbeAabb { float minX, minY, minZ, maxX, maxY, maxZ; };
    static_assert(sizeof(ProbeAabb) == kAabbStride);
    static_assert(sizeof(uint4) == 16);
    const std::array<ProbeAabb, 3> caustic = {{{-0.25f, -0.25f, 0.f, 0.25f, 0.25f, 0.5f},
        {2.75f, -0.25f, 0.f, 3.25f, 0.25f, 0.5f}, {5.75f, -0.25f, 0.f, 6.25f, 0.25f, 0.5f}}};
    auto global = caustic;
    for (auto& aabb : global) { aabb.minZ += 2.f; aabb.maxZ += 2.f; }
    const auto createAabbs = [this](const std::array<ProbeAabb, 3>& data, uint32_t capacity)
    {
        return mpDevice->createStructuredBuffer(kAabbStride, capacity,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess, MemoryType::DeviceLocal, data.data());
    };
    auto causticBuffer = createAabbs(caustic, 2);
    auto globalBuffer = createAabbs(global, 2);
    auto output = mpDevice->createStructuredBuffer(sizeof(uint4), 9);
    ProgramDesc desc;
    desc.addShaderLibrary("HRender/Shaders/PhotonAsProbe.rt.slang");
    desc.setMaxTraceRecursionDepth(1).setMaxPayloadSize(sizeof(uint4)).setMaxAttributeSize(8);
    auto sbt = RtBindingTable::create(1, 1, 1);
    sbt->setRayGen(desc.addRayGen("rayGen"));
    sbt->setMiss(0, desc.addMiss("miss"));
    sbt->setHitGroup(0, 0, desc.addHitGroup("closestHit", "", "intersection"));
    auto program = Program::create(mpDevice, desc);
    auto vars = RtProgramVars::create(mpDevice, program, sbt);
    const auto run = [&](const std::string& name, const PhotonInput& c, const PhotonInput& g)
    {
        probe.build(context, c, g);
        auto root = vars->getRootVar();
        root["gPhotonAS"].setAccelerationStructure(probe.getTlas());
        root["gOutput"] = output;
        // Reflection still requires legal buffer bindings for inactive slots.
        root["gAabbs"][0] = c.aabbs ? c.aabbs : causticBuffer;
        root["gAabbs"][1] = g.aabbs ? g.aabbs : globalBuffer;
        context->raytrace(program.get(), vars.get(), 9, 1, 1);
        ProbeCase item;
        item.name = name;
        context->readBuffer(output.get(), item.hits.data(), 0, sizeof(item.hits));
        item.passed = true;
        for (uint32_t ray = 0; ray < 9; ++ray)
        {
            const uint32_t mask = ray / 3 + 1;
            const uint32_t primitive = ray % 3;
            const bool hitC = (mask & 1) && primitive < c.count;
            const bool hitG = (mask & 2) && primitive < g.count;
            const uint32_t slot = hitC ? 0 : 1;
            const auto& actual = item.hits[ray];
            const bool hit = hitC || hitG;
            item.passed &= actual.x == uint32_t(hit) && (!hit || (actual.y == slot && actual.z == slot && actual.w == primitive));
        }
        result.cases.push_back(std::move(item));
    };
    run("both-classes", {causticBuffer, 2, 2}, {globalBuffer, 2, 2});
    const auto serialBeforeOverflow = probe.getBuildSerial();
    try { probe.build(context, {causticBuffer, 3, 2}, {globalBuffer, 2, 2}); }
    catch (const std::out_of_range&) { result.overflowRejected = probe.isValid() && probe.getBuildSerial() == serialBeforeOverflow; }
    run("caustic-only", {causticBuffer, 2, 2}, {});
    run("global-only-preserves-instance-index-1", {}, {globalBuffer, 2, 2});
    run("both-empty-inactive-instances", {}, {});
    // Replace both producer buffers and increase capacity, exercising lifetime
    // synchronization, fresh prebuild queries, and primitive order after growth.
    auto largerCaustic = createAabbs(caustic, 3);
    auto largerGlobal = createAabbs(global, 3);
    run("capacity-growth", {largerCaustic, 3, 3}, {largerGlobal, 3, 3});
    run("same-storage-rebuild", {largerCaustic, 3, 3}, {largerGlobal, 3, 3});
    result.passed = result.overflowRejected && std::all_of(result.cases.begin(), result.cases.end(), [](const ProbeCase& item) { return item.passed; });
    return result;
}
} // namespace hrender
