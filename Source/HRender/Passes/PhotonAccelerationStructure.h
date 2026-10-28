#pragma once

#include "Falcor.h"
#include "Core/API/RtAccelerationStructure.h"
#include <array>
#include <string>
#include <vector>

namespace hrender
{
/** Owns the device, AABB references, AS objects, backing buffers, and build scratch.
 * Slot 0 is caustic (instance ID 0, mask 1), slot 1 is global (ID 1, mask 2).
 * Each BLAS has exactly one geometry. PrimitiveIndex() is the input AABB index.
 * Both TLAS slots remain present when a photon class is empty, so InstanceIndex()
 * continues to agree with InstanceID(). An empty slot is an inactive instance.
 */
class PhotonAccelerationStructure
{
public:
    static constexpr uint32_t kAabbStride = 24;
    static constexpr uint32_t kSlotCount = 2;

    struct PhotonInput
    {
        Falcor::ref<Falcor::Buffer> aabbs;
        uint32_t count = 0;
        uint32_t capacity = 0;
    };

    struct ProbeCase
    {
        std::string name;
        // Nine rays: masks 1/2/3, then AABB indices 0/1/2 for each mask.
        // Each uint4 is {hit, InstanceIndex, InstanceID, PrimitiveIndex}.
        std::array<Falcor::uint4, 9> hits;
        bool passed = false;
    };

    struct ProbeResult
    {
        std::vector<ProbeCase> cases;
        bool overflowRejected = false;
        bool passed = false;
    };

    explicit PhotonAccelerationStructure(Falcor::ref<Falcor::Device> device);

    /** Rebuild on the supplied context after the producer has written the AABBs.
     * count > capacity, a short/wrong-device buffer, and a wrong stride fail before
     * any GPU command or state mutation. GPU producer counters must be read back
     * and checked by the caller; this class does not silently clamp counts.
     * Buffer replacement/capacity growth waits for pending work before retiring
     * storage. Ordinary same-storage rebuilds use GPU barriers, without CPU waits.
     * Use the same graphics queue/context for producers, builds, and consumers.
     */
    void build(Falcor::RenderContext* context, const PhotonInput& caustic, const PhotonInput& global);
    const Falcor::ref<Falcor::RtAccelerationStructure>& getTlas() const;
    std::array<uint32_t, kSlotCount> getCounts() const { return mCounts; }
    bool hasPhotons() const { return mCounts[0] != 0 || mCounts[1] != 0; }
    bool isValid() const { return mValid; }
    uint64_t getBuildSerial() const { return mBuildSerial; }

    /** Synchronous diagnostic using independent AS storage and known AABBs.
     * Does not replace this object's photon inputs. Throws on GPU/API errors;
     * passed is true only when actual readback and every CPU comparison pass.
     */
    ProbeResult runProbe(Falcor::RenderContext* context) const;

private:
    struct Storage
    {
        Falcor::ref<Falcor::Buffer> result;
        Falcor::ref<Falcor::Buffer> scratch;
        Falcor::ref<Falcor::RtAccelerationStructure> object;
        bool built = false;
    };
    struct Slot
    {
        PhotonInput input;
        Storage storage;
    };

    void requireContext(Falcor::RenderContext* context) const;
    void validateInput(const PhotonInput& input, uint32_t slot) const;
    bool needsStorage(const Storage& storage, const Falcor::RtAccelerationStructurePrebuildInfo& info) const;
    void allocateStorage(Storage& storage, Falcor::RtAccelerationStructureKind kind,
                         const Falcor::RtAccelerationStructurePrebuildInfo& info, const std::string& name);
    void recordBuild(Falcor::RenderContext* context, Storage& storage,
                     const Falcor::RtAccelerationStructureBuildInputs& inputs);

    Falcor::ref<Falcor::Device> mpDevice;
    std::array<Slot, kSlotCount> mSlots;
    Storage mTlas;
    Falcor::ref<Falcor::Buffer> mpInstanceDescs;
    std::array<uint32_t, kSlotCount> mCounts = {};
    bool mValid = false;
    uint64_t mBuildSerial = 0;
};
} // namespace hrender
