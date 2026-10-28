// Independent hardware diagnostic: no Scene or application pipeline dependency.
struct ProbeAabb
{
    float3 minimum;
    float3 maximum;
};
struct ProbePayload
{
    uint4 value;
};
struct ProbeAttributes
{
    float2 unused;
};

RaytracingAccelerationStructure gPhotonAS;
StructuredBuffer<ProbeAabb> gAabbs[2];
RWStructuredBuffer<uint4> gOutput;

[shader("raygeneration")]
void rayGen()
{
    uint index = DispatchRaysIndex().x;
    RayDesc ray;
    ray.Origin = float3(3.f * (index % 3), 0.f, -2.f);
    ray.Direction = float3(0.f, 0.f, 1.f);
    ray.TMin = 0.f;
    ray.TMax = 20.f;
    ProbePayload payload;
    payload.value = uint4(0, 0xffffffff, 0xffffffff, 0xffffffff);
    // Every instance uses hit-group contribution 0, each BLAS has geometry 0.
    TraceRay(gPhotonAS, RAY_FLAG_NONE, index / 3 + 1, 0, 1, 0, ray, payload);
    gOutput[index] = payload.value;
}

[shader("miss")]
void miss(inout ProbePayload payload)
{
    payload.value = uint4(0, 0xffffffff, 0xffffffff, 0xffffffff);
}

[shader("intersection")]
void intersection()
{
    ProbeAabb aabb = gAabbs[InstanceIndex()][PrimitiveIndex()];
    // Probe rays travel along +Z. Explicitly check the CPU-specified box before
    // reporting its front face; do not depend on a triangle intersection shader.
    float3 origin = ObjectRayOrigin();
    if (origin.x < aabb.minimum.x || origin.x > aabb.maximum.x ||
        origin.y < aabb.minimum.y || origin.y > aabb.maximum.y) return;
    float t = (aabb.minimum.z - origin.z) / ObjectRayDirection().z;
    ProbeAttributes attributes;
    attributes.unused = float2(0.f);
    if (t >= RayTMin() && t <= RayTCurrent()) ReportHit(t, 0, attributes);
}

[shader("closesthit")]
void closestHit(inout ProbePayload payload, ProbeAttributes attributes)
{
    payload.value = uint4(1, InstanceIndex(), InstanceID(), PrimitiveIndex());
}
