cbuffer PerFrame
{
    uint2 screenDim; uint gSecondLayer;
#if HRENDER_SURFACE_FLUX
    float gPixelAreaScale;
    float3 gCameraPosition;
    float4x4 gViewProjection;
#endif
};
#if HRENDER_SURFACE_FLUX
Texture2D<float4> gReceiverPosition;
Texture2D<float4> gReceiverNormal;

float receiverPixelArea(uint2 pixel)
{
    float4 normal = gReceiverNormal[pixel];
    if (normal.w <= 0.f) return 0.f;
    float3 position = gReceiverPosition[pixel].xyz;
    float z = mul(gViewProjection, float4(position, 1.f)).w;
    float planeDistance = abs(dot(normal.xyz, position - gCameraPosition));
    // 透视映射到局部切平面的精确微分 Jacobian。normal.xyz 是单位几何法线。
    // A = (2/(P00*W))*(2/(P11*H))*z^3/abs(dot(n,p-camera))。
    // 不增加角点射线，也不将保守足迹的对角线平方误当作面积。
    if (!(z > 0.f) || !(planeDistance > 1e-12f)) return 0.f;
    float area = gPixelAreaScale * z * z * z / planeDistance;
    return isfinite(area) && area > 0.f ? area : 0.f;
}
#endif
ByteAddressBuffer gFluxBits;
ByteAddressBuffer gSecondaryFluxBits;
RWTexture2D<float4> gPhotonRadiance;
RWTexture2D<float4> gSecondaryFlux;
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= screenDim)) return;
    uint address = (id.y * screenDim.x + id.x) * 12u;
    // C1 复用既有 alpha 存世界面积；对照仍使用原来的常数一。
#if HRENDER_SURFACE_FLUX
    gPhotonRadiance[id.xy] = float4(asfloat(gFluxBits.Load3(address)), receiverPixelArea(id.xy));
#else
    gPhotonRadiance[id.xy] = float4(asfloat(gFluxBits.Load3(address)), 1.f);
#endif
    if (gSecondLayer != 0u) gSecondaryFlux[id.xy] = float4(asfloat(gSecondaryFluxBits.Load3(address)), 1.f);
}
