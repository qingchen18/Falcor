#include "Boundary.slangh"
import Scene.Raytracing;
import Scene.Material.MaterialFactory;
cbuffer PerFrame { uint2 screenDim; uint capacity; float pixelAreaScale; float4x4 viewProjMat; };
Texture2D<float4> gPosW,gTerminalNormal;
Texture2D<uint2> gTerminalSurface;
StructuredBuffer<uint> gBoundaryAllocator;
StructuredBuffer<BoundaryPatch> gBoundaryPatches;
RWStructuredBuffer<BoundaryCell> gBoundaryCells;
RWStructuredBuffer<float4> gBoundaryFinal;
struct Payload { uint instanceID; uint valid; float3 normal; float3 position; };

[shader("miss")]
void miss(inout Payload data) {}

[shader("anyhit")]
void anyHit(inout Payload data,BuiltInTriangleIntersectionAttributes attributes)
{
    let instance=getGeometryInstanceID();
    if(instance.index!=data.instanceID) {IgnoreHit();return;}
    VertexData vertex=getVertexData(instance,PrimitiveIndex(),attributes);
    if(gScene.materials.alphaTest(vertex,gScene.getMaterialID(instance),0.f)) IgnoreHit();
}

[shader("closesthit")]
void closestHit(inout Payload data,BuiltInTriangleIntersectionAttributes attributes)
{
    VertexData vertex=getVertexData(getGeometryInstanceID(),PrimitiveIndex(),attributes);
    if(abs(dot(vertex.faceNormalW,data.normal))<.9999f) return;
    data.position=vertex.posW;data.valid=1u;
}

[shader("raygeneration")]
void rayGen()
{
    uint page=DispatchRaysIndex().x,local=DispatchRaysIndex().y;
    if(page>=min(capacity,gBoundaryAllocator[0])) return;
    BoundaryPatch patch=gBoundaryPatches[page];
    uint2 pixel=patch.tile*8u+uint2(local%8u,local/8u);
    BoundaryCell cell={};
    if(all(pixel<screenDim))
    {
        GameReceiver r=boundaryPatchReceiver(patch);
        Ray cameraRay=gScene.camera.computeRayPinhole(pixel,screenDim,false);
        RayDesc ray=cameraRay.toRayDesc();
        float denominator=dot(r.normal,ray.Direction);
        float t=abs(denominator)>1e-8f?dot(r.normal,r.position-ray.Origin)/denominator:-1.f;
        if(t>0.f && isfinite(t))
        {
            // 只查询目标切平面附近的真实三角形，前方遮挡体不再截走接收射线。
            // 无实际表面、越界或 alpha 裁剪的单元面积为零，不能假造光照。
            float epsilon=max(2e-5f,r.footprint*.03f);
            ray.TMin=max(0.f,t-epsilon);ray.TMax=t+epsilon;
            Payload data={};data.instanceID=r.instanceID;data.normal=r.normal;
            TraceRay(gScene.rtAccel,RAY_FLAG_FORCE_NON_OPAQUE,0xff,0,getRayTypeCount(),0,ray,data);
            if(data.valid!=0u)
            {
                float z=mul(viewProjMat,float4(data.position,1.f)).w;
                float distance=abs(dot(r.normal,data.position-gScene.camera.data.posW));
                float area=distance>1e-12f?pixelAreaScale*z*z*z/distance:0.f;
                if(isfinite(area)&&area>0.f) cell.area=area;
            }
        }
    }
    gBoundaryCells[page*64u+local]=cell;
    gBoundaryFinal[page*64u+local]=float4(0.f);
}
