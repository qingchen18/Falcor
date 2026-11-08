#include "Boundary.slangh"
import Scene.Raytracing;
import Scene.Material.MaterialFactory;
cbuffer PerFrame { uint2 screenDim; uint capacity; float pixelAreaScale; float4x4 viewProjMat; float3 chartCenter; float chartSide; };
Texture2D<float4> gPosW,gTerminalNormal;
Texture2D<uint2> gTerminalSurface;
StructuredBuffer<uint> gBoundaryAllocator;
StructuredBuffer<BoundaryPatch> gBoundaryPatches;
RWStructuredBuffer<BoundaryCell> gBoundaryCells;
RWStructuredBuffer<float4> gBoundaryFinal;
#if HRENDER_BOUNDARY_GEOMETRY_CACHE
RWStructuredBuffer<BoundaryGeometryCacheEntry> gBoundaryGeometryCache;
StructuredBuffer<uint> gBoundaryCacheFlags;

float cachedWorldCellArea(uint2 pixel, float3 normal)
{
    uint resolution, face, rowBase;
    boundaryChartFrame(pixel, resolution, face, rowBase);
    float3 u, v, forward;
    boundaryCubeAxes(face, u, v, forward);
    return chartSide * chartSide / (float(resolution * resolution) * max(abs(dot(normal, forward)), 1e-8f));
}
#endif
struct Payload { uint instanceID; uint valid; float3 normal; float3 position; };
#if HRENDER_CAUSTIC_FOOTPRINT
static const uint kOutsideProbe=0x80000000u;
static const uint kReturnProbe=0x40000000u;
#endif

[shader("miss")]
void miss(inout Payload data) {}

[shader("anyhit")]
void anyHit(inout Payload data,BuiltInTriangleIntersectionAttributes attributes)
{
    let instance=getGeometryInstanceID();
#if HRENDER_CAUSTIC_FOOTPRINT
    if ((data.valid & (kOutsideProbe | kReturnProbe))!=0u)
    {
        bool select=(data.valid & kReturnProbe)!=0u ? instance.index==data.instanceID : instance.index!=data.instanceID;
        if (!select || gScene.materials.getMaterialHeader(gScene.getMaterialID(instance)).getMaterialType()!=MaterialType::PBRTDiffuse)
        {IgnoreHit();return;}
        VertexData vertex=getVertexData(instance,PrimitiveIndex(),attributes);
        if(gScene.materials.alphaTest(vertex,gScene.getMaterialID(instance),0.f)) IgnoreHit();
        return;
    }
#endif
    if(instance.index!=data.instanceID) {IgnoreHit();return;}
    VertexData vertex=getVertexData(instance,PrimitiveIndex(),attributes);
    if(gScene.materials.alphaTest(vertex,gScene.getMaterialID(instance),0.f)) IgnoreHit();
}

[shader("closesthit")]
void closestHit(inout Payload data,BuiltInTriangleIntersectionAttributes attributes)
{
#if HRENDER_CAUSTIC_FOOTPRINT
    if ((data.valid & (kOutsideProbe | kReturnProbe))!=0u)
    {
        data.instanceID=getGeometryInstanceID().index;
        data.valid=(data.valid & (kOutsideProbe | kReturnProbe)) | (HitKind()==HIT_KIND_TRIANGLE_BACK_FACE ? 1u : 2u);
        return;
    }
#endif
    VertexData vertex=getVertexData(getGeometryInstanceID(),PrimitiveIndex(),attributes);
    if(abs(dot(vertex.faceNormalW,data.normal))<.9999f) return;
    data.position=vertex.posW;data.valid=1u;
}

#if HRENDER_CAUSTIC_FOOTPRINT
bool accessibleReceiver(float3 position,GameReceiver receiver)
{
    // 地面延伸到实体内部时，三角形存在仍不足以说明它属于可积光照的表面域。
    // 相反两条射线均从同一不透明实例的内部穿出，才排除该单元。
    RayDesc probe;
    probe.Origin=position+receiver.normal*max(2e-5f,receiver.footprint*.01f);
    probe.Direction=receiver.normal;probe.TMin=0.f;probe.TMax=2.f*chartSide;
    Payload first={};first.instanceID=receiver.instanceID;first.valid=kOutsideProbe;
    TraceRay(gScene.rtAccel,RAY_FLAG_FORCE_NON_OPAQUE,0xff,0,getRayTypeCount(),0,probe,first);
    if((first.valid & 3u)!=1u) return true;
    Payload reverse={};reverse.instanceID=first.instanceID;reverse.valid=kReturnProbe;
    probe.Direction=-receiver.normal;
    TraceRay(gScene.rtAccel,RAY_FLAG_FORCE_NON_OPAQUE,0xff,0,getRayTypeCount(),0,probe,reverse);
    return (reverse.valid & 3u)!=1u;
}
#endif

[shader("raygeneration")]
void rayGen()
{
    uint page=DispatchRaysIndex().x,local=DispatchRaysIndex().y;
    if(page>=min(capacity,gBoundaryAllocator[0])) return;
    BoundaryPatch patch=gBoundaryPatches[page];
    bool world=boundaryWorldPatch(patch,screenDim);
    uint2 pixel=patch.tile*8u+uint2(local%8u,local/8u);
    BoundaryCell cell={};
#if HRENDER_BOUNDARY_GEOMETRY_CACHE
    uint cacheMode = gBoundaryCacheFlags[page];
    uint cacheSlot = world ? patch.tableAddress - boundaryWorldBase(screenDim) : 0u;
    uint cacheBit = 1u << (local % 32u);
    if (cacheMode == 2u)
    {
        if ((gBoundaryGeometryCache[cacheSlot].coverage[local / 32u] & cacheBit) != 0u)
            cell.area = cachedWorldCellArea(pixel, patch.normal);
        gBoundaryCells[page * 64u + local] = cell;
        gBoundaryFinal[page * 64u + local] = float4(0.f);
        return;
    }
#endif
    if(all(pixel<boundaryGridDimensions(screenDim,world)))
    {
        GameReceiver r=boundaryPatchReceiver(patch);
        RayDesc ray;float3 forward={};
        if(world)
        {
            uint resolution,face,rowBase;boundaryChartFrame(pixel,resolution,face,rowBase);
            float2 ndc=(float2(pixel.x,pixel.y-rowBase)+.5f)/float(resolution)*float2(2.f,-2.f)+float2(-1.f,1.f);
            float3 u,v;boundaryCubeAxes(face,u,v,forward);
            ray.Origin=chartCenter+(ndc.x*u+ndc.y*v)*(.5f*chartSide)+forward*(.51f*chartSide);
            ray.Direction=-forward;
        }
        else ray=gScene.camera.computeRayPinhole(pixel,screenDim,false).toRayDesc();
        float denominator=dot(r.normal,ray.Direction);
        float t=abs(denominator)>1e-8f?dot(r.normal,r.position-ray.Origin)/denominator:-1.f;
        if(t>0.f && isfinite(t))
        {
            // 只查询目标切平面附近的真实三角形，前方遮挡体不再截走接收射线。
            // 无实际表面、越界或 alpha 裁剪的单元面积为零，不能假造光照。
            float epsilon=max(2e-5f,r.footprint*.03f);
            float rayEpsilon=epsilon;
            if(world) rayEpsilon/=max(abs(denominator),1e-3f);
            ray.TMin=max(0.f,t-rayEpsilon);ray.TMax=t+rayEpsilon;
            Payload data={};data.instanceID=r.instanceID;data.normal=r.normal;
            TraceRay(gScene.rtAccel,RAY_FLAG_FORCE_NON_OPAQUE,0xff,0,getRayTypeCount(),0,ray,data);
            if(data.valid!=0u)
            {
                float area=0.f;
                if(world)
                {
                    uint resolution,face,rowBase;boundaryChartFrame(pixel,resolution,face,rowBase);
                    area=chartSide*chartSide/(float(resolution*resolution)*max(abs(dot(r.normal,forward)),1e-8f));
                }
                else
                {
                    float z=mul(viewProjMat,float4(data.position,1.f)).w;
                    float distance=abs(dot(r.normal,data.position-gScene.camera.data.posW));
                    area=distance>1e-12f?pixelAreaScale*z*z*z/distance:0.f;
                }
                bool supported=true;
#if HRENDER_CAUSTIC_FOOTPRINT
                if(world && boundaryNearPixel(pixel)) supported=accessibleReceiver(data.position,r);
#endif
                if(supported && isfinite(area)&&area>0.f) cell.area=area;
            }
        }
    }
#if HRENDER_BOUNDARY_GEOMETRY_CACHE
    if (cacheMode == 1u && cell.area > 0.f)
        InterlockedOr(gBoundaryGeometryCache[cacheSlot].coverage[local / 32u], cacheBit);
#endif
    gBoundaryCells[page*64u+local]=cell;
    gBoundaryFinal[page*64u+local]=float4(0.f);
}
