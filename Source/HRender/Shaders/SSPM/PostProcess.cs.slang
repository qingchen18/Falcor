// Same projection and raw flux contract as old SSPM, without an otherwise empty DXR pipeline.
#include "Surface.slangh"
#include "Boundary.slangh"
#if HRENDER_PLANAR_GLOBAL
#define HRENDER_PLANAR_GLOBAL_READ 1
#include "PlanarGlobalAtlas.slangh"
#endif
cbuffer PerFrame
{
    uint2 screenDim;
    float4x4 viewProjMat;
    float wGlobal;
    uint gSurfaceMode;
    uint gFuseGame;
    uint gWeightedCamera;
    float3 chartCenter;
    float chartSide;
    uint gWriteStabilizeGuide;
    uint gWriteLegacyOutputs;
};
Texture2D<float4> gPosW;
Texture2D<float4> gThp;
Texture2D<float4> gDiffuseRadianceHitDist;
Texture2D<float4> gEmissive;
Texture2D<float4> gPhotonRadianceFinal;
Texture2D<float4> gReceiverPosition;
Texture2D<float4> gReceiverNormal;
Texture2D<uint2> gReceiverSurface;
Texture2D<float4> gTerminalNormal;
#if HRENDER_SURFACE_BOUNDARY >= 6
Texture2D<float4> gCameraPath;
#endif
#if HRENDER_SURFACE_BOUNDARY == 7
Texture2D<float4> gNearNarrowFinal;
#endif
Texture2D<uint2> gTerminalSurface;
RWTexture2D<uint> gSurfaceStatus;
Texture2D<uint> gReceiverOwners;
Texture2D<float4> gSecondaryFinal;
Texture2D<float4> gSecondaryPosition;
Texture2D<float4> gPhotonRadiance;
#if HRENDER_REFERENCE_ALIGNMENT & 2
Texture2D<float4> gBeamFlux;
#if HRENDER_FULL_TERMINAL_FIELD
#if HRENDER_RGB_TERMINAL_FIELD
Texture2D<float4> gTerminalCausticFlux;
#else
Texture2D<float> gTerminalCausticFlux;
#endif
#endif
#if HRENDER_PARTIAL_TERMINAL_FIELD
ByteAddressBuffer gCausticFieldArgs;
#endif
float3 primaryBeam(int2 pixel)
{
#if HRENDER_WORLD_FOOTPRINT
    // F 已在真实表面按世界面积归一化；屏幕像素仅对该核积分一次。
    return gBeamFlux[pixel].rgb;
#else
    float area=gPhotonRadiance[pixel].w;
    return area>0.f ? gBeamFlux[pixel].rgb/area : float3(0.f);
#endif
}
#endif
Texture2D<float4> gSecondaryFlux;
Texture2D<uint> gRareOwners;
StructuredBuffer<GameSparseReceiver> gRareReceivers;
StructuredBuffer<uint> gRareTiles;
SamplerState gSampler;
RWTexture2D<float4> gSpecularRadianceHitDist;
RWTexture2D<float4> gPhotonImage;
RWTexture2D<float4> finalOutput;
#if HRENDER_SURFACE_BOUNDARY >= 2
StructuredBuffer<uint> gBoundaryPageIDs;
StructuredBuffer<BoundaryPatch> gBoundaryPatches;
StructuredBuffer<float4> gBoundaryFinal;
StructuredBuffer<BoundaryPrimaryTile> gBoundaryPrimaryTiles;
#endif
#if HRENDER_GLOBAL_REFRACTED_SUPPORT
StructuredBuffer<uint> gBoundaryAllocator;
#endif
#ifndef HRENDER_PURE_SCREEN_GI
#define HRENDER_PURE_SCREEN_GI 0
#endif
#ifndef HRENDER_SKIP_LEGACY_POST_DENSITY
#define HRENDER_SKIP_LEGACY_POST_DENSITY 0
#endif
#if HRENDER_PURE_SCREEN_GI
Texture2D<float4> gPureIndirect;
#endif
#if HRENDER_DECOUPLED_DIRECT
Texture2D<float4> gDirectRadiance;
#endif
#if HRENDER_FRESNEL_REFLECTION
Texture2D<float4> gReflPosW;
Texture2D<float4> gReflNormal;
Texture2D<uint2> gReflSurface;
Texture2D<float4> gReflThroughput;
#if HRENDER_PURE_SCREEN_GI
Texture2D<float4> gReflIndirect;
#endif
#if HRENDER_SSLPM_CAUSTIC
Texture2D<float4> gReflCaustic;
#endif
#if HRENDER_DECOUPLED_DIRECT
Texture2D<float4> gReflDirectIrrad;
#endif
#endif

#if HRENDER_SURFACE_BOUNDARY
bool boundarySample(int2 pixel,GameReceiver target,bool useTerminalCaustic,out float4 value,out bool sparse)
{
    value={};sparse=false;
#if HRENDER_SURFACE_BOUNDARY >= 2
    bool primary=boundaryPrimaryFast(target.position,target.normal,target.instanceID,target.footprint,pixel,screenDim,
        gBoundaryPrimaryTiles,gReceiverPosition,gReceiverNormal,gReceiverSurface);
#else
    bool primary=boundaryPrimary(target.position,target.normal,target.instanceID,target.footprint,pixel,
        gReceiverPosition,gReceiverNormal,gReceiverSurface);
#endif
    if(primary)
    {
        value=gPhotonRadianceFinal[pixel];
#if HRENDER_REFERENCE_ALIGNMENT & 2
        if (!useTerminalCaustic) value.rgb+=primaryBeam(pixel);
#endif
        return true;
    }
#if HRENDER_SURFACE_BOUNDARY >= 2
    uint address=boundaryAddress(uint2(pixel),screenDim);
    [unroll] for(uint lane=0;lane<kBoundaryLanes;++lane)
    {
        uint page=gBoundaryPageIDs[address+lane];
        if(page==0xffffffffu) continue;
        GameReceiver r=boundaryPatchReceiver(gBoundaryPatches[page]);
        float4 candidate=gBoundaryFinal[page*64u+(uint(pixel.y)%8u)*8u+uint(pixel.x)%8u];
        if(candidate.w>0.f && boundarySamePlane(target,r)) {value=candidate;sparse=true;return true;}
    }
#endif
    return false;
}
#if HRENDER_SURFACE_BOUNDARY>=3
bool boundaryChartSample(int2 pixel,GameReceiver target,out float4 value)
{
    value={};
    uint address=boundaryPatchAddress(uint2(pixel),screenDim,true);
    [unroll] for(uint lane=0;lane<kBoundaryWorldLanes;++lane)
    {
        uint page=gBoundaryPageIDs[address+lane];
        if(page==0xffffffffu) continue;
        GameReceiver receiver=boundaryPatchReceiver(gBoundaryPatches[page]);
        float4 candidate=gBoundaryFinal[page*64u+(uint(pixel.y)%8u)*8u+uint(pixel.x)%8u];
        if(candidate.w>0.f && boundarySamePlane(target,receiver)) {value=candidate;return true;}
    }
    return false;
}

bool boundaryReadChart(GameReceiver target,bool near,out float3 flux,out uint state,out float confidence)
{
    float2 coordinate=boundaryChartCoordinate(target.position,target.normal,chartCenter,chartSide,near);
    int2 center=int2(coordinate),base=int2(floor(coordinate-.5f));
    float2 fraction=frac(coordinate-.5f);float weight=0.f;bool centerRepresented=false;
    flux={};state=2u;confidence=0.f;
    [unroll] for(int y=0;y<2;++y)
    [unroll] for(int x=0;x<2;++x)
    {
        int2 q=boundaryClampPatchPixel(base+int2(x,y),center,screenDim,true);
        float4 value;
        if(boundaryChartSample(q,target,value))
        {
            float w=(x?fraction.x:1.f-fraction.x)*(y?fraction.y:1.f-fraction.y);
            flux+=w*value.rgb;weight+=w;centerRepresented=centerRepresented||all(q==center);
#if HRENDER_SURFACE_GLOBAL
            if (near) confidence += w*saturate(value.w-1.f);
#endif
        }
    }
    if(!centerRepresented || weight<=1e-6f) {flux={};return false;}
    flux/=weight;state=1u|16u|32u|(weight<.99999f?8u:0u);
    // 不将缺失的双线性邻格重新归一成完整的几何支持。
    return true;
}
#endif
#endif

float4 sparseKernel(int2 center, float3 position, float3 normal, uint instanceID, float footprint)
{
    float4 sum = {};
    [loop] for (int y=-3; y<=3; ++y)
    [loop] for (int x=-3; x<=3; ++x)
    {
        int2 q=center+int2(x,y);
        if (any(q<0)||any(q>=int2(screenDim))) continue;
        uint slot=gRareOwners[q];
        if (slot==0xffffffffu) continue;
        GameSparseReceiver r=gRareReceivers[slot];
        if (gameSameSurface(position,normal,instanceID,r.position,r.normal,r.instanceID,footprint,5.f))
            sum.rgb+=asfloat(r.fluxBits);
    }
    return sum;
}

[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= screenDim)) return;
    float4 flux = float4(0.f);
    float4 position = gPosW[id.xy];
    float3 terminalCaustic = 0.f;
    bool terminalCausticValid = false;
#if HRENDER_FULL_TERMINAL_FIELD
#if HRENDER_RGB_TERMINAL_FIELD
    float4 fieldValue = gTerminalCausticFlux[id.xy];
    terminalCaustic = fieldValue.rgb;
    terminalCausticValid = fieldValue.a > 0.f;
#else
    float fieldValue = gTerminalCausticFlux[id.xy];
    terminalCaustic = fieldValue.xxx;
    terminalCausticValid = fieldValue >= 0.f;
#endif
#elif HRENDER_SSLPM_CAUSTIC
    float4 sslpmVal = gBeamFlux[id.xy];
    terminalCaustic = sslpmVal.rgb;
    terminalCausticValid = sslpmVal.a > 0.f;
#endif
    bool completeTerminalCaustic = terminalCausticValid;
#if HRENDER_PARTIAL_TERMINAL_FIELD
    completeTerminalCaustic = completeTerminalCaustic && gCausticFieldArgs.Load(76u) != 0u;
#endif
#if HRENDER_SURFACE_BOUNDARY == 7
    float3 primaryNarrow={};float primaryWeight=0.f;
#endif
    uint status = position.w > .5f ? 4u : 0u;
    bool atlasMapped = false;
    float3 planarFlux = 0.f;
#if HRENDER_PURE_SCREEN_GI
    if (position.w > .5f)
    {
        float4 pureInd = gPureIndirect[id.xy];
        planarFlux = pureInd.rgb;
        atlasMapped = pureInd.a > 0.f;
    }
#elif HRENDER_PLANAR_GLOBAL
    if (position.w > .5f)
    {
        float4 normal = gTerminalNormal[id.xy];
        if (normal.w > 0.f)
            atlasMapped = samplePlanarGlobal(gTerminalSurface[id.xy].x, position.xyz, normal.xyz, planarFlux);
    }
#endif
#if !HRENDER_SKIP_LEGACY_POST_DENSITY
    bool needsLegacyFlux = !atlasMapped || !completeTerminalCaustic;
    float4 projected = needsLegacyFlux ? mul(viewProjMat, float4(position.xyz, 1.f)) : float4(0.f);
    if (needsLegacyFlux && position.w > 0.5f && all(isfinite(projected)) && projected.w > 0.f)
    {
        float3 ndc = projected.xyz / projected.w;
        float2 coord = ndc.xy * float2(0.5f,-0.5f) + 0.5f;
        if (all(coord >= 0.f) && all(coord <= 1.f) && ndc.z >= 0.f && ndc.z <= 1.f)
        {
#if HRENDER_SURFACE_BOUNDARY
            GameReceiver terminal=boundaryTerminal(id.y*screenDim.x+id.x,screenDim,gPosW,gTerminalNormal,gTerminalSurface);
            float2 texel=coord*float2(screenDim)-.5f,f=frac(texel);
            int2 base=int2(floor(texel));float acceptedWeight=0.f;bool usedSparse=false,centerRepresented=false;
            int2 center=min(int2(coord*float2(screenDim)),int2(screenDim)-1);
            [unroll] for(int y=0;y<2;++y)
            [unroll] for(int x=0;x<2;++x)
            {
                int2 q=clamp(base+int2(x,y),int2(0),int2(screenDim)-1);
                float4 value;bool sparse;
                if(boundarySample(q,terminal,completeTerminalCaustic,value,sparse))
                {
                    float w=(x?f.x:1.f-f.x)*(y?f.y:1.f-f.y);
                    flux.rgb+=w*value.rgb;acceptedWeight+=w;usedSparse=usedSparse||(sparse && w>1e-6f);
#if HRENDER_SURFACE_BOUNDARY == 7
                    if(!sparse)
                    {
                        float3 narrow=gNearNarrowFinal[q].rgb;
#if HRENDER_REFERENCE_ALIGNMENT & 2
                        if (!completeTerminalCaustic) narrow+=primaryBeam(q);
#endif
                        primaryNarrow+=w*narrow;primaryWeight+=w;
                    }
#endif
                    centerRepresented=centerRepresented||all(q==center);
                }
            }
            // 只补偿同一已存在表面的插值支持；未表示的目标面不能靠放大邻色补出。
            if(centerRepresented && acceptedWeight>1e-6f)
            {
                flux.rgb/=acceptedWeight;status=1u|(acceptedWeight<.99999f?8u:0u)|(usedSparse?16u:0u);
#if HRENDER_SURFACE_BOUNDARY == 7
                primaryNarrow/=acceptedWeight;
#endif
            }
            else {flux={};status=2u;}
#else
            if (gSurfaceMode < 2u) flux = gPhotonRadianceFinal.SampleLevel(gSampler, coord, 0);
            else
            {
                float2 texel = coord * float2(screenDim) - .5f;
                int2 base = int2(floor(texel));
                float2 f = frac(texel);
                float4 normal = gTerminalNormal[id.xy];
                uint instanceID = gTerminalSurface[id.xy].x;
                float footprint = normal.w;
                float acceptedWeight = 0.f;
                bool usedSecondary = false;
                bool rawQuery = false;
                int2 center=min(int2(coord*float2(screenDim)),int2(screenDim)-1);
                bool sparseInfluence=false;
                if (gSurfaceMode>=4u)
                    sparseInfluence=gRareTiles[(uint(center.y)/8u)*((screenDim.x+7u)/8u)+uint(center.x)/8u]!=0u;
                [unroll] for (int y = 0; y < 2; ++y)
                [unroll] for (int x = 0; x < 2; ++x)
                {
                    int2 q = clamp(base + int2(x,y), int2(0), int2(screenDim)-1);
                    float4 n = gReceiverNormal[q];
                    float w = (x == 0 ? 1.f-f.x : f.x) * (y == 0 ? 1.f-f.y : f.y);
                    if (n.w > 0.f && normal.w > 0.f && gameSameSurface(position.xyz, normal.xyz, instanceID,
                        gReceiverPosition[q].xyz, n.xyz, gReceiverSurface[q].x, footprint, 1.5f))
                    {
                        flux += w * gPhotonRadianceFinal[q];
                        if (sparseInfluence)
                            flux += w*sparseKernel(q,gReceiverPosition[q].xyz,n.xyz,gReceiverSurface[q].x,n.w);
                        acceptedWeight += w;
                    }
                    else if (gSurfaceMode>=3u)
                    {
                        GameReceiver r=gameSecondaryReceiver(uint2(q),screenDim,gReceiverOwners,gSecondaryPosition,gTerminalNormal,gTerminalSurface);
                        if (r.valid && gameSameSurface(position.xyz,normal.xyz,instanceID,r.position,r.normal,r.instanceID,footprint,1.5f))
                        {
                            flux+=w*gSecondaryFinal[q];
                            if (sparseInfluence) flux+=w*sparseKernel(q,r.position,r.normal,r.instanceID,r.footprint);
                            acceptedWeight+=w;
                            usedSecondary=true;
                        }
                    }
                }
                if ((acceptedWeight<=1e-6f || (sparseInfluence && all(flux.rgb==0.f))) && gSurfaceMode>=3u && normal.w>0.f)
                {
                    // Rare boundary query of CURRENT photon packets in the same
                    // 7x7 support. No neighboring final colors or synthetic light.
                    flux={};
                    [loop] for (int y=-3;y<=3;++y)
                    [loop] for (int x=-3;x<=3;++x)
                    {
                        int2 q=center+int2(x,y);
                        if (any(q<0)||any(q>=int2(screenDim))) continue;
                        float4 n=gReceiverNormal[q];
                        if (n.w>0.f && gameSameSurface(position.xyz,normal.xyz,instanceID,
                            gReceiverPosition[q].xyz,n.xyz,gReceiverSurface[q].x,footprint,5.f))
                        { flux+=gPhotonRadiance[q];acceptedWeight=1.f;rawQuery=true; }
                        GameReceiver r=gameSecondaryReceiver(uint2(q),screenDim,gReceiverOwners,gSecondaryPosition,gTerminalNormal,gTerminalSurface);
                        if (r.valid && gameSameSurface(position.xyz,normal.xyz,instanceID,r.position,r.normal,r.instanceID,footprint,5.f))
                        { flux+=gSecondaryFlux[q];acceptedWeight=1.f;rawQuery=true;usedSecondary=true; }
                        if (gSurfaceMode>=4u)
                        {
                            uint slot=gRareOwners[q];
                            if (slot!=0xffffffffu)
                            {
                                GameSparseReceiver s=gRareReceivers[slot];
                                if (gameSameSurface(position.xyz,normal.xyz,instanceID,s.position,s.normal,s.instanceID,footprint,5.f))
                                {flux.rgb+=asfloat(s.fluxBits);acceptedWeight=1.f;rawQuery=true;}
                            }
                        }
                    }
                }
                // Do not renormalize partially represented bilinear taps.
                status = acceptedWeight > 1e-6f ? 1u : 2u;
                if (status == 1u && all(flux.rgb == 0.f)) status |= 8u;
                if (usedSecondary) status |= 16u;
                if (rawQuery) status |= 32u;
            }
#endif
        }
    }
#if HRENDER_SURFACE_BOUNDARY>=3
    float nearWeight=0.f;
#if HRENDER_SURFACE_BOUNDARY >= 6 && !(HRENDER_SSLPM_CAUSTIC && HRENDER_PLANAR_GLOBAL)
    if(!atlasMapped && position.w>.5f && gCameraPath[id.xy].x<1.5f)
    {
        GameReceiver r=boundaryTerminal(id.y*screenDim.x+id.x,screenDim,gPosW,gTerminalNormal,gTerminalSurface);
        nearWeight=boundaryGlobalWeight(r,chartSide,viewProjMat,screenDim,boundaryNearWeight(r,chartSide,viewProjMat));
    }
#endif
#if HRENDER_SURFACE_BOUNDARY == 7
#if HRENDER_GLOBAL_REFRACTED_SUPPORT
    // 槽位或块容量不足时，一致回退透射增强，避免同一接收面局部切换估计产生条纹。
    bool completeSurfaceSupport = gBoundaryAllocator[1] == 0u && gBoundaryAllocator[4] == 0u;
    if (!atlasMapped && completeSurfaceSupport && position.w > .5f && primaryWeight >= .99999f && gCameraPath[id.xy].x >= 1.5f)
    {
        GameReceiver r = boundaryTerminal(id.y * screenDim.x + id.x, screenDim, gPosW, gTerminalNormal, gTerminalSurface);
        nearWeight = boundaryRefractedGlobalWeight(r, id.xy, chartSide, screenDim, gPosW, gTerminalNormal,
                                                   gTerminalSurface, gCameraPath);
    }
#endif
    if(primaryWeight<.99999f) nearWeight=0.f;
#endif
    if(!atlasMapped && needsLegacyFlux && position.w>.5f && ((status&1u)==0u || nearWeight>0.f))
    {
        float4 screenFlux=flux;uint screenStatus=status;
        GameReceiver terminal=boundaryTerminal(id.y*screenDim.x+id.x,screenDim,gPosW,gTerminalNormal,gTerminalSurface);
        float3 chartFlux;uint chartStatus;float confidence;
        if(boundaryReadChart(terminal,nearWeight>0.f,chartFlux,chartStatus,confidence))
        {
#if HRENDER_SURFACE_GLOBAL
            nearWeight=lerp(nearWeight,smoothstep(0.f,.5f,nearWeight),confidence);
#endif
            flux=float4(chartFlux,0.f);
            if((screenStatus&1u)!=0u) flux.rgb=lerp(screenFlux.rgb,flux.rgb,nearWeight);
#if HRENDER_SURFACE_BOUNDARY == 7
            if(nearWeight>0.f) flux.rgb=primaryNarrow+lerp(max(screenFlux.rgb-primaryNarrow,float3(0.f)),chartFlux,nearWeight);
#endif
            status=chartStatus|(nearWeight>0.f?64u:0u);
        }
        else if((screenStatus&1u)!=0u) {flux=screenFlux;status=screenStatus|128u;}
        else if(nearWeight>0.f && boundaryReadChart(terminal,false,chartFlux,chartStatus,confidence))
        {flux=float4(chartFlux,0.f);status=chartStatus|128u;}
        else {flux={};status=2u;}
    }
#endif
#endif // !HRENDER_SKIP_LEGACY_POST_DENSITY
#if HRENDER_PLANAR_GLOBAL || HRENDER_PURE_SCREEN_GI
    if (atlasMapped)
    {
        flux.rgb += planarFlux;
        if ((status & 1u) == 0u) status = 1u | 32u;
    }
#endif
#if HRENDER_FULL_TERMINAL_FIELD || HRENDER_SSLPM_CAUSTIC
    if (terminalCausticValid)
    {
        flux.rgb += terminalCaustic;
        status |= 256u;
    }
#endif
#if !HRENDER_SKIP_LEGACY_POST_DENSITY
    if (gSurfaceMode >= 2u) gSurfaceStatus[id.xy] = status;
#endif
    if (gWriteLegacyOutputs != 0u)
        gSpecularRadianceHitDist[id.xy] = flux;
    // Explicit P4 diagnostic output. Old gPhotonImage writes were commented out.
    // This does not replace or modify the raw-flux input to NRD.
    float4 albedoDepth = gDiffuseRadianceHitDist[id.xy];
    float3 thp = gThp[id.xy].rgb;
#if HRENDER_SURFACE_FLUX
    float3 color = flux.rgb * albedoDepth.rgb * (1.f / 3.14159265358979323846f) * thp;
#else
    float3 color = flux.rgb * albedoDepth.rgb * (wGlobal * 0.05f / 3.14159265358979323846f) * thp;
#endif
    float3 rawDirect = 0.f;
#if HRENDER_DECOUPLED_DIRECT
    if (position.w > .5f) rawDirect = gDirectRadiance[id.xy].rgb;
    color += rawDirect * thp;
#endif
    float3 reflRadiance = 0.f;
#if HRENDER_FRESNEL_REFLECTION
    float4 rPos = gReflPosW[id.xy];
    if (rPos.w > .5f)
    {
        float3 rIrrad = 0.f;
        float4 rNorm = gReflNormal[id.xy];
        uint rInst = gReflSurface[id.xy].x;
        bool rMapped = false;
#if HRENDER_PURE_SCREEN_GI
        static const int2 kReflTaps[5] = {
            int2(0, 0), int2(2, 1), int2(-2, -1), int2(-1, 2), int2(1, -2)
        };
        float3 sumReflIrrad = 0.f;
        float wReflSum = 0.f;
        float rFoot = max(rNorm.w, 0.012f);
        [unroll] for (uint rt = 0u; rt < 5u; ++rt)
        {
            int2 rq = int2(id.xy) + kReflTaps[rt];
            if (any(rq < 0) || any(rq >= int2(screenDim))) continue;
            float4 rqPos = (rt == 0u) ? rPos : gReflPosW[rq];
            if (rqPos.w <= .5f || !all(isfinite(rqPos.xyz))) continue;
            if (rt > 0u)
            {
                float4 rqNorm = gReflNormal[rq];
                if (rqNorm.w <= 0.f || !gameSameSurface(rPos.xyz, rNorm.xyz, rInst, rqPos.xyz, rqNorm.xyz, gReflSurface[rq].x, rFoot, 4.5f))
                    continue;
            }
            float3 tapIr = max(0.f, gReflIndirect[rq].rgb);
#if HRENDER_DECOUPLED_DIRECT
            tapIr += max(0.f, gReflDirectIrrad[rq].rgb);
#endif
#if HRENDER_SSLPM_CAUSTIC
            float4 rqCaustic = gReflCaustic[rq];
            if (rqCaustic.w > 0.f && all(isfinite(rqCaustic.rgb)))
                tapIr += min(max(0.f, rqCaustic.rgb), tapIr * 3.5f + 2.0f);
#endif
            float wt = (rt == 0u) ? 2.0f : 1.0f;
            sumReflIrrad += wt * tapIr;
            wReflSum += wt;
        }
        rIrrad = (wReflSum > 1e-5f) ? (sumReflIrrad / wReflSum) : 0.f;
        rMapped = true;
#elif HRENDER_PLANAR_GLOBAL
        if (rNorm.w > 0.f)
            rMapped = samplePlanarGlobal(rInst, rPos.xyz, rNorm.xyz, rIrrad);
#endif
        if (!rMapped && rNorm.w > 0.f)
        {
            float4 rProj = mul(viewProjMat, float4(rPos.xyz, 1.f));
            if (all(isfinite(rProj)) && rProj.w > 0.f)
            {
                float3 rNdc = rProj.xyz / rProj.w;
                float2 rUv = rNdc.xy * float2(0.5f, -0.5f) + 0.5f;
                if (all(rUv >= 0.f) && all(rUv <= 1.f) && rNdc.z >= 0.f && rNdc.z <= 1.f)
                {
                    int2 rq = clamp(int2(rUv * float2(screenDim)), int2(0), int2(screenDim) - 1);
                    float4 rn = gReceiverNormal[rq];
                    if (rn.w > 0.f && gameSameSurface(rPos.xyz, rNorm.xyz, rInst, gReceiverPosition[rq].xyz, rn.xyz, gReceiverSurface[rq].x, rNorm.w, 2.5f))
                        rIrrad += gPhotonRadianceFinal[rq].rgb;
                }
            }
        }
#if !HRENDER_PURE_SCREEN_GI
#if HRENDER_SSLPM_CAUSTIC
        float4 rCaustic = gReflCaustic[id.xy];
        if (rCaustic.w > 0.f) rIrrad += rCaustic.rgb;
#endif
#if HRENDER_DECOUPLED_DIRECT
        rIrrad += gReflDirectIrrad[id.xy].rgb;
#endif
#endif
#if HRENDER_SURFACE_FLUX
        float3 rContrib = rIrrad * gReflThroughput[id.xy].rgb;
#else
        float3 rContrib = rIrrad * gReflThroughput[id.xy].rgb * (wGlobal * 0.05f);
#endif
        if (all(isfinite(rContrib))) reflRadiance = max(0.f, rContrib);
    }
#endif
    float3 glassMissFill = 0.f;
#if HRENDER_PURE_SCREEN_GI
    // Fill indoor open-window / max-bounce glass refraction misses (where scene has no envMap and gEmissive==0) with soft room ambient instead of 0.0 black holes
    if (position.w <= 0.5f && gCameraPath[id.xy].x >= 2.5f && all(gEmissive[id.xy].rgb <= 1e-5f))
    {
        float4 amb4 = gPureIndirect[id.xy];
        if (amb4.a > 0.f && all(isfinite(amb4.rgb)))
            glassMissFill = amb4.rgb * (1.f / 3.14159265358979323846f) * clamp(thp, 0.12f, 1.f);
    }
#endif
    color += reflRadiance + gEmissive[id.xy].rgb + glassMissFill;
    if (gWriteLegacyOutputs != 0u)
    {
#if HRENDER_SURFACE_BOUNDARY
        // 仅诊断 alpha 保存几何状态；RGB 是本帧辐亮度，不读取历史或邻域最终颜色。
        gPhotonImage[id.xy] = float4(all(isfinite(color)) ? color : float3(0.f), float(status));
#else
        gPhotonImage[id.xy] = float4(all(isfinite(color)) ? color : float3(0.f), 1.f);
#endif
    }
    if (gFuseGame!=0u)
    {
        const float pi=3.14159265358979323846f;
#if HRENDER_SURFACE_FLUX
        const float weight=1.f/pi; // 输入已是表面照度，漫反射 BSDF 和相机吞吐量各应用一次。
#else
        const float weight=(1.f/pi)*(1.f/(pi*.08f*.08f))*.05f;
#endif
        float z=albedoDepth.w; // The same viewZ written to gLinDepth by VBufferPM.
#if HRENDER_SURFACE_BOUNDARY>=3
        // 折射/全反射后的真实终点可以位于原相机背后；viewZ 不是光路有效性。
        bool valid=position.w>.5f && isfinite(z) && abs(z)<10000.f;
#else
        bool valid=position.w>.5f && isfinite(z) && z>0.f && z<10000.f;
#endif
        float3 radiance=valid ? albedoDepth.rgb*flux.rgb*weight : float3(0.f);
        float3 directTerm=valid ? rawDirect : float3(0.f);
        if (gWeightedCamera!=0u) radiance=(radiance+directTerm)*thp+reflRadiance+gEmissive[id.xy].rgb+glassMissFill;
        else radiance += directTerm + reflRadiance + glassMissFill;
        // The stabilizer's private input can carry the diffuse texture
        // guide in alpha without a second neighborhood texture fetch.
        float guide = dot(albedoDepth.rgb, float3(0.2126f, 0.7152f, 0.0722f));
        finalOutput[id.xy] = float4(radiance, gWriteStabilizeGuide != 0u ? saturate(guide) : 1.f);
    }
}
