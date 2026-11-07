#include "StructuredCaustics.slangh"
cbuffer StructuredFrame
{
    uint resolution;
    float curvatureTolerance;
    float worldEpsilon;
    float3 cellFlux;
    float4x4 viewProjMat;
    uint2 screenDim;
};
StructuredBuffer<StructuredVertex> vertices;
RWStructuredBuffer<uint2> cells;
RWStructuredBuffer<uint> acceptedCells;
RWStructuredBuffer<float4> triangleFluxArea;
RWStructuredBuffer<float3> nodeDensity;
RWStructuredBuffer<float3> energySums;
RWByteAddressBuffer meshArgs;
Texture2D<float4> receiverPosition, receiverNormal;
Texture2D<uint2> receiverSurface;

[numthreads(8,8,1)]
void classify(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= resolution)) return;
    uint cell = id.y * resolution + id.x;
    cells[cell] = uint2(0u);
    if (cell == 0u) meshArgs.Store(0u,12u);
    StructuredVertex v[9];
    for (uint y=0u;y<3u;++y) for (uint x=0u;x<3u;++x)
        v[y*3u+x] = vertices[(id.y*2u+y)*(resolution*2u+1u)+id.x*2u+x];
    bool supported = v[4].receiver != 0u;
    for (uint i=0u;i<9u;++i)
        supported = supported && v[i].receiver == v[4].receiver && v[i].water == v[4].water &&
            dot(v[i].normal,v[4].normal) > .9999f &&
            abs(dot(v[i].position-v[4].position,v[4].normal)) < worldEpsilon;
    if (!supported) { meshArgs.InterlockedAdd(16u,1u); return; }
    float span = .25f*(length(v[0].position-v[2].position)+length(v[2].position-v[8].position)+
        length(v[8].position-v[6].position)+length(v[6].position-v[0].position));
    float error = length(v[4].position-.25f*(v[0].position+v[2].position+v[6].position+v[8].position));
    const uint3 edges[4] = {uint3(0,1,2),uint3(2,5,8),uint3(8,7,6),uint3(6,3,0)};
    for (uint e=0u;e<4u;++e)
    {
        uint3 k=edges[e];
        error=max(error,length(v[k.y].position-.5f*(v[k.x].position+v[k.z].position)));
    }
    const uint corners[4] = {0u,2u,8u,6u};
    float sign = 0.f;
    bool coherent = span > worldEpsilon && error <= curvatureTolerance * span;
    for (uint k=0u;k<4u;++k)
    {
        float area = dot(cross(v[corners[k]].position-v[4].position,
            v[corners[(k+1u)%4u]].position-v[4].position),v[4].normal);
        if (k==0u) sign=area;
        coherent = coherent && area*sign > 0.f && isfinite(area);
    }
    for (uint i=0u;i<9u;++i)
        coherent = coherent && all(abs(v[i].weight-v[4].weight) <= .1f*max(v[4].weight,float3(1e-6f)));
    if (!coherent) { meshArgs.InterlockedAdd(20u,1u); return; }
    uint slot;
    meshArgs.InterlockedAdd(4u,1u,slot);
    acceptedCells[slot]=cell;
    cells[cell]=uint2(v[4].receiver,v[4].water);
    for (uint k=0u;k<4u;++k)
    {
        StructuredVertex a=v[corners[k]],b=v[corners[(k+1u)%4u]],c=v[4];
        float area=.5f*length(cross(a.position-c.position,b.position-c.position));
        triangleFluxArea[cell*4u+k]=float4(cellFlux*(a.weight+b.weight+c.weight)/12.f,area);
    }
}

// 连续的一阶表面基函数：每片通量分配给三个节点，节点照度=汇入通量/支持面积。
// 积分回全部面片恰好得到原总通量；不混合 RGB 图像，不读取上一帧。
[numthreads(8,8,1)]
void buildNodes(uint3 id : SV_DispatchThreadID)
{
    uint side=resolution*2u+1u;
    if(any(id.xy>=side) || (id.x&1u)!=(id.y&1u)) return;
    float4 sum=float4(0.f);
    uint2 center=id.xy/2u;
    if((id.x&1u)!=0u)
    {
        uint cell=center.y*resolution+center.x;
        if(cells[cell].x!=0u)
            for(uint k=0u;k<4u;++k) sum+=triangleFluxArea[cell*4u+k];
    }
    else
    {
        for(uint y=0u;y<2u;++y) for(uint x=0u;x<2u;++x)
        {
            int2 p=int2(center)-int2(x,y);
            if(any(p<0) || any(p>=int(resolution))) continue;
            uint cell=uint(p.y)*resolution+uint(p.x);
            if(cells[cell].x==0u) continue;
            uint corner=y!=0u?(x!=0u?2u:3u):x;
            sum+=triangleFluxArea[cell*4u+corner];
            sum+=triangleFluxArea[cell*4u+(corner+3u)%4u];
        }
    }
    nodeDensity[id.y*side+id.x]=sum.w>0.f?sum.xyz/sum.w:float3(0.f);
}

struct Vertex
{
    float4 position : SV_Position;
    nointerpolation uint receiver : TEXCOORD0;
    float3 density : TEXCOORD1;
    float3 worldPosition : TEXCOORD2;
    nointerpolation float3 normal : TEXCOORD3;
};

groupshared float3 sourceEnergy[256];
groupshared float3 reconstructedEnergy[256];
// 仅在证据读回时运行；检验离散基函数的积分守恒，不计入正式逐帧路径。
[numthreads(256,1,1)]
void validateEnergy(uint3 dispatch : SV_DispatchThreadID, uint group : SV_GroupIndex, uint3 block : SV_GroupID)
{
    uint cellIndex=dispatch.x;
    float3 source=float3(0.f),reconstructed=float3(0.f);
    if(cellIndex<resolution*resolution && cells[cellIndex].x!=0u)
    {
        uint2 cell=uint2(cellIndex%resolution,cellIndex/resolution);
        float3 center=nodeDensity[structuredVertexIndex(cell,4u,resolution)];
        for(uint k=0u;k<4u;++k)
        {
            float4 tri=triangleFluxArea[cellIndex*4u+k];
            source+=tri.xyz;
            reconstructed+=tri.w/3.f*(center+nodeDensity[structuredVertexIndex(cell,k,resolution)]+
                nodeDensity[structuredVertexIndex(cell,(k+1u)%4u,resolution)]);
        }
    }
    sourceEnergy[group]=source;
    reconstructedEnergy[group]=reconstructed;
    GroupMemoryBarrierWithGroupSync();
    for(uint stride=128u;stride>0u;stride>>=1u)
    {
        if(group<stride)
        {
            sourceEnergy[group]+=sourceEnergy[group+stride];
            reconstructedEnergy[group]+=reconstructedEnergy[group+stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if(group==0u)
    {
        energySums[block.x*2u]=sourceEnergy[0];
        energySums[block.x*2u+1u]=reconstructedEnergy[0];
    }
}

Vertex vsMain(uint vertex : SV_VertexID, uint instance : SV_InstanceID)
{
    uint index=acceptedCells[instance];
    uint2 cell=uint2(index%resolution,index/resolution);
    uint tri=vertex/3u;
    uint corner=vertex%3u==0u?tri:(vertex%3u==1u?(tri+1u)%4u:4u);
    StructuredVertex v=vertices[structuredVertexIndex(cell,corner,resolution)];
    Vertex output;
    output.position=mul(viewProjMat,float4(v.position,1.f));
    output.worldPosition=v.position;
    output.normal=v.normal;
    output.receiver=v.receiver;
    output.density=nodeDensity[structuredVertexIndex(cell,corner,resolution)];
    return output;
}

float4 psMain(Vertex input) : SV_Target0
{
    uint2 pixel=uint2(input.position.xy);
    if (any(pixel>=screenDim) || receiverSurface[pixel].x+1u!=input.receiver || receiverNormal[pixel].w<=0.f)
        discard;
    float3 n=receiverNormal[pixel].xyz;
    if (dot(n,input.normal)<.9999f || abs(dot(n,input.worldPosition-receiverPosition[pixel].xyz))>worldEpsilon)
        discard;
    return float4(input.density,0.f);
}
