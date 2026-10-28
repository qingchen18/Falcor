import Scene.Scene;
RWStructuredBuffer<float3> gBasePosition,gBaseNormal,gBaseTangent,gBaseTexcoord;
RWStructuredBuffer<float3> gPosition,gNormal,gTangent,gTexcoord;
cbuffer DeformCB { uint vertexCount;uint vbOffset;bool initialize;float amplitude; };
[numthreads(256,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint index=id.x;
    if (index>=vertexCount) return;
    if (initialize)
    {
        StaticVertexData v=gScene.getVertex(vbOffset+index);
        gBasePosition[index]=v.position;gBaseNormal[index]=v.normal;
        // MeshIO writes tangent sign +1: preserve the original bitangent by
        // flipping its tangent first when the stored sign is negative.
        gBaseTangent[index]=v.tangent.xyz*v.tangent.w;
        gBaseTexcoord[index]=float3(v.texCrd,0);
    }
    float3 p=gBasePosition[index],n=gBaseNormal[index],t=gBaseTangent[index];
    float phaseX=5.f*p.x,phaseZ=7.f*p.z;
    float dx=amplitude*5.f*cos(phaseX)*cos(phaseZ);
    float dz=-amplitude*7.f*sin(phaseX)*sin(phaseZ);
    p.y+=amplitude*sin(phaseX)*cos(phaseZ);
    gPosition[index]=p;
    gNormal[index]=normalize(float3(n.x-dx*n.y,n.y,n.z-dz*n.y));
    gTangent[index]=normalize(float3(t.x,t.y+dx*t.x+dz*t.z,t.z));
    gTexcoord[index]=gBaseTexcoord[index];
}
