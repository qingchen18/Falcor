// Normalized Epanechnikov photon density on a plane, integrated over finite film pixels.
struct Photon { float x, z, flux; };

__device__ inline float project(const float* m, float x, float z) {
    return fmaf(m[0],x,fmaf(m[1],z,m[2]));
}

extern "C" __global__ void photonDisk(const Photon* photons, int first, int end, int count,
                                     const float* camera, float radius, int width, int height, double* image) {
    int id=first+blockDim.x*blockIdx.x+threadIdx.x;
    if (id>=end) return;
    Photon p=photons[id];
    if (p.flux<=0 || p.x+radius<camera[19] || p.x-radius>camera[20] ||
        p.z+radius<camera[21] || p.z-radius>camera[22]) return;
    float x0=width, x1=0, y0=height, y1=0, minW=1.e30f, maxW=-1.e30f;
    for (int k=0;k<4;++k) {
        float x=p.x+((k&1)?radius:-radius), z=p.z+((k&2)?radius:-radius);
        float w=project(camera+6,x,z);
        minW=fminf(minW,w); maxW=fmaxf(maxW,w);
        if (w<=0) continue;
        float u=project(camera,x,z)/w, v=project(camera+3,x,z)/w;
        x0=fminf(x0,u); x1=fmaxf(x1,u); y0=fminf(y0,v); y1=fmaxf(y1,v);
    }
    if (maxW<=0) return;
    if (minW<=0) { x0=y0=0; x1=width; y1=height; }
    int loX=int(floorf(fmaxf(0,x0-.001f))), hiX=int(ceilf(fminf(float(width),x1+.001f)));
    int loY=int(floorf(fmaxf(0,y0-.001f))), hiY=int(ceilf(fminf(float(height),y1+.001f)));
    const float* inv=camera+9;
    float invRadius2=1.f/(radius*radius);
    // Kernel 2(1-r^2/h^2)/(pi h^2), four equal-area film samples, one path weight.
    double scale=double(p.flux)*(.5/3.14159265358979323846)*invRadius2*camera[18]/count;
    for (int y=loY;y<hiY;++y) {
        for (int x=loX;x<hiX;++x) {
            float density=0;
            #pragma unroll
            for (int j=0;j<4;++j) {
                float u=x+((j&1)?.75f:.25f), v=y+((j&2)?.75f:.25f);
                float iw=1.f/project(inv+6,u,v);
                float dx=project(inv,u,v)*iw-p.x, dz=project(inv+3,u,v)*iw-p.z;
                float k=fmaxf(0.f,1.f-(dx*dx+dz*dz)*invRadius2);
                density+=k*fabsf(iw*iw*iw);
            }
            if (density>0) atomicAdd(image+y*width+x,scale*density);
        }
    }
}
