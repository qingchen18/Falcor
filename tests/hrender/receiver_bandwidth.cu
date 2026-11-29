// Each layer contains incident flux on the *same* receiver. Camera visibility is applied at readout.
template<typename T>
__device__ inline void binPoint(double x, double z, T mass, const double* h,
                                int pad, int width, int height, T* film) {
    double w=h[6]*x+h[7]*z+h[8];
    if (w<=0.) return;
    double u=(h[0]*x+h[1]*z+h[2])/w+pad;
    double v=(h[3]*x+h[4]*z+h[5])/w+pad;
    if (u>=0. && u<width && v>=0. && v<height)
        atomicAdd(film+int(v)*width+int(u),mass);
}

extern "C" __global__ void binPhotons(const float* paths, int n, const double* h,
                                     int pad, int w, int height, int layers, float* film) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=n) return;
    const float* p=paths+3*id;
    if (p[2]<=0) return;
    int groupSize=n/layers;
    binPoint(p[0],p[1],p[2]/groupSize,h,pad,w,height,film+(id/groupSize)*w*height);
}

extern "C" __global__ void binSquare(const float* paths, int n, const double* h,
                                    int pad, int w, int height, int layers, float* film) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=n) return;
    const float* p=paths+3*id;
    double z=h[6]*p[0]+h[7]*p[1]+h[8];
    if (p[2]<=0 || z<=0) return;
    double u=(h[0]*p[0]+h[1]*p[1]+h[2])/z+pad-.5;
    double v=(h[3]*p[0]+h[4]*p[1]+h[5])/z+pad-.5;
    if (u<=-1 || v<=-1 || u>=w || v>=height) return;
    int x=int(floor(u)), y=int(floor(v)), groupSize=n/layers;
    float dx=float(u-x), dy=float(v-y);
    float* out=film+(id/groupSize)*w*height;
    for (int b=0;b<2;++b) for (int a=0;a<2;++a) {
        if (x+a>=0 && x+a<w && y+b>=0 && y+b<height)
            atomicAdd(out+(y+b)*w+x+a,(p[2]/groupSize)*(a?dx:1-dx)*(b?dy:1-dy));
    }
}

extern "C" __global__ void binDifferential(const float* paths, const float* tangents, int n,
        const double* h, const float2* nodes, int order, float radius, int w, int height, float* film) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=n) return;
    const float* p=paths+3*id;
    if (p[2]<=0) return;
    const float* j=tangents+4*id;
    float mass=p[2]/n;
    if (!(isfinite(j[0]) && isfinite(j[1]) && isfinite(j[2]) && isfinite(j[3]))) {
        binPoint(p[0],p[1],mass,h,0,w,height,film);
        return;
    }
    for (int k=0;k<order;++k) {
        float2 q=nodes[k];
        binPoint(p[0]+radius*(j[0]*q.x+j[2]*q.y),p[1]+radius*(j[1]*q.x+j[3]*q.y),
                 mass/order,h,0,w,height,film);
    }
}

// Offline quadrature check. Work on small photon batches and accumulate in double precision.
extern "C" __global__ void checkDifferential(const float* paths, const float* tangents, int first,
        int end, int n, const double* h, const float2* nodes, int order, float radius,
        int w, int height, double* film) {
    int id=first+blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=end) return;
    const float* p=paths+3*id;
    if (p[2]<=0) return;
    const float* j=tangents+4*id;
    if (!(isfinite(j[0]) && isfinite(j[1]) && isfinite(j[2]) && isfinite(j[3]))) {
        if (blockIdx.y==0) binPoint(p[0],p[1],double(p[2])/n,h,0,w,height,film);
        return;
    }
    for (int k=32*blockIdx.y;k<32*(blockIdx.y+1);++k) {
        float2 q=nodes[k];
        binPoint(p[0]+radius*(j[0]*q.x+j[2]*q.y),p[1]+radius*(j[1]*q.x+j[3]*q.y),
                 double(p[2])/n/order,h,0,w,height,film);
    }
}

// Unit-mass five-tap binomial kernel or 17-sample risk window. Zero fill outside the padded film.
extern "C" __global__ void smooth(const float* input, float* output, int w, int h,
                                 int images, int axis, int stride, int box) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if (index>=w*h*images) return;
    int pos=axis ? (index/w)%h : index%w;
    int extent=axis?h:w, offset=axis?w:1;
    int radius=box?8:2;
    float total=0;
    for (int k=-radius;k<=radius;++k) {
        int delta=k*stride;
        if (pos+delta>=0 && pos+delta<extent) {
            float weight=box?1.f/17.f:(k==0?6.f:abs(k)==1?4.f:1.f)/16.f;
            total=fmaf(weight,input[index+delta*offset],total);
        }
    }
    output[index]=total;
}

extern "C" __global__ void pairedRisk(const float* level, const float* raw,
                                     int pixels, float* risks) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=2*pixels) return;
    int j=(i/pixels)*2*pixels+i%pixels;
    float a=level[j], b=level[j+pixels];
    float difference=a-b;
    risks[i]=(a-raw[j])*(b-raw[j+pixels])+.25f*difference*difference;
}

extern "C" __global__ void selectLevel(const float* risks, const float* level,
                                      int pixels, float* best, float* chosen) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=2*pixels || !(risks[i]<best[i])) return;
    best[i]=risks[i];
    int other=(1-i/pixels)*2*pixels+i%pixels;
    chosen[i]=.5f*(level[other]+level[other+pixels]);
}
