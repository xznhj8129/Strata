// Full coverage only. Derived from REPORTS/junk_experts.cuh, sharing one lossless layout.
namespace astra {
constexpr int H = 2048, FF = 512, RG = 2, RD = 4, MAXE = 96;
constexpr size_t kDown = 2ull * FF * 1024, kGS = kDown + (size_t) H * 256, kDS = kGS + 2ull * FF * 32, kGD = kDS + (size_t) H * 8, kDD = kGD + 2ull * FF * 16, kBytes = kDD + (size_t) H * 4;
static_assert(kBytes*110==1351680ull*134);
constexpr size_t kRow = 880, kUp = 512 * kRow, kDn = 2 * kUp, kDRow = 220, kBlob = kDn + 2048 * kDRow;   // the GGUF blob: gate, up, down
struct Hot { const uint8_t* slot; int g, pad; };


template<bool E> __device__ inline float4 transform(float4 v, float& sum) {
    if constexpr (E) {
        sum -= 7.5f * ((v.x + v.z) + (v.y + v.w));
        v.y *= 0.0625f;
        v.w *= 0.0625f;
        v.x -= v.y;
        v.z -= v.w;
    } else {
        sum += (v.x + v.z) * -263.5f + (v.y + v.w) * -23.5f;
    }
    return v;
}
// activations to FP32, and for each 32 codes the start value -(mantissa bias + 7.5) * activation
template<bool E> __global__ void act_kernel(const block_q8_1* __restrict__ xq, float4* __restrict__ a, float* __restrict__ st, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x; if (i >= n) return; const int g = i % 64, t = i / 64; const block_q8_1& b = xq[i]; const float d = __low2float(b.ds); float s = 0;
#pragma unroll
    for (int f = 0; f < 8; ++f) { const float4 v = make_float4(b.qs[f * 4] * d, b.qs[f * 4 + 1] * d, b.qs[f * 4 + 2] * d, b.qs[f * 4 + 3] * d); a[t * 512 + (g / 32 * 8 + f) * 32 + g % 32] = transform<E>(v, s); }
    st[i] = s;
}
template<bool E> __global__ void starts_kernel(float4* __restrict__ x, float* __restrict__ st, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x; if (i >= n) return; const int c = i / 16, g = i % 16; float s = 0;
#pragma unroll
    for (int f = 0; f < 8; ++f) { float4& v = x[c * 128 + f * 16 + g];
        const float4 a = transform<E>(v, s);
        if constexpr (E) v = a; }
    st[i] = s;
}
__device__ __forceinline__ float inject(unsigned v, unsigned mask, unsigned base) { unsigned r; asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(v), "r"(mask), "r"(base)); return __uint_as_float(r); }
template<bool E> __device__ __forceinline__ float4 codes(unsigned v, int h) {
    if constexpr (E) {
        const unsigned low = v & 0x0f0f0f0fu;
        const int i = 16 * h;
        return make_float4(float(low >> i & 255), float(v >> i & 255),
                           float(low >> (i+8) & 255), float(v >> (i+8) & 255));
    }
    const unsigned a = h ? v >> 1 : v << 15, b = h ? v >> 9 : v << 7; return make_float4(inject(a, 0x00078000u, 0x43800000u), inject(a, 0x00780000u, 0x41800000u), inject(b, 0x00078000u, 0x43800000u), inject(b, 0x00780000u, 0x41800000u)); }
__device__ __forceinline__ float dot4(float4 q, float4 x, float z) { z = __fmaf_rn(q.x, x.x, z); z = __fmaf_rn(q.y, x.y, z); z = __fmaf_rn(q.z, x.z, z); return __fmaf_rn(q.w, x.w, z); }
__device__ __forceinline__ float scale(const uint8_t* sc, const __half* d, int lane) {
    const unsigned nibble = (__ldg(sc + lane/2) >> ((lane & 1)*4)) & 15;
    return __half2float(__ldg(d + lane/8)) * float(4*nibble + 2);
}
// RG rows of gate and the same rows of up, T tokens
template <bool E, int T> __device__ __forceinline__ void gu_rows(const uint8_t* __restrict__ slot, int row0, int lane, const int32_t* __restrict__ tok, int c, const float4* __restrict__ a, const float* __restrict__ st, float* __restrict__ out) {
    const unsigned* __restrict__ pw = (const unsigned*) slot; const uint8_t* __restrict__ psc = slot + kGS; const __half* __restrict__ pd = (const __half*) (slot + kGD); int tk[T]; float acc[2 * RG][T] = {};
#pragma unroll
    for (int t = 0; t < T; ++t) tk[t] = tok[c + t];
    for (int set = 0; set < 2; ++set) { float p[2 * RG][T];
#pragma unroll
        for (int t = 0; t < T; ++t) { const float s = __ldg(st + tk[t] * 64 + set * 32 + lane);
#pragma unroll
            for (int r = 0; r < 2 * RG; ++r) p[r][t] = s; }
#pragma unroll
        for (int u = 0; u < 4; ++u) { unsigned v[2 * RG];
#pragma unroll
            for (int r = 0; r < 2 * RG; ++r) v[r] = __ldg(pw + (r / RG * FF + row0 + r % RG) * 256 + (set * 4 + u) * 32 + lane);
#pragma unroll
            for (int h = 0; h < 2; ++h) { float4 x[T];
#pragma unroll
                for (int t = 0; t < T; ++t) x[t] = __ldg(a + tk[t] * 512 + (set * 8 + u * 2 + h) * 32 + lane);
#pragma unroll
                for (int r = 0; r < 2 * RG; ++r) { const float4 q = codes<E>(v[r], h);
#pragma unroll
                    for (int t = 0; t < T; ++t) p[r][t] = dot4(q, x[t], p[r][t]); } } }
#pragma unroll
        for (int r = 0; r < 2 * RG; ++r) { const int i = r / RG * FF + row0 + r % RG; const float sc = scale(psc + i * 32 + set * 16, pd + i * 8 + set * 4, lane);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[r][t] = __fmaf_rn(sc, p[r][t], acc[r][t]); } }
#pragma unroll
    for (int r = 0; r < 2 * RG; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int d = 16; d; d /= 2) acc[r][t] += __shfl_down_sync(0xffffffffu, acc[r][t], d);
    if (lane == 0)
#pragma unroll
        for (int r = 0; r < RG; ++r) { const int k = row0 + r;
#pragma unroll
            for (int t = 0; t < T; ++t) out[(c + t) * FF + ((k % 32 / 4) * 16 + k / 32) * 4 + k % 4] = acc[r][t] / (1.0f + expf(-acc[r][t])) * acc[RG + r][t]; }
}
template<bool E, bool narrow> __global__ __launch_bounds__(32) void gu_kernel(const unsigned long long* __restrict__ ptr, const int32_t* __restrict__ n_hot, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_tok, const float4* __restrict__ a, const float* __restrict__ st, float* __restrict__ out) {
    const int j = blockIdx.y; if (j >= *n_hot) return; const uint8_t* slot = (const uint8_t*)ptr[j]; const int g = j, e1 = grp_start[g + 1], row0 = blockIdx.x * RG, lane = threadIdx.x;
    // Bound live state to two tokens even when a rare expert has three or four.
    if constexpr (narrow) {
        for (int c=grp_start[g]; c<e1; c+=2) {
            if (c+1<e1) gu_rows<E,2>(slot,row0,lane,ent_tok,c,a,st,out);
            else gu_rows<E,1>(slot,row0,lane,ent_tok,c,a,st,out);
        }
    } else for (int c = grp_start[g]; c < e1; c += 4) switch (min(4, e1 - c)) { case 1: gu_rows<E, 1>(slot, row0, lane, ent_tok, c, a, st, out); break; case 2: gu_rows<E, 2>(slot, row0, lane, ent_tok, c, a, st, out); break; case 3: gu_rows<E, 3>(slot, row0, lane, ent_tok, c, a, st, out); break; default: gu_rows<E, 4>(slot, row0, lane, ent_tok, c, a, st, out); }
}
// 2 RD rows of down: lanes 0-15 hold the 16 groups of RD rows, lanes 16-31 those of the next RD rows
template <bool E, int T> __device__ __forceinline__ void down_rows(const uint8_t* __restrict__ slot, int b, int lane, const int32_t* __restrict__ dst, int c, const float4* __restrict__ a, const float* __restrict__ st, float* __restrict__ out) {
    const unsigned* __restrict__ pw = (const unsigned*) (slot + kDown); const uint8_t* __restrict__ psc = slot + kDS; const __half* __restrict__ pd = (const __half*) (slot + kDD); const int g = lane & 15; float p[RD][T];
#pragma unroll
    for (int t = 0; t < T; ++t) { const float s = __ldg(st + (c + t) * 16 + g);
#pragma unroll
        for (int r = 0; r < RD; ++r) p[r][t] = s; }
#pragma unroll
    for (int u = 0; u < 4; ++u) { unsigned v[RD];
#pragma unroll
        for (int r = 0; r < RD; ++r) v[r] = __ldg(pw + (b * RD + r) * 128 + u * 32 + lane);
#pragma unroll
        for (int h = 0; h < 2; ++h) { float4 x[T];
#pragma unroll
            for (int t = 0; t < T; ++t) x[t] = __ldg(a + (c + t) * 128 + (u * 2 + h) * 16 + g);
#pragma unroll
            for (int r = 0; r < RD; ++r) { const float4 q = codes<E>(v[r], h);
#pragma unroll
                for (int t = 0; t < T; ++t) p[r][t] = dot4(q, x[t], p[r][t]); } } }
#pragma unroll
    for (int r = 0; r < RD; ++r) { const int i = b * RD + r; const float sc = scale(psc + i * 16, pd + i * 4, lane);
#pragma unroll
        for (int t = 0; t < T; ++t) { float z = sc * p[r][t];
#pragma unroll
            for (int d = 8; d; d /= 2) z += __shfl_down_sync(0xffffffffu, z, d);
            if (g == 0) out[(size_t) dst[c + t] * H + b * 2 * RD + (lane >> 4) * RD + r] = z; } }
}
template<bool E> __global__ __launch_bounds__(32) void down_kernel(const unsigned long long* __restrict__ ptr, const int32_t* __restrict__ n_hot, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_dst, const float4* __restrict__ a, const float* __restrict__ st, float* __restrict__ out) {
    const int j = blockIdx.y; if (j >= *n_hot) return; const uint8_t* slot = (const uint8_t*)ptr[j]; const int g = j, e1 = grp_start[g + 1], b = blockIdx.x, lane = threadIdx.x;
    for (int c = grp_start[g]; c < e1; c += 4) switch (min(4, e1 - c)) { case 1: down_rows<E, 1>(slot, b, lane, ent_dst, c, a, st, out); break; case 2: down_rows<E, 2>(slot, b, lane, ent_dst, c, a, st, out); break; case 3: down_rows<E, 3>(slot, b, lane, ent_dst, c, a, st, out); break; default: down_rows<E, 4>(slot, b, lane, ent_dst, c, a, st, out); }
}
// one thread for each 32 weights: the production decoder, then the code; `bad` counts weights that are not 2 * code - 15
template<bool check> __global__ __launch_bounds__(256) void convert_kernel(const uint8_t* raw, const unsigned long long* slots, long long n, unsigned long long* bad) {
    constexpr int GU = 2 * FF * 64, DN = H * 16; const long long i = (long long) blockIdx.x * 256 + threadIdx.x; if (i >= n * (GU + DN)) return;
    const long long e = i / (GU + DN); const int q = int(i % (GU + DN)); const uint8_t* p = raw + e*kBlob; uint8_t* o = (uint8_t*)slots[e]; const bool dn = q >= GU; const int items = dn ? 16 : 64, z = dn ? q - GU : q, row = z / items, k = z % items;
    const uint8_t* wr = (const uint8_t*) p + (dn ? kDn + row * kDRow : row * kRow); const auto w = Split<21>::load<false>(wr, k / 8, 2 /* IQ3_S step */ * (k % 8), nullptr);
    const int pr = row / (2 * RD) * RD + row % RD, sub = row % (2 * RD) / RD; bool ok = true;
    for (int u = 0; u < 4; ++u) { unsigned v = 0;
        for (int b = 0; b < 8; ++b) { const int x = (int) (int8_t) ((uint32_t) w.g[2 * u + b / 4] >> (8 * (b % 4))); ok = ok && (x & 1) && x >= -15 && x <= 15; v |= (unsigned) ((x + 15) >> 1 & 15) << (4 * b); }
        unsigned& word = dn ? ((unsigned*) (o + kDown))[pr*128+u*32+sub*16+k]
                            : ((unsigned*)o)[row*256+(k/32*4+u)*32+k%32];
        if constexpr(check) ok &= word==v;
        else word=v;
    }
    const auto& block = ((const block_iq3_s*)wr)[k/8];
    if (!(k & 1)) {
        const int idx = dn ? kDS + pr*16 + sub*8 + k/2 : kGS + row*32 + k/2;
        if constexpr(check) ok &= o[idx]==block.scales[(k%8)/2];
        else o[idx] = block.scales[(k%8)/2];
    }
    if (!(k & 7)) {
        __half& d = dn ? ((__half*)(o+kDD))[pr*4+sub*2+k/8] : ((__half*)(o+kGD))[row*8+k/8];
        if constexpr(check) ok &= __half_as_ushort(d)==__half_as_ushort(block.d);
        else d=block.d;
    }
    if (!ok) atomicAdd(bad, 1ull);
}

}
// One uint4 store per eight unpacked weights. Gate/up destination rows alternate.
namespace astra {
__global__ void unpack(const uint8_t* __restrict__ slot, uint4* gu, uint4* down) {
    const int i=blockIdx.x*256+threadIdx.x;
    const bool dn=i>=2*FF*H/8;
    const int j=dn ? i-2*FF*H/8 : i, width=dn ? FF/8 : H/8;
    const int row=j/width, col=j%width, group=col/4, u=col%4;
    const int pr=row/(2*RD)*RD+row%RD;
    const int lane=row%(2*RD)/RD*16+group;
    const int word=dn ? kDown/4 + pr*128 + u*32 + lane
                      : row*256 + (group/32*4+u)*32 + group%32;
    const int g=dn ? pr*32+lane : row*64+group;
    const unsigned v=__ldg((const unsigned*)slot+word);
    const uint8_t sc=__ldg(slot+(dn?kDS:kGS)+g/2);
    const float d=__half2float(__ldg((const __half*)(slot+(dn?kDD:kGD))+g/8))
                  *float(1+2*((sc>>(4*(g&1)))&15));
    unsigned pairs[4];
#pragma unroll
    for (int k=0;k<4;++k) {
        int lo=int((v>>(8*k))&15);
        int hi=int((v>>(8*k+4))&15);
        unsigned a=__half_as_ushort(__float2half_rn(d*(2*lo-15)));
        unsigned b=__half_as_ushort(__float2half_rn(d*(2*hi-15)));
        pairs[k]=a|(b<<16);
    }
    auto result=make_uint4(pairs[0],pairs[1],pairs[2],pairs[3]);
    if (dn) down[j]=result;
    else gu[(2*(row%FF)+row/FF)*width+col]=result;
}
}
