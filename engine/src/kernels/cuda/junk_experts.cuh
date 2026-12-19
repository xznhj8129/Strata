// STRATA_EXP_D=1 (Operation Junkyard, test code): copies of the most used IQ3_S experts as packed 4-bit codes that become FP32 operands with shift + LOP3.
// Every IQ3_S weight is scale * (2 * code - 15). The original slots stay as they are: an expert without a copy, and the prompt path, use them.
// A copy is used only if the slot still holds the bytes it was made from (fingerprint), so a swapped slot cannot give a wrong answer.
//   STRATA_EXP_D_MIB   memory for the copies (default 5000)    STRATA_EXP_D_RANK  file of expert numbers (layer * 256 + expert, u32), most used first
//   STRATA_EXP_D_SAVE  write such a file at exit               STRATA_EXP_D_CHECK=1  compare with the old kernels at start
namespace junk {
constexpr int H = 2048, FF = 512, RG = 2, RD = 4, MAXE = 96;
constexpr size_t kDown = 2ull * FF * 1024, kGS = kDown + (size_t) H * 256, kDS = kGS + 2ull * FF * 64, kGD = kDS + (size_t) H * 16, kDD = kGD + 2ull * FF * 32, kBytes = kDD + (size_t) H * 8;
constexpr size_t kRow = 880, kUp = 512 * kRow, kDn = 2 * kUp, kDRow = 220, kBlob = kDn + 2048 * kDRow;   // the GGUF blob: gate, up, down
struct Hot { const uint8_t* slot; int g, pad; };
struct State {
    bool ready = false; unsigned long long base = 0; uint32_t n_key = 0; uint32_t* key = nullptr;   // (pointer - base) >> 16 -> id + 1
    unsigned long long *ptr = nullptr, *fp = nullptr; uint32_t *side = nullptr, *count = nullptr; uint8_t* pool = nullptr;
    float4 *a = nullptr, *mid = nullptr; float *st = nullptr, *mst = nullptr; Hot* hot = nullptr; int32_t *cold = nullptr, *n_hot = nullptr, *n_cold = nullptr;
};
State S;
__device__ __forceinline__ unsigned long long print_of(unsigned long long p) { const auto q = [&](size_t o) { return *(const volatile unsigned long long*) (p + o); }; return q(64) ^ q(kUp + 4096) * 3 ^ q(kDn + 8192) * 5 ^ q(kBlob - 8) * 7; }
__global__ __launch_bounds__(128) void split_kernel(State s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, int toks) {
    __shared__ unsigned m[4]; const int g = threadIdx.x, lane = g & 31, warp = g >> 5, n = min(*n_groups, 128); const uint8_t* slot = nullptr;
    if (g < n && grp_start[g + 1] > grp_start[g]) { const unsigned long long p = grp_ptr[g], k = (p - s.base) >> 16;
        if (p >= s.base && k < s.n_key) { uint32_t id = s.key[k];
            if (id-- != 0 && s.ptr[id] == p) { atomicAdd(s.count + id, (unsigned) (grp_start[g + 1] - grp_start[g])); const uint32_t q = s.side[id]; bool ok = q != 0 && print_of(p) == s.fp[id];
                for (int e = grp_start[g]; ok && e < grp_start[g + 1]; ++e) ok = ent_tok[e] >= 0 && ent_tok[e] < toks;
                if (ok) slot = s.pool + (size_t) (q - 1) * kBytes; } } }
    const unsigned b = __ballot_sync(0xffffffffu, slot != nullptr); if (lane == 0) m[warp] = b;
    __syncthreads();
    int before = __popc(b & ((1u << lane) - 1)), total = 0;
    for (int w = 0; w < 4; ++w) { const int c = __popc(m[w]); if (w < warp) before += c; total += c; }
    if (g < n) { if (slot) { Hot h; h.slot = slot; h.g = g; h.pad = 0; s.hot[before] = h; } else s.cold[g - before] = g; }
    if (g == 0) { *s.n_hot = total; *s.n_cold = n - total; }
}
// activations to FP32, and for each 32 codes the start value -(mantissa bias + 7.5) * activation
__global__ void act_kernel(const block_q8_1* __restrict__ xq, float4* __restrict__ a, float* __restrict__ st, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x; if (i >= n) return; const int g = i % 64, t = i / 64; const block_q8_1& b = xq[i]; const float d = __low2float(b.ds); float s = 0;
#pragma unroll
    for (int f = 0; f < 8; ++f) { const float4 v = make_float4(b.qs[f * 4] * d, b.qs[f * 4 + 1] * d, b.qs[f * 4 + 2] * d, b.qs[f * 4 + 3] * d); a[t * 512 + (g / 32 * 8 + f) * 32 + g % 32] = v; s += (v.x + v.z) * -263.5f + (v.y + v.w) * -23.5f; }
    st[i] = s;
}
__global__ void starts_kernel(const float4* __restrict__ x, float* __restrict__ st, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x; if (i >= n) return; const int c = i / 16, g = i % 16; float s = 0;
#pragma unroll
    for (int f = 0; f < 8; ++f) { const float4 v = x[c * 128 + f * 16 + g]; s += (v.x + v.z) * -263.5f + (v.y + v.w) * -23.5f; }
    st[i] = s;
}
__device__ __forceinline__ float inject(unsigned v, unsigned mask, unsigned base) { unsigned r; asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(v), "r"(mask), "r"(base)); return __uint_as_float(r); }
__device__ __forceinline__ float4 codes(unsigned v, int h) { const unsigned a = h ? v >> 1 : v << 15, b = h ? v >> 9 : v << 7; return make_float4(inject(a, 0x00078000u, 0x43800000u), inject(a, 0x00780000u, 0x41800000u), inject(b, 0x00078000u, 0x43800000u), inject(b, 0x00780000u, 0x41800000u)); }
__device__ __forceinline__ float dot4(float4 q, float4 x, float z) { z = __fmaf_rn(q.x, x.x, z); z = __fmaf_rn(q.y, x.y, z); z = __fmaf_rn(q.z, x.z, z); return __fmaf_rn(q.w, x.w, z); }
// RG rows of gate and the same rows of up, T tokens
template <int T> __device__ __forceinline__ void gu_rows(const uint8_t* __restrict__ slot, int row0, int lane, const int32_t* __restrict__ tok, int c, const float4* __restrict__ a, const float* __restrict__ st, float* __restrict__ out) {
    const unsigned* __restrict__ pw = (const unsigned*) slot; const uint8_t* __restrict__ psc = slot + kGS; const float* __restrict__ pd = (const float*) (slot + kGD); int tk[T]; float acc[2 * RG][T] = {};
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
                for (int r = 0; r < 2 * RG; ++r) { const float4 q = codes(v[r], h);
#pragma unroll
                    for (int t = 0; t < T; ++t) p[r][t] = dot4(q, x[t], p[r][t]); } } }
#pragma unroll
        for (int r = 0; r < 2 * RG; ++r) { const int i = r / RG * FF + row0 + r % RG; const float sc = float(__ldg(psc + i * 64 + set * 32 + lane)) * 2.0f * __ldg(pd + i * 8 + set * 4 + lane / 8);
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
__global__ __launch_bounds__(32) void gu_kernel(const Hot* __restrict__ hot, const int32_t* __restrict__ n_hot, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_tok, const float4* __restrict__ a, const float* __restrict__ st, float* __restrict__ out) {
    const int j = blockIdx.y; if (j >= *n_hot) return; const uint8_t* slot = hot[j].slot; const int g = hot[j].g, e1 = grp_start[g + 1], row0 = blockIdx.x * RG, lane = threadIdx.x;
    for (int c = grp_start[g]; c < e1; c += 4) switch (min(4, e1 - c)) { case 1: gu_rows<1>(slot, row0, lane, ent_tok, c, a, st, out); break; case 2: gu_rows<2>(slot, row0, lane, ent_tok, c, a, st, out); break; case 3: gu_rows<3>(slot, row0, lane, ent_tok, c, a, st, out); break; default: gu_rows<4>(slot, row0, lane, ent_tok, c, a, st, out); }
}
// 2 RD rows of down: lanes 0-15 hold the 16 groups of RD rows, lanes 16-31 those of the next RD rows
template <int T> __device__ __forceinline__ void down_rows(const uint8_t* __restrict__ slot, int b, int lane, const int32_t* __restrict__ dst, int c, const float4* __restrict__ a, const float* __restrict__ st, float* __restrict__ out) {
    const unsigned* __restrict__ pw = (const unsigned*) (slot + kDown); const uint8_t* __restrict__ psc = slot + kDS; const float* __restrict__ pd = (const float*) (slot + kDD); const int g = lane & 15; float p[RD][T];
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
            for (int r = 0; r < RD; ++r) { const float4 q = codes(v[r], h);
#pragma unroll
                for (int t = 0; t < T; ++t) p[r][t] = dot4(q, x[t], p[r][t]); } } }
#pragma unroll
    for (int r = 0; r < RD; ++r) { const int i = b * RD + r; const float sc = float(__ldg(psc + i * 32 + lane)) * 2.0f * __ldg(pd + i * 4 + lane / 8);
#pragma unroll
        for (int t = 0; t < T; ++t) { float z = sc * p[r][t];
#pragma unroll
            for (int d = 8; d; d /= 2) z += __shfl_down_sync(0xffffffffu, z, d);
            if (g == 0) out[(size_t) dst[c + t] * H + b * 2 * RD + (lane >> 4) * RD + r] = z; } }
}
__global__ __launch_bounds__(32) void down_kernel(const Hot* __restrict__ hot, const int32_t* __restrict__ n_hot, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_dst, const float4* __restrict__ a, const float* __restrict__ st, float* __restrict__ out) {
    const int j = blockIdx.y; if (j >= *n_hot) return; const uint8_t* slot = hot[j].slot; const int g = hot[j].g, e1 = grp_start[g + 1], b = blockIdx.x, lane = threadIdx.x;
    for (int c = grp_start[g]; c < e1; c += 4) switch (min(4, e1 - c)) { case 1: down_rows<1>(slot, b, lane, ent_dst, c, a, st, out); break; case 2: down_rows<2>(slot, b, lane, ent_dst, c, a, st, out); break; case 3: down_rows<3>(slot, b, lane, ent_dst, c, a, st, out); break; default: down_rows<4>(slot, b, lane, ent_dst, c, a, st, out); }
}
// one thread for each 32 weights: the production decoder, then the code; `bad` counts weights that are not 2 * code - 15
__global__ __launch_bounds__(256) void convert_kernel(const uint32_t* ids, const unsigned long long* ptr, uint8_t* pool, unsigned long long* fp, long long n, unsigned* bad) {
    constexpr int GU = 2 * FF * 64, DN = H * 16; const long long i = (long long) blockIdx.x * 256 + threadIdx.x; if (i >= n * (GU + DN)) return;
    const long long e = i / (GU + DN); const int q = int(i % (GU + DN)); const unsigned long long p = ptr[ids[e]]; uint8_t* o = pool + (size_t) e * kBytes; const bool dn = q >= GU; const int items = dn ? 16 : 64, z = dn ? q - GU : q, row = z / items, k = z % items;
    const uint8_t* wr = (const uint8_t*) p + (dn ? kDn + row * kDRow : row * kRow); const auto w = Split<21>::load<false>(wr, k / 8, Fmt<21>::step * (k % 8), nullptr);
    const int pr = row / (2 * RD) * RD + row % RD, sub = row % (2 * RD) / RD; bool ok = true;
    for (int u = 0; u < 4; ++u) { unsigned v = 0;
        for (int b = 0; b < 8; ++b) { const int x = (int) (int8_t) ((uint32_t) w.g[2 * u + b / 4] >> (8 * (b % 4))); ok = ok && (x & 1) && x >= -15 && x <= 15; v |= (unsigned) ((x + 15) >> 1 & 15) << (4 * b); }
        if (dn) ((unsigned*) (o + kDown))[pr * 128 + u * 32 + sub * 16 + k] = v; else ((unsigned*) o)[row * 256 + (k / 32 * 4 + u) * 32 + k % 32] = v; }
    if (dn) o[kDS + pr * 32 + sub * 16 + k] = (uint8_t) w.ls; else o[kGS + row * 64 + k] = (uint8_t) w.ls;
    if (k % 8 == 0) { const float d = __half2float(((const block_iq3_s*) wr + k / 8)->d); if (dn) ((float*) (o + kDD))[pr * 4 + sub * 2 + k / 8] = d; else ((float*) (o + kGD))[row * 8 + k / 8] = d; }
    if (q == 0) fp[ids[e]] = print_of(p);
    if (!ok) atomicAdd(bad, 1u);
}
bool fits(const NativeExpertLayout& L, int64_t cap_groups, int64_t cap_entries) {
    return S.ready && L.gu_type == 21 && L.d_type == 21 && L.n_embd == H && L.n_ff == FF && L.had_block == 0 && L.tail_off == 0 && L.up_off == kUp && L.down_off == kDn && cap_groups <= MAXE && cap_entries <= MAXE && cap_entries % 8 == 0;
}
void launch(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const block_q8_1* X, block_q8_1* hq, float* out, cudaStream_t s) {
    const int toks = int(cap_entries / 8), na = toks * 64, nm = int(cap_entries) * 16;
    split_kernel<<<1, 128, 0, s>>>(S, grp_ptr, grp_start, n_groups, ent_tok, toks);
    act_kernel<<<(na + 255) / 256, 256, 0, s>>>(X, S.a, S.st, na);
    gu_kernel<<<dim3(FF / RG, (unsigned) cap_groups), 32, 0, s>>>(S.hot, S.n_hot, grp_start, ent_tok, S.a, S.st, (float*) S.mid);
    starts_kernel<<<(nm + 255) / 256, 256, 0, s>>>(S.mid, S.mst, nm);
    down_kernel<<<dim3(H / (2 * RD), (unsigned) cap_groups), 32, 0, s>>>(S.hot, S.n_hot, grp_start, ent_dst, S.mid, S.mst, out);
    launch_pdl(native_gu_fused_kernel<21, 256, true>, dim3((unsigned) (L.n_ff / 32), (unsigned) cap_groups), dim3(256), (size_t) LDS_NT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1), s, grp_ptr, grp_start, (const int32_t*) S.n_cold, ent_tok, X, L, hq, (const int32_t*) S.cold);
    launch_pdl(native_down_lds_kernel<21, 256, true>, dim3((unsigned) ((L.n_embd + LDS_RB - 1) / LDS_RB), (unsigned) cap_groups), dim3(256), (size_t) LDS_NT * (size_t) (L.n_ff / 32) * sizeof(block_q8_1), s, grp_ptr, grp_start, (const int32_t*) S.n_cold, ent_dst, hq, L, out, (const int32_t*) S.cold);
}
int g_ids = 0, g_copies = 0;
void save() {
    const char* f = std::getenv("STRATA_EXP_D_SAVE"); if (!S.ready) return; std::vector<uint32_t> c(g_ids), o(g_ids), sd(g_ids); if (cudaMemcpy(c.data(), S.count, c.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess || cudaMemcpy(sd.data(), S.side, sd.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { std::fprintf(stderr, "STRATA_EXP_D: no counts at exit\n"); return; }
    double all = 0, hot = 0, top = 0; for (int i = 0; i < g_ids; ++i) { o[i] = i; all += c[i]; if (sd[i]) hot += c[i]; } std::stable_sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return c[a] > c[b]; }); for (int i = 0; i < g_copies; ++i) top += c[o[i]];
    std::fprintf(stderr, "STRATA_EXP_D: %.0f uses of IQ3_S experts, %.1f %% on a copy; the %d most used of this run would cover %.1f %%\n", all, 100 * hot / std::max(all, 1.0), g_copies, 100 * top / std::max(all, 1.0));
    if (f) if (FILE* w = std::fopen(f, "wb")) { std::fwrite(o.data(), 4, o.size(), w); std::fclose(w); }
}
}  // namespace junk
