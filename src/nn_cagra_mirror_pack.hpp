#ifndef FAISSR_NN_CAGRA_MIRROR_PACK_HPP
#define FAISSR_NN_CAGRA_MIRROR_PACK_HPP
#include <algorithm>
#include <cstddef>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif
namespace faissr {
#if defined(__SSE2__)
inline __m128 mirror_load4(const float* ptr) { return _mm_loadu_ps(ptr); }
inline __m128 mirror_load4(const double* ptr) {
  return _mm_movelh_ps(_mm_cvtpd_ps(_mm_loadu_pd(ptr)),
                      _mm_cvtpd_ps(_mm_loadu_pd(ptr + 2)));
}
#endif
// A source row window is transposed into row-major float32. All address
// arithmetic for the reference uses size_t, even within a bounded tile.
template<typename T>
void pack_mirror_rows(const T* x, float* dst, std::size_t stride,
                      int p, int first, int n) {
  const T* src = x + first;
  for (int c0 = 0; c0 < p; c0 += 16) {
    const int last = std::min(p,c0+16);
    int i = 0;
#if defined(__SSE2__)
    for (; i+4 <= n; i += 4) {
      int c = c0;
      for (; c+4 <= last; c += 4) {
        auto* col = src + stride*c + i;
        __m128 a = mirror_load4(col);
        __m128 b = mirror_load4(col+stride);
        __m128 d = mirror_load4(col+2*stride);
        __m128 e = mirror_load4(col+3*stride);
        _MM_TRANSPOSE4_PS(a,b,d,e);
        float* out = dst+i*p+c;
        _mm_storeu_ps(out,a);
        _mm_storeu_ps(out+p,b);
        _mm_storeu_ps(out+2*p,d);
        _mm_storeu_ps(out+3*p,e);
      }
      for (; c < last; ++c)
        for(int j=0;j<4;++j)
          dst[(i+j)*p+c] = static_cast<float>(src[stride*c+i+j]);
    }
#endif
    for (; i < n; ++i)
      for (int c = c0; c < last; ++c)
        dst[i*p+c] = static_cast<float>(src[stride*c+i]);
  }
}
}
#endif
