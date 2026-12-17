#include "qvac_grid/common/sha256.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#define QVAC_GRID_SHA_NI 1
#endif
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#define QVAC_GRID_SHA_ARM 1
#if defined(__clang__)
#define QVAC_GRID_SHA_ARM_TARGET __attribute__((target("sha2")))
#else
#define QVAC_GRID_SHA_ARM_TARGET __attribute__((target("+crypto")))
#endif
#endif

namespace qvac_grid {
namespace {
// FIPS 180-4, section 4.2.2. Unsigned arithmetic is modulo 2^32.
alignas(16) constexpr std::uint32_t k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

void portable(std::uint32_t* state, const unsigned char* data, std::size_t blocks) {
  while (blocks--) {
    std::uint32_t w[64];
    for (unsigned i = 0; i < 16; ++i) {
      w[i] = (std::uint32_t(data[4*i]) << 24) |
             (std::uint32_t(data[4*i+1]) << 16) |
             (std::uint32_t(data[4*i+2]) << 8) | data[4*i+3];
    }
    for (unsigned i = 16; i < 64; ++i) {
      const auto x = w[i-15], y = w[i-2];
      w[i] = w[i-16] + (std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3)) +
             w[i-7] + (std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10));
    }
    auto a=state[0], b=state[1], c=state[2], d=state[3];
    auto e=state[4], f=state[5], g=state[6], h=state[7];
    for (unsigned i = 0; i < 64; ++i) {
      const auto t1 = h + (std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25)) +
                      ((e & f) ^ (~e & g)) + k[i] + w[i];
      const auto t2 = (std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22)) +
                      ((a & b) ^ (a & c) ^ (b & c));
      h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    state[0]+=a; state[1]+=b; state[2]+=c; state[3]+=d;
    state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
    data += 64;
  }
}

#if QVAC_GRID_SHA_NI
// SHA256RNDS2 holds ABEF and CDGH in reversed lane order. Message words
// remain in natural order; MSG1/MSG2 expand four words at a time.
template<std::size_t Group>
__attribute__((target("sha,ssse3,sse4.1"), always_inline))
inline void ni_round(__m128i& abef, __m128i& cdgh, __m128i* w) {
  constexpr auto i = Group % 4;
  if constexpr (Group >= 4) {
    auto next = _mm_sha256msg1_epu32(w[i], w[(i+1)%4]);
    next = _mm_add_epi32(next, _mm_alignr_epi8(w[(i+3)%4], w[(i+2)%4], 4));
    w[i] = _mm_sha256msg2_epu32(next, w[(i+3)%4]);
  }
  auto wk = _mm_add_epi32(w[i], _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(k + 4*Group)));
  cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
  wk = _mm_shuffle_epi32(wk, 0x0e);
  abef = _mm_sha256rnds2_epu32(abef, cdgh, wk);
}
template<std::size_t... Group>
__attribute__((target("sha,ssse3,sse4.1"), always_inline))
inline void ni_rounds(__m128i& abef, __m128i& cdgh, __m128i* w,
                      std::index_sequence<Group...>) {
  (ni_round<Group>(abef, cdgh, w), ...);
}
__attribute__((target("sha,ssse3,sse4.1")))
void sha_ni(std::uint32_t* state, const unsigned char* data, std::size_t blocks) {
  auto abcd = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state));
  auto efgh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state+4));
  auto tmp = _mm_shuffle_epi32(abcd, 0xb1);
  efgh = _mm_shuffle_epi32(efgh, 0x1b);
  auto abef = _mm_alignr_epi8(tmp, efgh, 8);
  auto cdgh = _mm_blend_epi16(efgh, tmp, 0xf0);
  const auto endian = _mm_setr_epi8(3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12);
  while (blocks--) {
    const auto saved0 = abef, saved1 = cdgh;
    __m128i w[4];
    for (unsigned i = 0; i < 4; ++i)
      w[i] = _mm_shuffle_epi8(_mm_loadu_si128(
          reinterpret_cast<const __m128i*>(data + 16*i)), endian);
    ni_rounds(abef, cdgh, w, std::make_index_sequence<16>{});
    abef = _mm_add_epi32(abef, saved0);
    cdgh = _mm_add_epi32(cdgh, saved1);
    data += 64;
  }
  tmp = _mm_shuffle_epi32(abef, 0x1b);
  cdgh = _mm_shuffle_epi32(cdgh, 0xb1);
  abcd = _mm_blend_epi16(tmp, cdgh, 0xf0);
  efgh = _mm_alignr_epi8(cdgh, tmp, 8);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(state), abcd);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(state+4), efgh);
}
bool has_sha_ni() noexcept {
  unsigned a, b, c, d;
  if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & bit_SSE4_1) || !(c & bit_SSSE3))
    return false;
  return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1u << 29));
}
#endif

#if QVAC_GRID_SHA_ARM
template<std::size_t Group>
QVAC_GRID_SHA_ARM_TARGET __attribute__((always_inline))
inline void arm_round(uint32x4_t& abcd, uint32x4_t& efgh, uint32x4_t* w) {
  constexpr auto i = Group % 4;
  if constexpr (Group >= 4)
    w[i] = vsha256su1q_u32(vsha256su0q_u32(w[i], w[(i+1)%4]),
                           w[(i+2)%4], w[(i+3)%4]);
  const auto wk = vaddq_u32(w[i], vld1q_u32(k + 4*Group));
  const auto old_abcd = abcd;
  abcd = vsha256hq_u32(abcd, efgh, wk);
  efgh = vsha256h2q_u32(efgh, old_abcd, wk);
}
template<std::size_t... Group>
QVAC_GRID_SHA_ARM_TARGET __attribute__((always_inline))
inline void arm_rounds(uint32x4_t& abcd, uint32x4_t& efgh, uint32x4_t* w,
                       std::index_sequence<Group...>) {
  (arm_round<Group>(abcd, efgh, w), ...);
}
QVAC_GRID_SHA_ARM_TARGET
void arm_sha2(std::uint32_t* state, const unsigned char* data, std::size_t blocks) {
  auto abcd = vld1q_u32(state), efgh = vld1q_u32(state+4);
  while (blocks--) {
    const auto saved0 = abcd, saved1 = efgh;
    uint32x4_t w[4];
    for (unsigned i = 0; i < 4; ++i) {
      auto bytes = vld1q_u8(data + 16*i);
      if constexpr (std::endian::native == std::endian::little)
        bytes = vrev32q_u8(bytes);
      w[i] = vreinterpretq_u32_u8(bytes);
    }
    arm_rounds(abcd, efgh, w, std::make_index_sequence<16>{});
    abcd = vaddq_u32(abcd, saved0);
    efgh = vaddq_u32(efgh, saved1);
    data += 64;
  }
  vst1q_u32(state, abcd); vst1q_u32(state+4, efgh);
}
bool has_arm_sha2() noexcept {
#if defined(__linux__)
  return (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0;
#elif defined(__APPLE__)
  int supported = 0;
  std::size_t size = sizeof(supported);
  return sysctlbyname("hw.optional.arm.FEAT_SHA256", &supported, &size, nullptr, 0) == 0 && supported;
#else
  return false;
#endif
}
#endif

Sha256Backend automatic_backend() noexcept {
#if QVAC_GRID_SHA_NI
  if (has_sha_ni()) return Sha256Backend::ShaNi;
#endif
#if QVAC_GRID_SHA_ARM
  if (has_arm_sha2()) return Sha256Backend::Armv8;
#endif
  return Sha256Backend::Portable;
}
}  // namespace

bool sha256_backend_available(Sha256Backend backend) noexcept {
  switch (backend) {
    case Sha256Backend::Auto: case Sha256Backend::Portable: return true;
#if QVAC_GRID_SHA_NI
    case Sha256Backend::ShaNi: { static const bool available = has_sha_ni(); return available; }
#endif
#if QVAC_GRID_SHA_ARM
    case Sha256Backend::Armv8: { static const bool available = has_arm_sha2(); return available; }
#endif
    default: return false;
  }
}
Sha256::Sha256(Sha256Backend backend) : compress_(portable) {
  static const auto selected = automatic_backend();
  if (backend == Sha256Backend::Auto) backend = selected;
  if (!sha256_backend_available(backend))
    throw std::invalid_argument("SHA-256 backend is not supported by this CPU/build");
#if QVAC_GRID_SHA_NI
  if (backend == Sha256Backend::ShaNi) compress_ = sha_ni;
#endif
#if QVAC_GRID_SHA_ARM
  if (backend == Sha256Backend::Armv8) compress_ = arm_sha2;
#endif
}
void Sha256::update(const unsigned char* data, std::size_t size) {
  if (size == 0) return;
  bytes_ += size;
  if (pending_size_) {
    const auto count = std::min(size, 64-pending_size_);
    std::memcpy(pending_.data()+pending_size_, data, count);
    pending_size_ += count; data += count; size -= count;
    if (pending_size_ == 64) {
      compress_(state_.data(), pending_.data(), 1);
      pending_size_ = 0;
    }
  }
  if (size >= 64) {
    const auto blocks = size/64;
    compress_(state_.data(), data, blocks);
    data += blocks*64; size %= 64;
  }
  if (size) {
    std::memcpy(pending_.data()+pending_size_, data, size);
    pending_size_ += size;
  }
}
std::array<unsigned char, 32> Sha256::digest() const {
  auto copy = *this;
  std::array<unsigned char, 128> tail{};
  tail[0] = 0x80;
  const auto padding = pending_size_ < 56 ? 56-pending_size_ : 120-pending_size_;
  const auto bits = bytes_*8;
  for (unsigned i=0; i<8; ++i) tail[padding+i] = static_cast<unsigned char>(bits >> (56-8*i));
  copy.update(tail.data(), padding+8);
  std::array<unsigned char, 32> output{};
  for (unsigned i=0; i<32; ++i)
    output[i] = static_cast<unsigned char>((copy.state_[i/4] >> (24-8*(i%4))) & 255);
  return output;
}
std::string Sha256::finish() const {
  const auto bytes = digest();
  constexpr char hex[] = "0123456789abcdef";
  std::string output(64, '0');
  for (unsigned i=0; i<32; ++i) {
    output[2*i] = hex[bytes[i] >> 4]; output[2*i+1] = hex[bytes[i] & 15];
  }
  return output;
}
std::string sha256_file(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("Could not open artifact " + path.string());
  Sha256 hash;
  std::array<unsigned char, 1024*1024> buffer;
  while (input) {
    input.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
    if (input.gcount() > 0) hash.update(buffer.data(), static_cast<std::size_t>(input.gcount()));
  }
  if (!input.eof()) throw std::runtime_error("Could not read artifact " + path.string());
  return hash.finish();
}
std::string sha256_hex(std::string_view bytes) {
  Sha256 hash;
  hash.update(bytes);
  return hash.finish();
}
}  // namespace qvac_grid
