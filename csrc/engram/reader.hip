// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 Engram row reader, safe to record into HIP graphs (K7).
//
// One lookup = two kernels on the caller's stream plus work on a persistent host thread, the same
// handshake as the USB4 channel (csrc/usb4/channel.hip):
//   publish kernel  turns this rank's hash ids into local row numbers, writes them to a coherent host
//                   page, takes the next sequence number from a device-resident counter and publishes
//                   req_seq (system-scope release).
//   host thread     spins on req_seq, copies each row (264 bytes: 256 FP8-E4M3 + 8 E8M0 scales) from the
//                   memory-mapped table files into a coherent host buffer (page-cache hits are a memcpy;
//                   misses fault in from NVMe, spread over a few worker threads), then publishes done_seq.
//   wait kernel     block 0 polls done_seq, opens a device-memory gate for the other blocks, and every
//                   block dequantises its rows to bf16 into the caller's output.
// Nothing replay-dependent is baked in at capture: the sequence lives in device memory and advances on
// every replay; T is the graph's batch size. A missing host thread or a stuck read times out (error flag)
// instead of hanging the GPU forever.
#include "reader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strix_engram {
namespace {

using Clock = std::chrono::steady_clock;
constexpr int kRow = 264;
constexpr std::size_t kPoolMinRows = 256;

void check(hipError_t e, const char* what) {
  if (e != hipSuccess) throw std::runtime_error(std::string("strix_engram: ") + what + ": " + hipGetErrorString(e));
}

__device__ inline void store_release_sys(std::uint64_t* p, std::uint64_t v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ inline std::uint64_t load_acquire_sys(std::uint64_t* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// grid 1 block: ids [T][ncols] int64 (global rows of all hash heads) -> local rows of heads [h0, h0+P)
__global__ void publish_kernel(const std::int64_t* __restrict__ ids, int ids_stride, int T, int h0, int P,
                               const std::int64_t* __restrict__ first_row, const std::int64_t* __restrict__ nrows,
                               int table, std::int64_t* __restrict__ req, Ctl* ctl, Dev* st) {
  for (int i = threadIdx.x; i < T * P; i += blockDim.x) {
    const int t = i / P, j = i % P;
    std::int64_t r = ids[static_cast<std::int64_t>(t) * ids_stride + h0 + j] - first_row[j];
    r = r < 0 ? 0 : (r >= nrows[j] ? nrows[j] - 1 : r);  // warm-up / dummy runs pass arbitrary ids
    req[i] = r;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const std::uint64_t seq = st->seq + 1;
    st->seq = seq;
    ctl->req_t = static_cast<std::uint64_t>(T);
    ctl->req_table = static_cast<std::uint64_t>(table);
    __threadfence_system();
    store_release_sys(&ctl->req_seq, seq);
  }
}

// grid (ceil(T*P / 8)), 256 threads: 8 rows per block, 32 lanes per row (8 values each)
__global__ void wait_dequant_kernel(Ctl* ctl, Dev* st, const std::uint8_t* __restrict__ rows, int T, int P,
                                    std::uint16_t* __restrict__ out, std::int64_t out_t_stride,
                                    std::uint64_t timeout_ticks) {
  __shared__ int ok;
  if (threadIdx.x == 0) {
    const std::uint64_t seq = st->seq;
    int good = 1;
    if (blockIdx.x == 0) {
      const std::uint64_t t0 = wall_clock64();
      unsigned polls = 0;
      while (load_acquire_sys(&ctl->done_seq) < seq) {
        if ((++polls & 255u) == 0u && wall_clock64() - t0 > timeout_ticks) {
          st->error = 1;
          store_release_sys(&ctl->gpu_timeout, 1);
          good = 0;
          break;
        }
        __builtin_amdgcn_s_sleep(2);
      }
      __hip_atomic_store(&st->gate, good ? seq : ~0ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      std::uint64_t g;
      while ((g = __hip_atomic_load(&st->gate, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) < seq)
        __builtin_amdgcn_s_sleep(1);
      good = g == ~0ull ? 0 : 1;
      if (good) __atomic_thread_fence(__ATOMIC_ACQUIRE);
    }
    ok = good;
  }
  __syncthreads();
  const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= T * P) return;
  const int t = row / P, j = row % P;
  std::uint16_t* o = out + static_cast<std::int64_t>(t) * out_t_stride + static_cast<std::int64_t>(j) * 256 + lane * 8;
  if (!ok) {
    for (int i = 0; i < 8; ++i) o[i] = 0;
    return;
  }
  const std::uint8_t* src = rows + static_cast<std::int64_t>(row) * kRow;
  const float sc = __uint_as_float(static_cast<std::uint32_t>(src[256 + lane / 4]) << 23);  // E8M0 per 32 values
  const uint2 v = *reinterpret_cast<const uint2*>(src + lane * 8);
  const std::uint32_t w[2] = {v.x, v.y};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t b = (w[i / 4] >> (8 * (i % 4))) & 0xFFu;
    // E4M3 (fn) -> f32
    const std::uint32_t s = (b & 0x80u) << 24, e = (b >> 3) & 0xFu, m = b & 0x7u;
    float f;
    if (e == 0) f = static_cast<float>(m) * 0.001953125f;  // m * 2^-9
    else f = __uint_as_float((e + 120) << 23 | (m << 20));
    f = __uint_as_float(__float_as_uint(f) | s) * sc;
    std::uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    o[i] = static_cast<std::uint16_t>(u >> 16);
  }
}

}  // namespace

Reader::Reader(const std::vector<Table>& tables, int max_tokens, int threads) : tables_(tables) {
  max_p_ = 0;
  for (auto& t : tables_) {
    max_p_ = std::max<int>(max_p_, static_cast<int>(t.heads.size()));
    for (auto& h : t.heads) {
      const int fd = ::open(h.path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) throw std::runtime_error("strix_engram: cannot open " + h.path);
      const long pg = ::sysconf(_SC_PAGESIZE);
      const std::int64_t start = h.offset / pg * pg;
      const std::size_t len = static_cast<std::size_t>(h.offset - start + h.rows * kRow);
      void* p = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, start);
      ::close(fd);
      if (p == MAP_FAILED) throw std::runtime_error("strix_engram: mmap failed for " + h.path);
      ::madvise(p, len, MADV_RANDOM);
      maps_.push_back({p, len});
      h.base = static_cast<const std::uint8_t*>(p) + (h.offset - start);
    }
  }
  max_tokens_ = max_tokens;
  const std::size_t rows = static_cast<std::size_t>(max_tokens) * max_p_;
  const unsigned coherent = hipHostMallocMapped | hipHostMallocCoherent;
  check(hipHostMalloc(reinterpret_cast<void**>(&ctl_), sizeof(Ctl), coherent), "hipHostMalloc ctl");
  std::memset(ctl_, 0, sizeof(Ctl));
  check(hipHostMalloc(reinterpret_cast<void**>(&req_), rows * sizeof(std::int64_t), coherent), "hipHostMalloc req");
  check(hipHostMalloc(reinterpret_cast<void**>(&rows_), rows * kRow, coherent), "hipHostMalloc rows");
  check(hipHostGetDevicePointer(reinterpret_cast<void**>(&ctl_dev_), ctl_, 0), "dev ptr ctl");
  check(hipHostGetDevicePointer(reinterpret_cast<void**>(&req_dev_), req_, 0), "dev ptr req");
  check(hipHostGetDevicePointer(reinterpret_cast<void**>(&rows_dev_), rows_, 0), "dev ptr rows");
  check(hipMalloc(reinterpret_cast<void**>(&st_), sizeof(Dev)), "hipMalloc dev");
  check(hipMemset(st_, 0, sizeof(Dev)), "memset dev");
  for (std::size_t ti = 0; ti < tables_.size(); ++ti) {
    std::vector<std::int64_t> fr, nr;
    for (auto& h : tables_[ti].heads) {
      fr.push_back(h.first_row);
      nr.push_back(h.rows);
    }
    std::int64_t* d = nullptr;
    check(hipMalloc(reinterpret_cast<void**>(&d), 2 * fr.size() * sizeof(std::int64_t)), "hipMalloc heads");
    check(hipMemcpy(d, fr.data(), fr.size() * sizeof(std::int64_t), hipMemcpyHostToDevice), "copy heads");
    check(hipMemcpy(d + fr.size(), nr.data(), nr.size() * sizeof(std::int64_t), hipMemcpyHostToDevice), "copy rows");
    head_dev_.push_back(d);
  }
  int dev = 0, khz = 0;
  check(hipGetDevice(&dev), "hipGetDevice");
  check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev), "wall clock");
  const char* to = std::getenv("VLLM_STRIX_ENGRAM_TIMEOUT_MS");
  timeout_ticks_ = static_cast<std::uint64_t>(khz > 0 ? khz : 100000) * (to ? std::atoi(to) : 30000);
  check(hipDeviceSynchronize(), "sync");
  workers_ = threads < 1 ? 1 : threads;
  stop_.store(false);
  for (int w = 1; w < workers_; ++w) pool_.emplace_back([this, w] { worker_loop(w); });
  thread_ = std::thread([this] { loop(); });
}

Reader::~Reader() {
  stop_.store(true);
  job_seq_.fetch_add(1, std::memory_order_release);  // wake workers blocked in wait(); they see stop_ and exit
  job_seq_.notify_all();
  if (thread_.joinable()) thread_.join();
  for (auto& t : pool_) {
    if (t.joinable()) t.join();
  }
  for (auto* d : head_dev_) (void)hipFree(d);
  if (st_) (void)hipFree(st_);
  if (rows_) (void)hipHostFree(rows_);
  if (req_) (void)hipHostFree(req_);
  if (ctl_) (void)hipHostFree(ctl_);
  for (auto& m : maps_) ::munmap(m.first, m.second);
}

void Reader::gather(int table, std::size_t lo, std::size_t hi) {
  const auto& heads = tables_[table].heads;
  const std::size_t P = heads.size();
  for (std::size_t i = lo; i < hi; ++i) {
    const auto& h = heads[i % P];
    std::memcpy(rows_ + i * kRow, h.base + req_[i] * kRow, kRow);
  }
}

void Reader::worker_loop(int wid) {
  std::uint64_t seen = 0;
  auto last = Clock::now();
  while (!stop_.load(std::memory_order_relaxed)) {
    const std::uint64_t seq = job_seq_.load(std::memory_order_acquire);
    if (seq == seen) {
      // short spin for back-to-back prefill jobs, then block (futex): idle workers must not burn cores
      // that vLLM, the USB4 progress thread and the reader's main thread need during decode
      if (Clock::now() - last < std::chrono::microseconds(200)) {
        __builtin_ia32_pause();
      } else {
        job_seq_.wait(seen, std::memory_order_acquire);
      }
      continue;
    }
    const std::size_t n = job_n_;
    const std::size_t per = (n + workers_ - 1) / workers_;
    const std::size_t a = static_cast<std::size_t>(wid) * per;
    const std::size_t b = std::min(n, a + per);
    if (a < b) gather(job_table_, a, b);
    seen = seq;
    job_done_.fetch_add(1, std::memory_order_release);
    last = Clock::now();
  }
}

void Reader::loop() {
  std::uint64_t done = 0;
  auto last = Clock::now();
  while (!stop_.load(std::memory_order_relaxed)) {
    const std::uint64_t seq = __atomic_load_n(&ctl_->req_seq, __ATOMIC_ACQUIRE);
    if (seq == done) {
      if (Clock::now() - last > std::chrono::milliseconds(20))
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      else
        __builtin_ia32_pause();
      continue;
    }
    const int table = static_cast<int>(ctl_->req_table);
    const std::size_t n = static_cast<std::size_t>(ctl_->req_t) * tables_[table].heads.size();
    if (workers_ > 1 && n >= kPoolMinRows) {  // prefill-sized jobs only; decode rows (12/token) stay here
      job_table_ = table;
      job_n_ = n;
      job_done_.store(0, std::memory_order_relaxed);
      job_seq_.store(seq, std::memory_order_release);
      job_seq_.notify_all();
      const std::size_t per = (n + workers_ - 1) / workers_;
      gather(table, 0, std::min(n, per));
      while (job_done_.load(std::memory_order_acquire) < workers_ - 1) __builtin_ia32_pause();
    } else {
      gather(table, 0, n);
    }
    done = seq;
    __atomic_store_n(&ctl_->done_seq, seq, __ATOMIC_RELEASE);
    last = Clock::now();
  }
}

void Reader::lookup(int table, const std::int64_t* ids, int ids_stride, int T, int head_start, std::uint16_t* out,
                    std::int64_t out_t_stride, hipStream_t s) {
  if (T <= 0) return;
  if (T > max_tokens_) throw std::runtime_error("strix_engram: batch larger than max_tokens");
  const int P = static_cast<int>(tables_[table].heads.size());
  const std::int64_t* hd = head_dev_[table];
  hipLaunchKernelGGL(publish_kernel, dim3(1), dim3(256), 0, s, ids, ids_stride, T, head_start, P, hd, hd + P, table,
                     req_dev_, ctl_dev_, st_);
  check(hipGetLastError(), "publish");
  hipLaunchKernelGGL(wait_dequant_kernel, dim3((T * P + 7) / 8), dim3(256), 0, s, ctl_dev_, st_, rows_dev_, T, P, out,
                     out_t_stride, timeout_ticks_);
  check(hipGetLastError(), "wait_dequant");
}

void Reader::publish(int table, const std::int64_t* ids, int ids_stride, int T, int head_start, hipStream_t s) {
  if (T <= 0) return;
  if (T > max_tokens_) throw std::runtime_error("strix_engram: batch larger than max_tokens");
  const int P = static_cast<int>(tables_[table].heads.size());
  const std::int64_t* hd = head_dev_[table];
  hipLaunchKernelGGL(publish_kernel, dim3(1), dim3(256), 0, s, ids, ids_stride, T, head_start, P, hd, hd + P, table,
                     req_dev_, ctl_dev_, st_);
  check(hipGetLastError(), "publish");
}

void Reader::wait(int table, int T, std::uint16_t* out, std::int64_t out_t_stride, hipStream_t s) {
  if (T <= 0) return;
  const int P = static_cast<int>(tables_[table].heads.size());
  hipLaunchKernelGGL(wait_dequant_kernel, dim3((T * P + 7) / 8), dim3(256), 0, s, ctl_dev_, st_, rows_dev_, T, P, out,
                     out_t_stride, timeout_ticks_);
  check(hipGetLastError(), "wait_dequant");
}

std::string Reader::status() const {
  return "requests=" + std::to_string(__atomic_load_n(&ctl_->req_seq, __ATOMIC_ACQUIRE)) +
         " done=" + std::to_string(__atomic_load_n(&ctl_->done_seq, __ATOMIC_ACQUIRE)) +
         " gpu_timeout=" + std::to_string(__atomic_load_n(&ctl_->gpu_timeout, __ATOMIC_ACQUIRE));
}

}  // namespace strix_engram
