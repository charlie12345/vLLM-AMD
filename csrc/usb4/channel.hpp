// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "tbstream_set.hpp"

namespace strix_usb4 {

enum DType : int { kBF16 = 0, kF16 = 1, kF32 = 2, kI8 = 3 };
enum OpKind : std::uint32_t { kExchange = 1, kSend = 2, kRecv = 3 };

// Coherent host page shared by the GPU kernels and the progress thread. Each word the two
// sides write sits on its own cache line.
struct alignas(64) HostCtl {
  std::uint64_t tx_seq;        // GPU -> CPU: last published op
  std::uint64_t pad0[7];
  std::uint64_t rx_seq;        // CPU -> GPU: last finished op
  std::uint64_t pad1[7];
  std::uint64_t desc_bytes[2]; // GPU -> CPU: op payload size indexed by seq & 1
  std::uint64_t desc_kind[2];  // GPU -> CPU: OpKind indexed by seq & 1
  std::uint64_t pad2[4];
  std::uint64_t abort;         // CPU -> GPU: transport failed, release every waiter
  std::uint64_t pad3[7];
  std::uint64_t gpu_timeout;   // GPU -> CPU: a finish kernel gave up waiting
  std::uint64_t pad4[7];
};

struct DevState {             // device memory, advanced only by kernels (graph-replay safe)
  std::uint64_t seq;
  std::uint32_t blocks_done;
  std::uint32_t error;
  std::uint64_t gate;         // last op block 0 saw complete; other blocks wait on this (L2), not host memory
};

std::size_t dtype_size(int dtype);

class Channel {
 public:
  Channel(std::vector<std::string> paths, int rank, std::size_t capacity, int open_timeout_ms);
  Channel(std::vector<int> fds, int rank, std::size_t capacity);  // test form (socketpairs)
  ~Channel();

  // After both ranks opened (control-plane barrier): pair the streams, start the progress thread.
  std::string pair(std::uint64_t nonce, int timeout_ms);

  // All launches go on `s` and are capturable.
  // split_wait: wait for the peer in a separate one-block kernel before the sum, so a pending
  // reduction holds one wave instead of every resident block of the sum grid (comm/compute overlap).
  void all_reduce(void* out, const void* in, std::size_t numel, int dtype, hipStream_t s, bool split_wait = false);
  // Decode all-reduce + residual add + RMSNorm (single-block <= 16 KiB, multi-block <= ar_rms_max_).
  // Returns false (nothing launched) when the shape does not qualify.
  bool allreduce_add_rmsnorm(void* out, void* res_out, const void* in, const void* res, const void* weight, int rows,
                             int H, float eps, int dtype, hipStream_t s);
  void swap(void* dst, const void* src, std::size_t bytes, hipStream_t s);
  void send(const void* src, std::size_t bytes, hipStream_t s);
  void recv(void* dst, std::size_t bytes, hipStream_t s);
  // Host-direct one-way transfer over the paired tbstreams (for weight loading):
  // quiesces GPU ops and transfers plain CPU buffers directly without launching any GPU
  // kernels or touching the GPU ring (prevents desktop compositor stalls during load).
  void host_send(const void* src, std::size_t bytes, std::uint64_t seq);
  void host_recv(void* dst, std::size_t bytes, std::uint64_t seq);

  bool quiesce(int timeout_ms);
  bool goodbye(int timeout_ms);  // stops the progress thread, then the stream goodbye barrier
  void close();
  std::string error() const;
  void check_healthy() const;
  std::string stats() const;
  int rank() const { return rank_; }

 private:
  void init_buffers();
  void start_progress();
  void stop_progress();
  void progress_loop();
  void fail(const std::string& why);
  void launch_post(const void* src, std::size_t bytes, std::uint32_t kind, hipStream_t s);
  void launch_finish_sum(void* out, const void* a, std::size_t n, int dtype, int seq_lag, hipStream_t s);
  std::uint64_t timeout_ticks() const;

  TbStreamSet streams_;
  int rank_;
  std::size_t capacity_;
  std::size_t slot_stride_ = 0;
  std::size_t pipe_chunk_ = 0;
  int timeout_ms_ = 600000;
  int idle_spin_us_ = 20000;
  int progress_cpu_ = -1;
  unsigned max_blocks_ = 80;
  bool fused_small_ = true;
  std::size_t fused_max_ = 16384;
  std::size_t ar_rms_max_ = 262144;
  std::uint64_t wall_khz_ = 100000;

  HostCtl* ctl_ = nullptr;
  HostCtl* ctl_dev_ = nullptr;
  std::uint8_t* tx_ = nullptr;
  std::uint8_t* rx_ = nullptr;
  std::uint8_t* tx_dev_ = nullptr;
  std::uint8_t* rx_dev_ = nullptr;
  DevState* st_ = nullptr;

  std::thread progress_;
  std::atomic<bool> stop_{false};
  mutable std::mutex err_mu_;
  std::string error_;
};

}  // namespace strix_usb4
