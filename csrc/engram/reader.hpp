// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 Engram row reader (graph-capturable GPU <-> host handshake), see reader.hip.
#pragma once

#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strix_engram {

struct alignas(64) Ctl {      // coherent host page, one written word per cache line
  std::uint64_t req_seq;      // GPU -> CPU
  std::uint64_t pad0[7];
  std::uint64_t done_seq;     // CPU -> GPU
  std::uint64_t pad1[7];
  std::uint64_t req_t;        // GPU -> CPU: tokens in the request
  std::uint64_t req_table;    // GPU -> CPU: which Engram table (layer)
  std::uint64_t pad2[6];
  std::uint64_t gpu_timeout;  // GPU -> CPU
  std::uint64_t pad3[7];
};

struct Dev {                  // device memory, advanced only by kernels
  std::uint64_t seq;
  std::uint64_t gate;
  std::uint32_t error;
  std::uint32_t pad;
};

struct Head {                 // one hash head's rows: [rows][264] at `offset` in `path`
  std::string path;
  std::int64_t offset = 0;
  std::int64_t rows = 0;
  std::int64_t first_row = 0; // global row id of its first row
  const std::uint8_t* base = nullptr;
};

struct Table {                // this rank's heads of one Engram layer, in head order
  std::vector<Head> heads;
};

class Reader {
 public:
  Reader(const std::vector<Table>& tables, int max_tokens, int threads);
  ~Reader();
  // ids: [T][ids_stride] int64 global rows (all heads); head_start = first local head column;
  // out: bf16 [T][P][256] with row stride out_t_stride elements. Capturable.
  void lookup(int table, const std::int64_t* ids, int ids_stride, int T, int head_start, std::uint16_t* out,
              std::int64_t out_t_stride, hipStream_t s);
  // lookup() split in two: publish() posts the request (call it early: the host gather overlaps GPU work),
  // wait() blocks on it and dequantises into out. Same contract as lookup() otherwise.
  void publish(int table, const std::int64_t* ids, int ids_stride, int T, int head_start, hipStream_t s);
  void wait(int table, int T, std::uint16_t* out, std::int64_t out_t_stride, hipStream_t s);
  std::string status() const;

 private:
  void loop();
  void worker_loop(int wid);
  void gather(int table, std::size_t lo, std::size_t hi);

  std::vector<Table> tables_;
  std::vector<std::pair<void*, std::size_t>> maps_;
  std::vector<std::int64_t*> head_dev_;
  int max_tokens_ = 0, max_p_ = 0, workers_ = 1;
  Ctl* ctl_ = nullptr;
  Ctl* ctl_dev_ = nullptr;
  std::int64_t* req_ = nullptr;
  std::int64_t* req_dev_ = nullptr;
  std::uint8_t* rows_ = nullptr;
  std::uint8_t* rows_dev_ = nullptr;
  Dev* st_ = nullptr;
  std::uint64_t timeout_ticks_ = 0;
  std::atomic<bool> stop_{false};
  alignas(64) std::atomic<std::uint64_t> job_seq_{0};
  int job_table_ = 0;
  std::size_t job_n_ = 0;
  alignas(64) std::atomic<int> job_done_{0};
  std::vector<std::thread> pool_;
  std::thread thread_;
};

}  // namespace strix_engram
