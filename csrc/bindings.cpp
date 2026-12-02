// SPDX-License-Identifier: Apache-2.0
// Python bindings. Everything takes raw device pointers and a hipStream_t as integers, so the
// module has no torch C++ ABI dependency; the Python layer passes tensor.data_ptr() and
// torch.cuda.current_stream().cuda_stream.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "engram/reader.hpp"
#include "kernels/kernels.hpp"
#include "usb4/channel.hpp"

namespace py = pybind11;
using strix_engram::Reader;
using strix_usb4::Channel;

namespace {
inline void* P(std::uintptr_t p) { return reinterpret_cast<void*>(p); }
inline hipStream_t S(std::uintptr_t s) { return reinterpret_cast<hipStream_t>(s); }
}  // namespace

PYBIND11_MODULE(_C, m) {
  m.doc() = "vllm-strix native ops (USB4 channel, gfx1151 kernels)";

  py::class_<Channel>(m, "Channel")
      .def(py::init([](std::vector<std::string> paths, int rank, std::size_t capacity, int open_timeout_ms) {
             py::gil_scoped_release nogil;
             return new Channel(std::move(paths), rank, capacity, open_timeout_ms);
           }),
           py::arg("paths"), py::arg("rank"), py::arg("capacity"), py::arg("open_timeout_ms") = 30000)
      .def_static("from_fds",
                  [](std::vector<int> fds, int rank, std::size_t capacity) { return new Channel(std::move(fds), rank, capacity); },
                  py::arg("fds"), py::arg("rank"), py::arg("capacity"))
      .def("pair",
           [](Channel& c, std::uint64_t nonce, int timeout_ms) {
             py::gil_scoped_release nogil;
             return c.pair(nonce, timeout_ms);
           })
      .def("all_reduce",
           [](Channel& c, std::uintptr_t out, std::uintptr_t in, std::size_t numel, int dtype, std::uintptr_t s,
              bool split_wait) { c.all_reduce(P(out), P(in), numel, dtype, S(s), split_wait); },
           pybind11::arg("out"), pybind11::arg("in"), pybind11::arg("numel"), pybind11::arg("dtype"),
           pybind11::arg("stream"), pybind11::arg("split_wait") = false)
      .def("allreduce_add_rmsnorm",
           [](Channel& c, std::uintptr_t out, std::uintptr_t res_out, std::uintptr_t in, std::uintptr_t res,
              std::uintptr_t w, int rows, int H, float eps, int dtype, std::uintptr_t s) {
             return c.allreduce_add_rmsnorm(P(out), P(res_out), reinterpret_cast<const void*>(in),
                                            reinterpret_cast<const void*>(res), reinterpret_cast<const void*>(w), rows,
                                            H, eps, dtype, S(s));
           })
      .def("swap", [](Channel& c, std::uintptr_t dst, std::uintptr_t src, std::size_t bytes,
                      std::uintptr_t s) { c.swap(P(dst), P(src), bytes, S(s)); })
      .def("send", [](Channel& c, std::uintptr_t src, std::size_t bytes, std::uintptr_t s) { c.send(P(src), bytes, S(s)); })
      .def("recv", [](Channel& c, std::uintptr_t dst, std::size_t bytes, std::uintptr_t s) { c.recv(P(dst), bytes, S(s)); })
      .def("host_send",
           [](Channel& c, std::uintptr_t src, std::size_t bytes, std::uint64_t seq) {
             py::gil_scoped_release nogil;
             c.host_send(P(src), bytes, seq);
           })
      .def("host_recv",
           [](Channel& c, std::uintptr_t dst, std::size_t bytes, std::uint64_t seq) {
             py::gil_scoped_release nogil;
             c.host_recv(P(dst), bytes, seq);
           })
      .def("quiesce",
           [](Channel& c, int timeout_ms) {
             py::gil_scoped_release nogil;
             return c.quiesce(timeout_ms);
           })
      .def("goodbye",
           [](Channel& c, int timeout_ms) {
             py::gil_scoped_release nogil;
             return c.goodbye(timeout_ms);
           })
      .def("close", &Channel::close)
      .def("error", &Channel::error)
      .def("check_healthy", &Channel::check_healthy)
      .def("stats", &Channel::stats)
      .def_property_readonly("rank", &Channel::rank);

  py::class_<strix_engram::Head>(m, "EngramHead")
      .def(py::init<>())
      .def_readwrite("path", &strix_engram::Head::path)
      .def_readwrite("offset", &strix_engram::Head::offset)
      .def_readwrite("rows", &strix_engram::Head::rows)
      .def_readwrite("first_row", &strix_engram::Head::first_row);

  py::class_<strix_engram::Table>(m, "EngramTable")
      .def(py::init<>())
      .def_readwrite("heads", &strix_engram::Table::heads);

  py::class_<Reader>(m, "EngramReader")
      .def(py::init<const std::vector<strix_engram::Table>&, int, int>(),
           py::arg("tables"), py::arg("max_tokens"), py::arg("threads") = 4)
      .def("lookup",
           [](Reader& r, int table, std::uintptr_t ids, int ids_stride, int T, int head_start,
              std::uintptr_t out, std::int64_t out_t_stride, std::uintptr_t s) {
             r.lookup(table, reinterpret_cast<const std::int64_t*>(ids), ids_stride, T, head_start,
                      reinterpret_cast<std::uint16_t*>(out), out_t_stride, S(s));
           })
      .def("publish",
           [](Reader& r, int table, std::uintptr_t ids, int ids_stride, int T, int head_start, std::uintptr_t s) {
             r.publish(table, reinterpret_cast<const std::int64_t*>(ids), ids_stride, T, head_start, S(s));
           })
      .def("wait",
           [](Reader& r, int table, int T, std::uintptr_t out, std::int64_t out_t_stride, std::uintptr_t s) {
             r.wait(table, T, reinterpret_cast<std::uint16_t*>(out), out_t_stride, S(s));
           })
      .def("status", &Reader::status);

  strix_kernels::bind(m);
}
