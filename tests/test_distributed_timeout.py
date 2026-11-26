# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression for the slow-rank startup barrier's timeout."""
import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import vllm.config.vllm as config_module

from vllm_strix import register_general


class DistributedTimeoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        dist.init_process_group("gloo", init_method=f"file://{cls.tmp.name}/store", rank=0, world_size=1)
        with patch.dict(os.environ, VLLM_STRIX_QUANT="0", VLLM_STRIX_AR_RMS="0",
                        VLLM_STRIX_TP_DBO="0", VLLM_STRIX_LOAD_CLONE="0"):
            register_general()
            register_general()  # plugin loading can happen more than once

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()
        cls.tmp.cleanup()

    def group_timeout(self, seconds, *args, **kwargs):
        cfg = SimpleNamespace(parallel_config=SimpleNamespace(distributed_timeout_seconds=seconds))
        with patch.object(config_module, "_current_vllm_config", cfg):
            group = dist.new_group(*args, **kwargs)
        try:
            dist.barrier(group=group)
            return group._get_backend(torch.device("cpu")).options._timeout
        finally:
            dist.destroy_process_group(group)

    def test_implicit_timeout_inherits_configured_two_hours(self):
        self.assertEqual(self.group_timeout(7200, backend="gloo"), timedelta(hours=2))

    def test_none_timeout_inherits_configured_two_hours(self):
        self.assertEqual(self.group_timeout(7200, timeout=None, backend="gloo"), timedelta(hours=2))

    def test_explicit_timeout_is_preserved(self):
        self.assertEqual(self.group_timeout(7200, timeout=timedelta(seconds=13), backend="gloo"),
                         timedelta(seconds=13))

    def test_positional_timeout_is_preserved(self):
        self.assertEqual(self.group_timeout(7200, [0], timedelta(seconds=17), "gloo"),
                         timedelta(seconds=17))

    def test_no_configured_timeout_keeps_torch_default(self):
        self.assertEqual(self.group_timeout(None, backend="gloo"), timedelta(minutes=30))


if __name__ == "__main__":
    unittest.main()
