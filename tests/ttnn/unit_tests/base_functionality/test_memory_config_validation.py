# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn


def _shard_spec():
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))])
    return ttnn.ShardSpec(grid, [32, 32], ttnn.ShardOrientation.ROW_MAJOR)


def test_interleaved_memory_config_rejects_shard_spec(expect_error):
    # A tensor ignores an INTERLEAVED config's shard spec, so the config rejects one.
    with expect_error(RuntimeError, "INTERLEAVED MemoryConfig can't have a shard_spec"):
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1, _shard_spec())


def test_sharded_memory_config_accepts_shard_spec():
    # The rejection is only for INTERLEAVED: a sharded layout keeps its shard spec.
    config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, _shard_spec())
    assert config.shard_spec is not None
