"""Regenerate the test packet using the independent Python wire packer."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / 'scripts'))
from holomotion_zmq_publish import pack_numpy_message
q = np.array([0, 0, .75, .5, .5, .5, .5] + [i * .125 - 1 for i in range(29)], dtype=np.float32)
payload = {
    'reference_qpos': q,
    'frame_index': np.array([123456789012], dtype=np.int64),
    'timestamp_realtime': np.array([1760000000.25], dtype=np.float64),
    'timestamp_monotonic': np.array([42.0], dtype=np.float64),
    'timestamp_ns': np.array([1760000000250000000], dtype=np.int64),
    'source_timestamp_realtime': np.array([1760000000.25], dtype=np.float64),
    'source_timestamp_monotonic': np.array([42.0], dtype=np.float64),
    'source_timestamp_ns': np.array([1760000000250000000], dtype=np.int64),
    'pico_dt': np.array([.02], dtype=np.float32),
    'pico_fps': np.array([50.], dtype=np.float32),
}
Path(__file__).with_name('holomotion_reference_qpos_packet.bin').write_bytes(pack_numpy_message(payload))
