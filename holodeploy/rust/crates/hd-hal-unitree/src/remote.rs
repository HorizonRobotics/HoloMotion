//! Unitree wireless remote decoding, identical to
//! `python/holodeploy/teleop/remote.py::decode_wireless_remote`.

use hd_core::RemoteState;

/// Bit `i` of the little-endian u16 at byte 2 <-> `BUTTONS[i]`.
pub const BUTTONS: [&str; 16] = [
    "R1", "L1", "start", "select", "R2", "L2", "F1", "F2", "A", "B", "X", "Y", "up", "right",
    "down", "left",
];

fn f32_at(b: &[u8], off: usize) -> f64 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]) as f64
}

/// Button bitmask (bit order as in [`BUTTONS`]), 0 for short blobs.
pub fn remote_keys(raw: &[u8]) -> u16 {
    if raw.len() < 24 {
        return 0;
    }
    u16::from_le_bytes([raw[2], raw[3]])
}

/// Decode the 40-byte `wireless_remote` blob: keys u16 at byte 2, then floats
/// `lx rx ry L2 ly` at byte 4. Blobs shorter than 24 bytes decode to the default.
pub fn decode_wireless_remote(raw: &[u8]) -> RemoteState {
    let mut out = RemoteState::default();
    decode_wireless_remote_into(raw, &mut out);
    out
}

/// In-place variant (reuses `out.buttons`' allocation).
pub fn decode_wireless_remote_into(raw: &[u8], out: &mut RemoteState) {
    out.buttons.clear();
    if raw.len() < 24 {
        out.lx = 0.0;
        out.ly = 0.0;
        out.rx = 0.0;
        out.ry = 0.0;
        return;
    }
    let keys = remote_keys(raw);
    for (i, name) in BUTTONS.iter().enumerate() {
        if keys & (1 << i) != 0 {
            out.buttons.push((*name).to_string());
        }
    }
    out.lx = f32_at(raw, 4);
    out.rx = f32_at(raw, 8);
    out.ry = f32_at(raw, 12);
    // byte 16: L2 analog (unused, like Python)
    out.ly = f32_at(raw, 20);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob(keys: u16, f: [f32; 5]) -> [u8; 40] {
        let mut b = [0u8; 40];
        b[0] = 0x55;
        b[1] = 0x51;
        b[2..4].copy_from_slice(&keys.to_le_bytes());
        for (k, v) in f.iter().enumerate() {
            b[4 + 4 * k..8 + 4 * k].copy_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn matches_python_reference() {
        // Python: decode_wireless_remote(bytes(b)) with keys=0b1000_0001_0001_0101
        //   -> buttons {R1, start, R2, A, left}, lx=0.25 rx=-0.5 ry=0.75 ly=-1.0
        let b = blob(0b1000_0001_0001_0101, [0.25, -0.5, 0.75, 0.9, -1.0]);
        let r = decode_wireless_remote(&b);
        assert_eq!(r.buttons, vec!["R1", "start", "R2", "A", "left"]);
        assert_eq!((r.lx, r.rx, r.ry, r.ly), (0.25, -0.5, 0.75, -1.0));
    }

    #[test]
    fn every_bit_maps_to_its_button() {
        for (i, name) in BUTTONS.iter().enumerate() {
            let r = decode_wireless_remote(&blob(1 << i, [0.0; 5]));
            assert_eq!(r.buttons, vec![name.to_string()]);
            assert!(r.pressed(name));
        }
        let all = decode_wireless_remote(&blob(0xFFFF, [0.0; 5]));
        assert_eq!(all.buttons.len(), 16);
    }

    #[test]
    fn short_blob_is_default() {
        assert_eq!(decode_wireless_remote(&[0xFF; 23]), RemoteState::default());
        assert_eq!(decode_wireless_remote(&[]), RemoteState::default());
        // exactly 24 bytes is enough
        let b = blob(2, [0.1, 0.0, 0.0, 0.0, 0.3]);
        let r = decode_wireless_remote(&b[..24]);
        assert_eq!(r.buttons, vec!["L1"]);
        assert_eq!(r.ly, 0.3f32 as f64);
    }
}
