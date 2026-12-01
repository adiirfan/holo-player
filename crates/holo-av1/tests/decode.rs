use holo_av1::{Av1Decoder, Av1Frame};

fn fixture() -> Vec<u8> {
    let path = std::env::var("HOLO_AV1_FIXTURE").unwrap_or_else(|_| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/testsrc_64x64_10f.ivf").to_string()
    });
    std::fs::read(&path).unwrap_or_else(|e| panic!("reading {path}: {e}"))
}

/// IVF: a 32-byte file header, then per frame a 12-byte header (u32 LE size, u64 LE pts) and the data.
fn ivf_frames(bytes: &[u8]) -> Vec<(i64, &[u8])> {
    assert_eq!(&bytes[..4], b"DKIF");
    let mut out = Vec::new();
    let mut at = 32;
    while at + 12 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let pts = u64::from_le_bytes(bytes[at + 4..at + 12].try_into().unwrap()) as i64;
        out.push((pts, &bytes[at + 12..at + 12 + size]));
        at += 12 + size;
    }
    out
}

#[test]
fn decodes_av1_test_clip() {
    let bytes = fixture();
    let frames = ivf_frames(&bytes);
    assert_eq!(frames.len(), 10);
    let mut dec = Av1Decoder::open(64, 64, false, 2, 1).expect("decoder opens");
    let mut out: Vec<Av1Frame> = Vec::new();
    for (pts, data) in frames {
        dec.decode_packet(data, pts * 100_000, &mut out);
    }
    dec.drain_eof(&mut out);
    assert_eq!(out.len(), 10, "every frame comes out");
    for f in &out {
        assert_eq!((f.width(), f.height(), f.bpc()), (64, 64, 8));
        assert!(f.planes().is_some());
    }
}
