//! Generates the raster icons Safari needs, from the same geometry as icons/icon.svg.
//!
//! Safari/WebKit ignores `image/svg+xml` in a web app manifest and has never supported SVG for
//! `apple-touch-icon`, so an SVG-only icon set installs nameless in Safari while looking perfect in
//! Chrome, which does accept SVG. Raster output therefore has to exist as real bytes.
//!
//! Hand-rolling the encoder keeps this dependency-free — no image crate, no vendored zlib. Run it with
//! `cargo test`, which verifies the encoder and writes icons/*.png; `cargo run` does the same thing.
//!
//! The encoder is fixed-Huffman DEFLATE with a greedy LZ77 matcher. Fixed trees are not the smallest
//! possible output — a real encoder with dynamic trees would get a 512px icon under 5 kB — but they need
//! no code-length table and they collapse this flat-colour art to a few tens of kilobytes, which is fine
//! for an asset that is written once and cached forever.
//!
//! Correctness is established by inflating the output back in the tests: if the decoder there disagrees
//! with the encoder, the round trip fails.

use std::fs;
use std::path::{Path, PathBuf};

const BG: [u8; 3] = [0x11, 0x15, 0x1c];   // --bg in index.html
const FG: [u8; 3] = [0xe0, 0x56, 0x7a];   // --acc, the stitch pink

/* ---------------------------------- artwork ---------------------------------- */

/// Shortest distance from (px,py) to the segment (x1,y1)-(x2,y2).
fn seg_dist(px: f64, py: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let l2 = dx * dx + dy * dy;
    let t = if l2 == 0.0 { 0.0 } else { (((px - x1) * dx + (py - y1) * dy) / l2).clamp(0.0, 1.0) };
    let qx = x1 + t * dx;
    let qy = y1 + t * dy;
    ((px - qx) * (px - qx) + (py - qy) * (py - qy)).sqrt()
}

/// True if the point is inside the crossed stitch. The mark spans 29%..71% with a 7% stroke radius, so
/// its corners land at ~0.40 of the canvas from the centre — inside the 80% maskable safe circle, which
/// is what lets one artwork serve both "any" and "maskable".
fn inked(px: f64, py: f64, s: f64) -> bool {
    let r = 0.07 * s;
    let (a, b) = (0.29 * s, 0.71 * s);
    seg_dist(px, py, a, a, b, b).min(seg_dist(px, py, b, a, a, b)) <= r
}

/// RGBA, row-major. Fully opaque and full-bleed: platforms apply their own mask, and iOS composites
/// transparent touch icons onto an arbitrary colour, so transparency here would only cause flicker.
fn rgba(size: u32) -> Vec<u8> {
    const SS: u32 = 4;                                  // 4x4 grid supersampling for edge smoothness
    let s = size as f64;
    let mut out = vec![0u8; (size * size) as usize * 4];
    for y in 0..size {
        for x in 0..size {
            let mut hits = 0u32;
            for sy in 0..SS {
                for sx in 0..SS {
                    let px = x as f64 + (sx as f64 + 0.5) / SS as f64;
                    let py = y as f64 + (sy as f64 + 0.5) / SS as f64;
                    if inked(px, py, s) { hits += 1; }
                }
            }
            let a = hits as f64 / (SS * SS) as f64;
            let i = ((y * size + x) as usize) * 4;
            for k in 0..3 {
                out[i + k] = (f64::from(BG[k]) * (1.0 - a) + f64::from(FG[k]) * a).round() as u8;
            }
            out[i + 3] = 255;
        }
    }
    out
}

/* --------------------------------- checksums --------------------------------- */

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &d in data {
        a = (a + u32::from(d)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &d in data {
        c ^= u32::from(d);
        for _ in 0..8 {
            let mask = (c & 1).wrapping_neg();          // 0 or all-ones, branch-free select
            c = (c >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !c
}

/* ---------------------------------- deflate ---------------------------------- */

/// (base value, extra bits) for length codes 257..=285, copied from RFC 1951 §3.2.5. Note that code 284
/// (base 227, 5 extra bits) already reaches 258 and code 285 covers 258 as well — the table deliberately
/// overlaps once at the very top, which the contiguity test below has to allow for.
const LENGTHS: [(u16, u32); 29] = [
    (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (10, 0),
    (11, 1), (13, 1), (15, 1), (17, 1),
    (19, 2), (23, 2), (27, 2), (31, 2),
    (35, 3), (43, 3), (51, 3), (59, 3),
    (67, 4), (83, 4), (99, 4), (115, 4),
    (131, 5), (163, 5), (195, 5), (227, 5),
    (258, 0),
];
/// (base value, extra bits) for distance codes 0..=29, from the same section.
const DISTANCES: [(u16, u32); 30] = [
    (1, 0), (2, 0), (3, 0), (4, 0), (5, 1), (7, 1), (9, 2), (13, 2), (17, 3), (25, 3),
    (33, 4), (49, 4), (65, 5), (97, 5), (129, 6), (193, 6), (257, 7), (385, 7), (513, 8), (769, 8),
    (1025, 9), (1537, 9), (2049, 10), (3073, 10), (4097, 11), (6145, 11), (8193, 12), (12289, 12),
    (16385, 13), (24577, 13),
];

const MIN_MATCH: usize = 3;
const MAX_MATCH: usize = 258;
const WINDOW: usize = 32768;
const MAX_CHAIN: usize = 64;                            // bounds the match search on repetitive input

struct Bits { out: Vec<u8>, buf: u32, n: u32 }

impl Bits {
    fn new() -> Self { Bits { out: Vec::new(), buf: 0, n: 0 } }

    /// Bits fill each byte from the low end up.
    fn push(&mut self, bit: u32) {
        self.buf |= (bit & 1) << self.n;
        self.n += 1;
        if self.n == 8 { self.out.push(self.buf as u8); self.buf = 0; self.n = 0; }
    }

    /// Huffman codes go out most-significant-bit first.
    fn code(&mut self, value: u32, len: u32) {
        for i in (0..len).rev() { self.push((value >> i) & 1); }
    }

    /// Everything that is *not* a Huffman code — BTYPE, a code's extra bits, LEN — goes out
    /// least-significant-bit first. RFC 1951 mixes the two bit orders in the same byte.
    fn lsb(&mut self, value: u32, len: u32) {
        for i in 0..len { self.push((value >> i) & 1); }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 { self.out.push(self.buf as u8); }   // trailing bits are zero padding
        self.out
    }
}

fn length_code(len: usize) -> (usize, u16, u32) {
    let mut best = (28usize, 0u16, 0u32);
    for (i, &(base, extra)) in LENGTHS.iter().enumerate() {
        if len >= base as usize { best = (i, base, extra); } else { break; }
    }
    best
}

fn distance_code(d: usize) -> (usize, u16, u32) {
    let mut best = (0usize, 0u16, 0u32);
    for (i, &(base, extra)) in DISTANCES.iter().enumerate() {
        if d >= base as usize { best = (i, base, extra); } else { break; }
    }
    best
}

const fn hash3(b: &[u8]) -> usize {
    ((b[0] as usize) << 10 | (b[1] as usize) << 5 | (b[2] as usize)).wrapping_mul(0x9E37) & 0x7FFF
}

/// Insert `i` into the hash chain so later positions can match back to it.
fn chain_insert(data: &[u8], i: usize, head: &mut [usize], prev: &mut [usize]) {
    if i + MIN_MATCH > data.len() { return; }
    let h = hash3(&data[i..]);
    prev[i] = head[h];
    head[h] = i;
}

/// One fixed-Huffman block (BTYPE 01) holding the whole input.
fn deflate_fixed(data: &[u8]) -> Vec<u8> {
    let mut b = Bits::new();
    b.push(1);                                          // BFINAL
    b.lsb(0b01, 2);                                     // BTYPE = fixed Huffman

    let n = data.len();
    let mut head = vec![usize::MAX; 1 << 15];
    let mut prev = vec![usize::MAX; n];
    let mut i = 0usize;

    while i < n {
        chain_insert(data, i, &mut head, &mut prev);

        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let limit = i.saturating_sub(WINDOW);
        let mut cand = prev[i];                         // newest earlier position sharing these 3 bytes
        let mut hops = 0;
        while cand != usize::MAX && cand > limit && hops < MAX_CHAIN {
            let mut l = 0;
            while l < MAX_MATCH && i + l < n && data[cand + l] == data[i + l] { l += 1; }
            if l >= MIN_MATCH && l > best_len {
                best_len = l;
                best_dist = i - cand;
                if l == MAX_MATCH { break; }
            }
            cand = prev[cand];
            hops += 1;
        }

        if best_len >= MIN_MATCH {
            let (li, lbase, lextra) = length_code(best_len);
            let (di, dbase, dextra) = distance_code(best_dist);
            let sym = 257 + li;
            // The fixed tree splits 256..=279 into 7-bit codes and 280..=287 into 8-bit ones.
            if sym <= 279 { b.code(sym as u32 - 256, 7); } else { b.code(0xC0 + sym as u32 - 280, 8); }
            b.lsb((best_len - lbase as usize) as u32, lextra);
            // Fixed tree: the distance code value *is* its 5-bit code, and it travels MSB-first.
            b.code(di as u32, 5);
            b.lsb((best_dist - dbase as usize) as u32, dextra);
            for j in (i + 1)..(i + best_len) { chain_insert(data, j, &mut head, &mut prev); }
            i += best_len;
        } else {
            let v = u32::from(data[i]);
            if v <= 143 { b.code(0x30 + v, 8); } else { b.code(0x190 + v - 144, 9); }
            i += 1;
        }
    }

    b.code(0, 7);                                       // end of block (symbol 256)
    b.finish()
}

/// Uncompressed (BTYPE 00) blocks. Used only if Huffman somehow loses, which flat colour never does.
fn deflate_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    loop {
        let end = (i + 0xFFFF).min(data.len());
        let len = end - i;
        let last = end == data.len();
        out.push(u8::from(last));                       // BFINAL, then LEN / one's complement of LEN
        out.extend_from_slice(&(len as u16).to_le_bytes());
        out.extend_from_slice(&(!(len as u16)).to_le_bytes());
        out.extend_from_slice(&data[i..end]);
        i = end;
        if last { break; }
    }
    out
}

/// A zlib stream: two header bytes, the deflate stream, then Adler-32 of the *uncompressed* data.
fn zlib(data: &[u8]) -> Vec<u8> {
    let fixed = if data.is_empty() { Vec::new() } else { deflate_fixed(data) };
    let stored = deflate_stored(data);
    let body = if stored.len() < fixed.len() { stored } else { fixed };
    let mut out = vec![0x78, 0x01];                     // deflate, 32 KiB window, no preset dictionary
    out.extend_from_slice(&body);
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/* ----------------------------------- png ------------------------------------ */

fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_in = Vec::with_capacity(4 + data.len());
    crc_in.extend_from_slice(kind);
    crc_in.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_in).to_be_bytes());   // CRC covers type + data, not length
    out
}

/// Scanlines with the "Up" filter applied: for flat colour every row after the first encodes to zeros.
fn filtered(pixels: &[u8], size: usize) -> Vec<u8> {
    let row = size * 4;
    let mut raw = Vec::with_capacity((1 + row) * size);
    for y in 0..size {
        let here = &pixels[y * row..(y + 1) * row];
        raw.push(if y == 0 { 0 } else { 2 });           // the first row has no row above it to diff
        if y == 0 {
            raw.extend_from_slice(here);
        } else {
            let above = &pixels[(y - 1) * row..y * row];
            raw.extend(here.iter().zip(above).map(|(&h, &a)| h.wrapping_sub(a)));
        }
    }
    raw
}

fn png(size: u32) -> Vec<u8> {
    let raw = filtered(&rgba(size), size as usize);
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&size.to_be_bytes());
    ihdr.extend_from_slice(&size.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);           // bit depth 8, colour type 6 (RGBA), no interlace
    let mut out = Vec::new();
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
    out.extend_from_slice(&chunk(b"IHDR", &ihdr));
    out.extend_from_slice(&chunk(b"IDAT", &zlib(&raw)));
    out.extend_from_slice(&chunk(b"IEND", &[]));
    out
}

/* --------------------------------- emitting ---------------------------------- */

fn icons_dir() -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).join("icons") }

/// File name and edge length. apple-touch-icon is 180 because iOS asks for it by that name; 192 and 512
/// are the sizes an Android/Chrome installer looks for.
const ICONS: &[(&str, u32)] = &[
    ("favicon-32.png", 32),
    ("apple-touch-icon.png", 180),
    ("icon-192.png", 192),
    ("icon-512.png", 512),
];

fn emit() {
    let dir = icons_dir();
    fs::create_dir_all(&dir).expect("could not create the icons directory");
    for (name, size) in ICONS {
        let path = dir.join(name);
        fs::write(&path, png(*size)).expect("could not write an icon");
    }
}

fn main() { emit(); }

#[cfg(test)]
mod tests {
    use super::*;

    /* ------------------------------- decoder side -------------------------------
       A decoder lives here rather than in the shipped code so that "this PNG is valid" is something the
       test suite establishes instead of something the comment claims. It only understands fixed-Huffman
       blocks and stored blocks, which is all the encoder emits. */

    struct Reader<'a> { data: &'a [u8], pos: usize, bit: u32 }

    impl<'a> Reader<'a> {
        fn new(data: &'a [u8]) -> Self { Reader { data, pos: 0, bit: 0 } }

        fn bit(&mut self) -> u32 {
            let b = (self.data[self.pos] >> self.bit) & 1;
            self.bit += 1;
            if self.bit == 8 { self.bit = 0; self.pos += 1; }
            u32::from(b)
        }

        /// Extra bits are a non-Huffman data element, so they are packed least-significant-bit first.
        fn bits(&mut self, n: u32) -> u32 {
            let mut v = 0;
            for i in 0..n { v |= self.bit() << i; }
            v
        }

        /// A fixed 5-bit Huffman distance code, so it is packed most-significant-bit first.
        fn hcode(&mut self, len: u32) -> u32 {
            let mut v = 0;
            for _ in 0..len { v = (v << 1) | self.bit(); }
            v
        }

        fn align(&mut self) {
            if self.bit != 0 { self.bit = 0; self.pos += 1; }
        }

        /// Canonical decoding is necessarily incremental: a 7-bit code is a prefix of nothing, but it is
        /// also not knowable from 8 raw bits, so codes are accumulated length by length.
        fn lit(&mut self) -> u16 {
            let mut code = 0u32;
            for len in 1..=9u32 {
                code = (code << 1) | self.bit();
                if let Some(sym) = lit_symbol(len, code) { return sym; }
                assert!(len < 9, "no fixed-Huffman symbol for length {len} code {code:09b}");
            }
            unreachable!()
        }
    }

    /// The fixed literal/length tree of RFC 1951, as (length, code) -> symbol.
    fn lit_symbol(len: u32, code: u32) -> Option<u16> {
        match len {
            7 if code <= 0x17 => Some(256 + code as u16),               // 256..=279
            8 if (0x30..=0xBF).contains(&code) => Some(code as u16 - 0x30),
            8 if (0xC0..=0xC7).contains(&code) => Some(280 + code as u16 - 0xC0),
            9 if (0x190..=0x1FF).contains(&code) => Some(code as u16 - 0x190 + 144),
            _ => None,
        }
    }

    fn inflate(z: &[u8]) -> Vec<u8> {
        assert_eq!(&z[..2], &[0x78, 0x01], "zlib header");
        let adler = u32::from_be_bytes([z[z.len() - 4], z[z.len() - 3], z[z.len() - 2], z[z.len() - 1]]);
        let mut r = Reader::new(&z[2..z.len() - 4]);
        let mut out = Vec::new();
        loop {
            let last = r.bit() == 1;
            match r.bits(2) {
                0 => {                                                  // stored
                    r.align();
                    let len = u16::from_le_bytes([r.data[r.pos], r.data[r.pos + 1]]) as usize;
                    let nlen = u16::from_le_bytes([r.data[r.pos + 2], r.data[r.pos + 3]]);
                    assert_eq!(nlen, !(len as u16));
                    r.pos += 4;
                    out.extend_from_slice(&r.data[r.pos..r.pos + len]);
                    r.pos += len;
                }
                1 => loop {                                             // fixed Huffman
                    let sym = r.lit();
                    if sym == 256 { break; }
                    if sym < 256 { out.push(sym as u8); continue; }
                    let (lbase, lextra) = LENGTHS[(sym - 257) as usize];
                    let mlen = lbase as usize + r.bits(lextra) as usize;
                    let dcode = r.hcode(5) as usize;                    // 5-bit fixed Huffman code, MSB-first
                    let (dbase, dextra) = DISTANCES[dcode];
                    let dist = dbase as usize + r.bits(dextra) as usize;
                    assert!(dist <= out.len(), "back-reference past the start of output");
                    let start = out.len() - dist;
                    for k in 0..mlen { out.push(out[start + k]); }      // byte-by-byte: matches may overlap
                },
                t => panic!("block type {t} is not emitted by this encoder"),
            }
            if last { break; }
        }
        assert_eq!(adler, adler32(&out), "Adler-32 must match the inflated bytes");
        out
    }

    /// Build the uncompressed scanline stream (filter byte 0) that a size-pixel icon would need.
    fn raw_scanlines(pixels: &[u8], size: usize) -> Vec<u8> {
        let row = size * 4;
        let mut raw = Vec::with_capacity((1 + row) * size);
        for y in 0..size {
            raw.push(0);
            raw.extend_from_slice(&pixels[y * row..(y + 1) * row]);
        }
        raw
    }

    /// Undo the "Up" filter so a decoded PNG can be compared with rgba().
    fn unfilter(raw: &[u8], size: usize) -> Vec<u8> {
        let row = size * 4;
        let mut out = vec![0u8; row * size];
        let mut prev = vec![0u8; row];
        for y in 0..size {
            let line = &raw[y * (row + 1)..y * (row + 1) + 1 + row];
            let f = line[0];
            assert!(f == 0 || f == 2, "unexpected filter type {f}");
            let cur = &mut out[y * row..(y + 1) * row];
            for x in 0..row {
                cur[x] = if f == 0 { line[1 + x] } else { line[1 + x].wrapping_add(prev[x]) };
            }
            prev.clone_from_slice(cur);
        }
        out
    }

    /* --------------------------------- tests ---------------------------------- */

    #[test]
    fn a_whole_png_decodes_back_to_the_pixels_that_went_in() {
        for size in [4usize, 16usize, 64usize] {
            let bytes = png(size as u32);
            let raw = inflate(&idat(&bytes));
            assert_eq!(unfilter(&raw, size), rgba(size as u32), "round trip at size {size}");
        }
    }

    fn idat(png_bytes: &[u8]) -> Vec<u8> {
        let mut at = 8;
        let mut data = Vec::new();
        while at < png_bytes.len() {
            let len = u32::from_be_bytes([png_bytes[at], png_bytes[at + 1], png_bytes[at + 2], png_bytes[at + 3]]) as usize;
            let kind = &png_bytes[at + 4..at + 8];
            let body = &png_bytes[at + 8..at + 8 + len];
            let want = u32::from_be_bytes([png_bytes[at + 8 + len], png_bytes[at + 9 + len],
                                           png_bytes[at + 10 + len], png_bytes[at + 11 + len]]);
            let mut crc_in = Vec::with_capacity(4 + len);
            crc_in.extend_from_slice(kind);
            crc_in.extend_from_slice(body);
            assert_eq!(want, crc32(&crc_in), "chunk {} has a bad CRC", String::from_utf8_lossy(kind));
            if kind == b"IDAT" { data.extend_from_slice(body); }
            at += 12 + len;
        }
        data
    }

    #[test]
    fn a_repeated_pattern_beyond_the_min_match_is_found() {
        // Exercises the matcher and the long-match path, not just literals.
        let data: Vec<u8> = (0..1000u32).map(|i| (i % 7) as u8).collect();
        assert_eq!(inflate(&zlib(&data)), data);
        assert!(zlib(&data).len() < data.len() / 2, "a repeating pattern should compress hard");
    }

    #[test]
    fn the_longest_legal_match_encodes_to_code_285() {
        // +2 rather than +1: a match starting at index 1 needs i + len < n, so 260 bytes is the smallest
        // input that lets the matcher emit a full 258-byte match instead of a 257-byte one.
        let data = vec![0xABu8; MAX_MATCH + 2];
        let z = zlib(&data);
        assert_eq!(inflate(&z), data);
        // One literal, one <258, dist 1> pair, one literal, end-of-block: a fraction of the input size.
        assert!(z.len() < 16, "260 identical bytes should collapse to a few bytes, got {}", z.len());
    }

    #[test]
    fn a_long_run_collapses_across_the_whole_window() {
        // A chain of dist-1, length-258 matches spanning well past one match.
        let data = vec![0xABu8; WINDOW + MAX_MATCH];
        let z = zlib(&data);
        assert_eq!(inflate(&z), data);
        assert!(z.len() * 100 < data.len(), "{} bytes compressed to {}", data.len(), z.len());
    }

    #[test]
    fn one_literal_matches_a_hand_computed_stream() {
        // Derived by hand from RFC 1951 rather than from this code, so it is an independent check of the
        // bit packing that the round trip cannot make (that decoder shares these tables by construction).
        //
        //   BFINAL=1                       -> bit 0
        //   BTYPE=01, LSB-first            -> bits 1..2
        //   literal 0x00: 8-bit code 0x30, packed MSB-first -> 0,0,1,1,0,0,0,0
        //   end of block: 7-bit code 0     -> seven 0 bits
        // Filling each byte from its LSB, byte 0 is bit0=1 bit1=1 bit5=1 bit6=1 = 0x63, and the rest is
        // padding zeros. Then the zlib header 78 01 and Adler-32 of [0x00] = 0x00010001.
        assert_eq!(zlib(&[0x00]), vec![0x78, 0x01, 0x63, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01]);
    }

    #[test]
    fn compression_actually_happens() {
        // Uncompressed, a 512px RGBA icon plus its filter bytes is just over 1 MiB.
        assert!(raw_scanlines(&rgba(512), 512).len() > 1_000_000);
        assert!(png(512).len() < 12_000, "flat colour should collapse to a few kB");
        assert!(png(192).len() < 12_000);
    }

    #[test]
    fn crc32_matches_the_known_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn adler32_matches_a_hand_worked_example() {
        assert_eq!(adler32(b""), 1);
        assert_eq!(adler32(b"abc"), 0x024D_0127);
    }

    #[test]
    fn stored_blocks_split_at_the_64k_deflate_limit() {
        // The fallback path is chosen by zlib() only when Huffman loses, so its framing is checked here
        // directly rather than through a stream that would never use it.
        let big: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        let body = deflate_stored(&big);
        let mut at = 0usize;
        let mut copied = Vec::new();
        let mut blocks = 0;
        loop {
            let last = body[at] & 1;
            let len = u16::from_le_bytes([body[at + 1], body[at + 2]]) as usize;
            let nlen = u16::from_le_bytes([body[at + 3], body[at + 4]]);
            assert!(len <= 0xFFFF, "a stored block cannot exceed 65535 bytes");
            assert_eq!(nlen, !(len as u16), "NLEN must be the one's complement of LEN");
            copied.extend_from_slice(&body[at + 5..at + 5 + len]);
            at += 5 + len;
            blocks += 1;
            if last == 1 { break; }
        }
        assert_eq!(copied, big, "the stored blocks must reproduce the input exactly");
        assert!(blocks >= 4, "expected the data to be split into several stored blocks");
    }

    #[test]
    fn length_and_distance_tables_are_contiguous_and_reach_the_whole_window() {
        // A gap in either table would silently produce output the decoder cannot map back.
        // ..28 stops short of the one place RFC 1951 deliberately overlaps: code 284 (base 227, 5 extra
        // bits) already reaches 258, and code 285 covers 258 again.
        for w in LENGTHS[..28].windows(2) {
            let (base, extra) = w[0];
            assert_eq!(base + (1 << extra), w[1].0, "length codes must not overlap or skip");
        }
        for w in DISTANCES.windows(2) {
            let (base, extra) = w[0];
            assert_eq!(base + (1 << extra), w[1].0, "distance codes must not overlap or skip");
        }
        assert_eq!(LENGTHS[0], (3, 0), "3 is the shortest legal match");
        assert_eq!(LENGTHS[28], (258, 0), "258 must be encodable — it is the longest legal match");
        assert_eq!(length_code(MAX_MATCH), (28, 258, 0), "and it must pick code 285, which needs no extra bits");
        assert!(u32::from(DISTANCES[29].0) + (1 << DISTANCES[29].1) - 1 >= WINDOW as u32,
            "the window must be reachable");
        for len in MIN_MATCH..=MAX_MATCH {
            let (li, base, extra) = length_code(len);
            assert!(li + 257 <= 285 && base as usize <= len);
            assert!((len - base as usize) < (1 << extra) || extra == 0, "length {len} overflows its code");
        }
        for d in 1..=WINDOW {
            let (di, base, extra) = distance_code(d);
            assert!(di < 30, "distance {d} has no code");
            assert!((d - base as usize) < (1 << extra) || extra == 0, "distance {d} overflows its code");
        }
    }

    #[test]
    fn chunk_crc_covers_type_and_payload() {
        let c = chunk(b"IEND", &[]);
        assert_eq!(c.len(), 12);
        assert_eq!(&c[..4], &[0, 0, 0, 0]);
        assert_eq!(u32::from_be_bytes([c[8], c[9], c[10], c[11]]), crc32(b"IEND"));
    }

    #[test]
    fn png_has_the_signature_and_reads_back_its_own_header() {
        let bytes = png(64);
        assert_eq!(&bytes[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        assert_eq!(&bytes[12..16], b"IHDR");
        assert_eq!(u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]), 64);
        assert_eq!(u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]), 64);
        assert_eq!(&bytes[bytes.len() - 8..bytes.len() - 4], b"IEND");
    }

    #[test]
    fn the_mark_is_pink_on_an_opaque_dark_field() {
        let s = 100usize;
        let px = rgba(100);
        let at = |x: usize, y: usize| &px[(y * s + x) * 4..(y * s + x) * 4 + 4];
        assert_eq!(at(0, 0)[3], 255, "corners must be opaque for iOS");
        assert_eq!(at(0, 0)[..3], BG[..], "corner is background");
        assert_eq!(at(50, 50)[..3], FG[..], "the middle of the cross is the stitch pink");
        assert_eq!(at(50, 10)[..3], BG[..], "above the mark is plain fabric");
        for p in px.chunks(4) { assert_eq!(p[3], 255); }
    }

    #[test]
    fn the_mark_stays_inside_the_maskable_safe_circle() {
        // WebKit and Android clip to the central 80% circle; a corner of the art must survive that clip.
        assert!((0.71f64 - 0.5).hypot(0.71 - 0.5) + 0.07 < 0.40);
        assert!(inked(500.0, 500.0, 1000.0));
        assert!(!inked(980.0, 20.0, 1000.0));
    }

    /// The entry point in this environment: `cargo test` is what writes the files.
    #[test]
    fn write_the_icon_files() {
        emit();
        for (name, size) in ICONS {
            let bytes = std::fs::read(icons_dir().join(name)).expect("emit() should have written every icon");
            assert_eq!(&bytes[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
            assert_eq!(u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]), *size);
        }
    }
}