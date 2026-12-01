//! Pure-Rust Matroska (`.mkv` / `.webm`) EBML parser for:
//! - Track metadata (audio & subtitle tracks, language, title, codec ID, ASS `CodecPrivate`)
//! - Chapter timestamps & titles (for seekbar chapter ticks)
//! - Embedded `.ttf` / `.otf` anime fansub font attachments
//! - Embedded `S_TEXT/ASS`, `S_TEXT/SSA`, and `S_TEXT/UTF8` subtitle packet extraction

use std::io::{Read, Seek, SeekFrom};

use crate::ass::SubtitleDoc;

// Matroska EBML Element IDs
const ID_EBML: u32 = 0x1A45_DFA3;
const ID_SEGMENT: u32 = 0x1853_8067;
const ID_INFO: u32 = 0x1549_A966;
const ID_TIMECODE_SCALE: u32 = 0x2AD7_B1;
const ID_DURATION: u32 = 0x4489;
const ID_TRACKS: u32 = 0x1654_AE6B;
const ID_TRACK_ENTRY: u32 = 0xAE;
const ID_TRACK_NUMBER: u32 = 0xD7;
const ID_TRACK_TYPE: u32 = 0x83;
const ID_TRACK_NAME: u32 = 0x536E;
const ID_TRACK_LANG: u32 = 0x22B5_9C;
const ID_CODEC_ID: u32 = 0x86;
const ID_CODEC_PRIVATE: u32 = 0x63A2;
const ID_ATTACHMENTS: u32 = 0x1941_A469;
const ID_ATTACHED_FILE: u32 = 0x61A7;
const ID_FILE_NAME: u32 = 0x466E;
const ID_FILE_DATA: u32 = 0x465C;
const ID_CHAPTERS: u32 = 0x1043_A770;
const ID_EDITION_ENTRY: u32 = 0x45B9;
const ID_CHAPTER_ATOM: u32 = 0xB6;
const ID_CHAPTER_TIME_START: u32 = 0x91;
const ID_CHAPTER_DISPLAY: u32 = 0x80;
const ID_CHAP_STRING: u32 = 0x85;
const ID_CLUSTER: u32 = 0x1F43_B675;
const ID_CLUSTER_TIMECODE: u32 = 0xE7;
const ID_SIMPLE_BLOCK: u32 = 0xA3;
const ID_BLOCK_GROUP: u32 = 0xA0;
const ID_BLOCK: u32 = 0xA1;
const ID_BLOCK_DURATION: u32 = 0x9B;

#[derive(Clone, Debug)]
pub struct MkvTrackInfo {
    pub number: u64,
    pub track_type: u8, // 1=video, 2=audio, 17=subtitle
    pub name: String,
    pub language: String,
    pub codec_id: String,
    pub codec_private: Vec<u8>,
}

impl MkvTrackInfo {
    pub fn is_text_subtitle(&self) -> bool {
        self.track_type == 17
            && matches!(
                self.codec_id.as_str(),
                "S_TEXT/ASS" | "S_TEXT/SSA" | "S_TEXT/UTF8" | "S_TEXT/WEBVTT"
            )
    }

    pub fn display_label(&self) -> String {
        let mut s = String::new();
        if !self.language.is_empty() {
            s.push_str(&self.language.to_ascii_uppercase());
        }
        if !self.name.is_empty() {
            if !s.is_empty() {
                s.push_str(" · ");
            }
            s.push_str(&self.name);
        }
        if s.is_empty() {
            s = format!("Track {} ({})", self.number, self.codec_id);
        }
        s
    }
}

#[derive(Clone, Debug)]
pub struct MkvChapter {
    pub start_ms: i64,
    pub title: String,
}

#[derive(Clone, Debug)]
pub struct MkvFontAttachment {
    pub name: String,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct MkvMetadata {
    pub timecode_scale_ns: u64,
    pub duration_ms: i64,
    pub tracks: Vec<MkvTrackInfo>,
    pub chapters: Vec<MkvChapter>,
    pub fonts: Vec<MkvFontAttachment>,
    pub first_cluster_pos: Option<u64>,
}

/// Probe MKV header metadata (tracks, chapters, embedded `.ttf`/`.otf` fonts) quickly
/// without reading the video clusters.
pub fn probe_mkv<R: Read + Seek>(r: &mut R) -> Option<MkvMetadata> {
    r.seek(SeekFrom::Start(0)).ok()?;
    let (id, size) = read_element_header(r)?;
    if id != ID_EBML {
        return None;
    }
    r.seek(SeekFrom::Current(size as i64)).ok()?;

    let (seg_id, seg_size) = read_element_header(r)?;
    if seg_id != ID_SEGMENT {
        return None;
    }
    let seg_start = r.stream_position().ok()?;
    let seg_end = if seg_size == u64::MAX {
        r.seek(SeekFrom::End(0)).ok()?
    } else {
        seg_start.saturating_add(seg_size)
    };
    r.seek(SeekFrom::Start(seg_start)).ok()?;

    let mut meta = MkvMetadata { timecode_scale_ns: 1_000_000, ..MkvMetadata::default() };
    let mut visited_clusters = false;

    while let Ok(pos) = r.stream_position() {
        if pos >= seg_end {
            break;
        }
        let Some((eid, esize)) = read_element_header(r) else { break };
        let data_start = r.stream_position().ok()?;
        let next_pos = if esize == u64::MAX { seg_end } else { data_start.saturating_add(esize).min(seg_end) };

        match eid {
            ID_INFO => parse_info(r, next_pos, &mut meta),
            ID_TRACKS => parse_tracks(r, next_pos, &mut meta),
            ID_CHAPTERS => parse_chapters(r, next_pos, &mut meta),
            ID_ATTACHMENTS => parse_attachments(r, next_pos, &mut meta),
            ID_CLUSTER => {
                if meta.first_cluster_pos.is_none() {
                    meta.first_cluster_pos = Some(pos);
                }
                // Stop scanning once we've hit clusters AND already have tracks (avoids reading gigabytes).
                visited_clusters = true;
                if !meta.tracks.is_empty() && (!meta.fonts.is_empty() || meta.duration_ms > 0) {
                    break;
                }
            }
            _ => {}
        }
        if visited_clusters && !meta.tracks.is_empty() {
            break;
        }
        if r.seek(SeekFrom::Start(next_pos)).is_err() {
            break;
        }
    }
    Some(meta)
}

/// Extract all text subtitle packets for `track` from an MKV file into a `SubtitleDoc`.
pub fn extract_subtitle_track<R: Read + Seek>(
    r: &mut R,
    meta: &MkvMetadata,
    track: &MkvTrackInfo,
) -> SubtitleDoc {
    let is_ass = matches!(track.codec_id.as_str(), "S_TEXT/ASS" | "S_TEXT/SSA");
    let mut doc = if is_ass && !track.codec_private.is_empty() {
        SubtitleDoc::parse_ass(&String::from_utf8_lossy(&track.codec_private))
    } else {
        SubtitleDoc::default()
    };

    let start_pos = match meta.first_cluster_pos {
        Some(p) => p,
        None => return doc,
    };
    let file_len = match r.seek(SeekFrom::End(0)) {
        Ok(l) => l,
        Err(_) => return doc,
    };
    if r.seek(SeekFrom::Start(start_pos)).is_err() {
        return doc;
    }

    let scale_ms = meta.timecode_scale_ns as f64 / 1_000_000.0;
    while let Ok(pos) = r.stream_position() {
        if pos >= file_len {
            break;
        }
        let Some((eid, esize)) = read_element_header(r) else { break };
        let data_start = match r.stream_position() {
            Ok(p) => p,
            Err(_) => break,
        };
        let next_pos = if esize == u64::MAX { file_len } else { data_start.saturating_add(esize).min(file_len) };

        if eid == ID_CLUSTER {
            scan_cluster_for_subs(r, next_pos, track.number, is_ass, scale_ms, &mut doc);
        }
        if r.seek(SeekFrom::Start(next_pos)).is_err() {
            break;
        }
    }
    doc.cues.sort_by_key(|c| (c.start_ms, c.layer));
    doc
}

fn scan_cluster_for_subs<R: Read + Seek>(
    r: &mut R,
    end: u64,
    target_track: u64,
    is_ass: bool,
    scale_ms: f64,
    doc: &mut SubtitleDoc,
) {
    let mut cluster_tc: i64 = 0;
    while let Ok(pos) = r.stream_position() {
        if pos >= end {
            break;
        }
        let Some((eid, esize)) = read_element_header(r) else { break };
        let data_start = match r.stream_position() {
            Ok(p) => p,
            Err(_) => break,
        };
        let next_pos = if esize == u64::MAX { end } else { data_start.saturating_add(esize).min(end) };
        match eid {
            ID_CLUSTER_TIMECODE => {
                if let Some(v) = read_uint(r, esize) {
                    cluster_tc = v as i64;
                }
            }
            ID_SIMPLE_BLOCK => {
                if esize >= 4 && esize < 256 * 1024 {
                    if let Some((tnum, rel_tc, payload)) = peek_block_if_track(r, esize, target_track) {
                        let _ = tnum;
                        let start_ms = ((cluster_tc + rel_tc as i64) as f64 * scale_ms).round() as i64;
                        let end_ms = start_ms + 3000;
                        let txt = String::from_utf8_lossy(&payload);
                        if is_ass {
                            doc.push_mkv_ass_packet(start_ms, end_ms, &txt);
                        } else {
                            doc.push_plain_cue(start_ms, end_ms, &txt);
                        }
                    }
                }
            }
            ID_BLOCK_GROUP => {
                let mut block_payload: Option<(i16, Vec<u8>)> = None;
                let mut block_dur: Option<u64> = None;
                while let Ok(bp) = r.stream_position() {
                    if bp >= next_pos {
                        break;
                    }
                    let Some((bid, bsize)) = read_element_header(r) else { break };
                    let bstart = match r.stream_position() {
                        Ok(p) => p,
                        Err(_) => break,
                    };
                    let bnext = bstart.saturating_add(bsize).min(next_pos);
                    match bid {
                        ID_BLOCK => {
                            if bsize >= 4 && bsize < 256 * 1024 {
                                if let Some((_, rel_tc, data)) = peek_block_if_track(r, bsize, target_track) {
                                    block_payload = Some((rel_tc, data));
                                }
                            }
                        }
                        ID_BLOCK_DURATION => {
                            block_dur = read_uint(r, bsize);
                        }
                        _ => {}
                    }
                    if r.seek(SeekFrom::Start(bnext)).is_err() {
                        break;
                    }
                }
                if let Some((rel_tc, payload)) = block_payload {
                    let start_ms = ((cluster_tc + rel_tc as i64) as f64 * scale_ms).round() as i64;
                    let dur_ms = block_dur
                        .map(|d| (d as f64 * scale_ms).round() as i64)
                        .unwrap_or(3000)
                        .max(250);
                    let txt = String::from_utf8_lossy(&payload);
                    if is_ass {
                        doc.push_mkv_ass_packet(start_ms, start_ms + dur_ms, &txt);
                    } else {
                        doc.push_plain_cue(start_ms, start_ms + dur_ms, &txt);
                    }
                }
            }
            _ => {}
        }
        if r.seek(SeekFrom::Start(next_pos)).is_err() {
            break;
        }
    }
}

fn peek_block_if_track<R: Read + Seek>(r: &mut R, block_size: u64, target_track: u64) -> Option<(u64, i16, Vec<u8>)> {
    let start = r.stream_position().ok()?;
    let (track_num, vlen) = read_vint_value(r)?;
    if track_num != target_track {
        return None;
    }
    let mut hdr = [0u8; 3];
    r.read_exact(&mut hdr).ok()?;
    let rel_tc = i16::from_be_bytes([hdr[0], hdr[1]]);
    let header_bytes = vlen as u64 + 3;
    if block_size <= header_bytes {
        return None;
    }
    let payload_len = (block_size - header_bytes) as usize;
    let mut buf = vec![0u8; payload_len];
    r.read_exact(&mut buf).ok()?;
    let _ = start;
    Some((track_num, rel_tc, buf))
}

fn parse_info<R: Read + Seek>(r: &mut R, end: u64, meta: &mut MkvMetadata) {
    let mut raw_dur: Option<f64> = None;
    while let Ok(pos) = r.stream_position() {
        if pos >= end {
            break;
        }
        let Some((eid, esize)) = read_element_header(r) else { break };
        let next = r.stream_position().unwrap_or(end).saturating_add(esize).min(end);
        match eid {
            ID_TIMECODE_SCALE => if let Some(v) = read_uint(r, esize) && v > 0 { meta.timecode_scale_ns = v; },
            ID_DURATION => raw_dur = read_float(r, esize),
            _ => {}
        }
        if r.seek(SeekFrom::Start(next)).is_err() { break; }
    }
    if let Some(d) = raw_dur {
        meta.duration_ms = (d * (meta.timecode_scale_ns as f64 / 1_000_000.0)).round() as i64;
    }
}

fn parse_tracks<R: Read + Seek>(r: &mut R, end: u64, meta: &mut MkvMetadata) {
    while let Ok(pos) = r.stream_position() {
        if pos >= end {
            break;
        }
        let Some((eid, esize)) = read_element_header(r) else { break };
        let next = r.stream_position().unwrap_or(end).saturating_add(esize).min(end);
        if eid == ID_TRACK_ENTRY {
            let mut t = MkvTrackInfo {
                number: 0,
                track_type: 0,
                name: String::new(),
                language: String::new(),
                codec_id: String::new(),
                codec_private: Vec::new(),
            };
            while let Ok(tp) = r.stream_position() {
                if tp >= next { break; }
                let Some((tid, tsize)) = read_element_header(r) else { break };
                let tnext = r.stream_position().unwrap_or(next).saturating_add(tsize).min(next);
                match tid {
                    ID_TRACK_NUMBER => if let Some(v) = read_uint(r, tsize) { t.number = v; },
                    ID_TRACK_TYPE => if let Some(v) = read_uint(r, tsize) { t.track_type = v as u8; },
                    ID_TRACK_NAME => if let Some(s) = read_utf8(r, tsize) { t.name = s; },
                    ID_TRACK_LANG => if let Some(s) = read_utf8(r, tsize) { t.language = s; },
                    ID_CODEC_ID => if let Some(s) = read_utf8(r, tsize) { t.codec_id = s; },
                    ID_CODEC_PRIVATE => {
                        if tsize <= 512 * 1024 {
                            let mut buf = vec![0u8; tsize as usize];
                            if r.read_exact(&mut buf).is_ok() {
                                t.codec_private = buf;
                            }
                        }
                    }
                    _ => {}
                }
                if r.seek(SeekFrom::Start(tnext)).is_err() { break; }
            }
            if t.number > 0 {
                meta.tracks.push(t);
            }
        }
        if r.seek(SeekFrom::Start(next)).is_err() { break; }
    }
}

fn parse_chapters<R: Read + Seek>(r: &mut R, end: u64, meta: &mut MkvMetadata) {
    while let Ok(pos) = r.stream_position() {
        if pos >= end { break; }
        let Some((eid, esize)) = read_element_header(r) else { break };
        let next = r.stream_position().unwrap_or(end).saturating_add(esize).min(end);
        if eid == ID_EDITION_ENTRY {
            while let Ok(ep) = r.stream_position() {
                if ep >= next { break; }
                let Some((cid, csize)) = read_element_header(r) else { break };
                let cnext = r.stream_position().unwrap_or(next).saturating_add(csize).min(next);
                if cid == ID_CHAPTER_ATOM {
                    let mut start_ns = 0u64;
                    let mut title = String::new();
                    while let Ok(ap) = r.stream_position() {
                        if ap >= cnext { break; }
                        let Some((aid, asize)) = read_element_header(r) else { break };
                        let anext = r.stream_position().unwrap_or(cnext).saturating_add(asize).min(cnext);
                        match aid {
                            ID_CHAPTER_TIME_START => if let Some(v) = read_uint(r, asize) { start_ns = v; },
                            ID_CHAPTER_DISPLAY => {
                                while let Ok(dp) = r.stream_position() {
                                    if dp >= anext { break; }
                                    let Some((did, dsize)) = read_element_header(r) else { break };
                                    let dnext = r.stream_position().unwrap_or(anext).saturating_add(dsize).min(anext);
                                    if did == ID_CHAP_STRING && title.is_empty() && let Some(s) = read_utf8(r, dsize) {
                                        title = s;
                                    }
                                    if r.seek(SeekFrom::Start(dnext)).is_err() { break; }
                                }
                            }
                            _ => {}
                        }
                        if r.seek(SeekFrom::Start(anext)).is_err() { break; }
                    }
                    meta.chapters.push(MkvChapter {
                        start_ms: (start_ns / 1_000_000) as i64,
                        title: if title.is_empty() { format!("Chapter {}", meta.chapters.len() + 1) } else { title },
                    });
                }
                if r.seek(SeekFrom::Start(cnext)).is_err() { break; }
            }
        }
        if r.seek(SeekFrom::Start(next)).is_err() { break; }
    }
    meta.chapters.sort_by_key(|c| c.start_ms);
}

fn parse_attachments<R: Read + Seek>(r: &mut R, end: u64, meta: &mut MkvMetadata) {
    while let Ok(pos) = r.stream_position() {
        if pos >= end { break; }
        let Some((eid, esize)) = read_element_header(r) else { break };
        let next = r.stream_position().unwrap_or(end).saturating_add(esize).min(end);
        if eid == ID_ATTACHED_FILE && meta.fonts.len() < 16 {
            let mut name = String::new();
            let mut data = Vec::new();
            while let Ok(fp) = r.stream_position() {
                if fp >= next { break; }
                let Some((fid, fsize)) = read_element_header(r) else { break };
                let fnext = r.stream_position().unwrap_or(next).saturating_add(fsize).min(next);
                match fid {
                    ID_FILE_NAME => if let Some(s) = read_utf8(r, fsize) { name = s; },
                    ID_FILE_DATA => {
                        let lower = name.to_ascii_lowercase();
                        if (lower.ends_with(".ttf") || lower.ends_with(".otf") || lower.is_empty())
                            && fsize > 0
                            && fsize <= 8 * 1024 * 1024
                        {
                            let mut buf = vec![0u8; fsize as usize];
                            if r.read_exact(&mut buf).is_ok() {
                                data = buf;
                            }
                        }
                    }
                    _ => {}
                }
                if r.seek(SeekFrom::Start(fnext)).is_err() { break; }
            }
            let lower = name.to_ascii_lowercase();
            if !data.is_empty() && (lower.ends_with(".ttf") || lower.ends_with(".otf")) {
                meta.fonts.push(MkvFontAttachment { name, data });
            }
        }
        if r.seek(SeekFrom::Start(next)).is_err() { break; }
    }
}

fn read_element_header<R: Read>(r: &mut R) -> Option<(u32, u64)> {
    let mut b0 = [0u8; 1];
    r.read_exact(&mut b0).ok()?;
    let id_len = b0[0].leading_zeros() as usize + 1;
    if id_len > 4 {
        return None;
    }
    let mut id = b0[0] as u32;
    for _ in 1..id_len {
        let mut b = [0u8; 1];
        r.read_exact(&mut b).ok()?;
        id = (id << 8) | b[0] as u32;
    }
    let (size, _) = read_vint_size(r)?;
    Some((id, size))
}

fn read_vint_size<R: Read>(r: &mut R) -> Option<(u64, usize)> {
    let mut b0 = [0u8; 1];
    r.read_exact(&mut b0).ok()?;
    let len = b0[0].leading_zeros() as usize + 1;
    if len > 8 {
        return None;
    }
    let mask = if len == 8 { 0 } else { (1u8 << (8 - len)) - 1 };
    let mut val = (b0[0] & mask) as u64;
    let mut all_ones = (b0[0] & mask) == mask;
    for _ in 1..len {
        let mut b = [0u8; 1];
        r.read_exact(&mut b).ok()?;
        if b[0] != 0xFF {
            all_ones = false;
        }
        val = (val << 8) | b[0] as u64;
    }
    Some((if all_ones { u64::MAX } else { val }, len))
}

fn read_vint_value<R: Read>(r: &mut R) -> Option<(u64, usize)> {
    read_vint_size(r)
}

fn read_uint<R: Read>(r: &mut R, len: u64) -> Option<u64> {
    if len > 8 {
        return None;
    }
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf[8 - len as usize..]).ok()?;
    Some(u64::from_be_bytes(buf))
}

fn read_float<R: Read>(r: &mut R, len: u64) -> Option<f64> {
    match len {
        4 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).ok()?;
            Some(f32::from_be_bytes(b) as f64)
        }
        8 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).ok()?;
            Some(f64::from_be_bytes(b))
        }
        _ => None,
    }
}

fn read_utf8<R: Read>(r: &mut R, len: u64) -> Option<String> {
    if len > 64 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).trim_end_matches('\0').to_string())
}
