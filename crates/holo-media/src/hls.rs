//! Pure-Rust HLS (`.m3u8`) Master & Media playlist parser, variant resolver,
//! and embedded `127.0.0.1` fMP4 (`#EXT-X-MAP` / `.m4s` / `#EXT-X-BYTERANGE`) HTTP proxy.
//!
//! Android's legacy `MediaPlayer` (NuPlayer) plays classic MPEG-TS (`.ts`) HLS directly
//! but often rejects modern HLSv6/v7 fMP4 playlists (such as 4K 10-bit HEVC `.m4s` or
//! byte-ranged fMP4). When an fMP4 HLS playlist is detected, this module concatenates the
//! `#EXT-X-MAP` init box (`ftyp` + `moov`) followed by sequential `moof` + `mdat` fragments
//! over a zero-disk local `127.0.0.1` HTTP stream with keep-alive upstream pooling.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::Duration;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HlsVariant {
    pub label: String,
    pub url: String,
    pub bandwidth: u64,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteRange {
    pub offset: u64,
    pub len: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HlsSegment {
    pub url: String,
    pub duration_ms: i64,
    pub byterange: Option<ByteRange>,
}

#[derive(Clone, Debug, Default)]
pub struct HlsPlaylist {
    pub is_master: bool,
    pub is_live: bool,
    pub is_fmp4: bool,
    pub total_duration_ms: i64,
    pub variants: Vec<HlsVariant>,
    pub init_map: Option<HlsSegment>,
    pub segments: Vec<HlsSegment>,
}

#[derive(Clone, Debug)]
pub struct HlsResolved {
    pub play_url: String,
    pub is_live: bool,
    pub is_fmp4: bool,
    pub duration_ms: i64,
    pub variants: Vec<HlsVariant>,
}

fn http_agent() -> ureq::Agent {
    let cfg = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .build();
    ureq::Agent::new_with_config(cfg)
}

/// Fetch and parse an HLS `.m3u8` URL over HTTP/HTTPS (rustls, pure Rust).
pub fn fetch_playlist(url: &str) -> Result<HlsPlaylist, String> {
    let agent = http_agent();
    let mut resp = agent
        .get(url)
        .header("User-Agent", "HoloVideo/0.1")
        .call()
        .map_err(|e| format!("HTTP error: {e}"))?;
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Read error: {e}"))?;
    Ok(parse_m3u8(url, &body))
}

/// Resolve any HLS master or media playlist into a playable URL for Android `MediaPlayer`.
/// Classic `.ts` HLS plays directly; modern fMP4 (`#EXT-X-MAP` / `.m4s`) HLS streams
/// transparently through the embedded `127.0.0.1` fMP4 proxy.
pub fn resolve_playback(url: &str) -> Result<HlsResolved, String> {
    let pl = fetch_playlist(url)?;
    if pl.is_master && !pl.variants.is_empty() {
        let top_url = pl.variants[0].url.clone();
        if let Ok(media) = fetch_playlist(&top_url) {
            if media.is_fmp4 && !media.segments.is_empty() {
                let proxy_url = register_fmp4_proxy(media.clone())?;
                return Ok(HlsResolved {
                    play_url: proxy_url,
                    is_live: media.is_live,
                    is_fmp4: true,
                    duration_ms: media.total_duration_ms,
                    variants: pl.variants,
                });
            }
            return Ok(HlsResolved {
                play_url: url.to_string(),
                is_live: media.is_live,
                is_fmp4: false,
                duration_ms: media.total_duration_ms,
                variants: pl.variants,
            });
        }
        return Ok(HlsResolved {
            play_url: url.to_string(),
            is_live: pl.is_live,
            is_fmp4: false,
            duration_ms: pl.total_duration_ms,
            variants: pl.variants,
        });
    }

    if pl.is_fmp4 && !pl.segments.is_empty() {
        let proxy_url = register_fmp4_proxy(pl.clone())?;
        return Ok(HlsResolved {
            play_url: proxy_url,
            is_live: pl.is_live,
            is_fmp4: true,
            duration_ms: pl.total_duration_ms,
            variants: Vec::new(),
        });
    }

    Ok(HlsResolved {
        play_url: url.to_string(),
        is_live: pl.is_live,
        is_fmp4: false,
        duration_ms: pl.total_duration_ms,
        variants: pl.variants,
    })
}

/// Parse an `#EXTM3U` master or media playlist and resolve relative URLs,
/// `#EXT-X-MAP` init boxes, and `#EXT-X-BYTERANGE` slices.
pub fn parse_m3u8(base_url: &str, text: &str) -> HlsPlaylist {
    let mut pl = HlsPlaylist::default();
    let mut pending_stream: Option<(u64, u32, u32, String)> = None;
    let mut pending_dur_ms: i64 = 0;
    let mut pending_br: Option<ByteRange> = None;
    let mut last_br_end: u64 = 0;
    let mut seen_variant_urls: HashSet<String> = HashSet::new();
    let mut has_endlist = false;
    let mut seg_dur_sec = 0.0f64;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(attrs) = line.strip_prefix("#EXT-X-STREAM-INF:") {
            pl.is_master = true;
            let bw = parse_attr(attrs, "BANDWIDTH").and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
            let (w, h) = parse_attr(attrs, "RESOLUTION")
                .and_then(|v| v.split_once('x'))
                .and_then(|(ws, hs)| Some((ws.parse::<u32>().ok()?, hs.parse::<u32>().ok()?)))
                .unwrap_or((0, 0));
            let name = parse_attr(attrs, "NAME").unwrap_or_default().trim_matches('"').to_string();
            pending_stream = Some((bw, w, h, name));
        } else if let Some(attrs) = line.strip_prefix("#EXT-X-MAP:") {
            if let Some(uri) = parse_attr(attrs, "URI") {
                let br = parse_attr(attrs, "BYTERANGE").and_then(|s| parse_byterange(s, 0));
                if let Some(ref b) = br {
                    last_br_end = b.offset + b.len;
                }
                pl.init_map = Some(HlsSegment {
                    url: resolve_url(base_url, uri),
                    duration_ms: 0,
                    byterange: br,
                });
                pl.is_fmp4 = true;
            }
        } else if let Some(rest) = line.strip_prefix("#EXT-X-BYTERANGE:") {
            if let Some(br) = parse_byterange(rest.trim(), last_br_end) {
                last_br_end = br.offset + br.len;
                pending_br = Some(br);
            }
        } else if let Some(rest) = line.strip_prefix("#EXTINF:") {
            if let Some(secs) = rest.split(',').next().and_then(|s| s.trim().parse::<f64>().ok()) {
                let s = secs.max(0.0);
                seg_dur_sec += s;
                pending_dur_ms = (s * 1000.0).round() as i64;
            }
        } else if line == "#EXT-X-ENDLIST" {
            has_endlist = true;
        } else if !line.starts_with('#') {
            if let Some((bw, w, h, name)) = pending_stream.take() {
                let resolved = resolve_url(base_url, line);
                if seen_variant_urls.insert(resolved.clone()) {
                    let label = if !name.is_empty() {
                        name
                    } else if h > 0 {
                        format!("{h}p ({:.1} Mbps)", bw as f64 / 1_000_000.0)
                    } else if bw > 0 {
                        format!("{:.1} Mbps", bw as f64 / 1_000_000.0)
                    } else {
                        format!("Stream {}", pl.variants.len() + 1)
                    };
                    pl.variants.push(HlsVariant {
                        label,
                        url: resolved,
                        bandwidth: bw,
                        width: w,
                        height: h,
                    });
                }
            } else {
                let resolved = resolve_url(base_url, line);
                let low = resolved.split('?').next().unwrap_or(&resolved).to_ascii_lowercase();
                if low.ends_with(".m4s") || low.ends_with(".mp4") || low.ends_with(".m4v") {
                    pl.is_fmp4 = true;
                }
                pl.segments.push(HlsSegment {
                    url: resolved,
                    duration_ms: pending_dur_ms,
                    byterange: pending_br.take(),
                });
                pending_dur_ms = 0;
            }
        }
    }
    pl.variants.sort_by(|a, b| b.height.cmp(&a.height).then_with(|| b.bandwidth.cmp(&a.bandwidth)));
    pl.total_duration_ms = (seg_dur_sec * 1000.0).round() as i64;
    pl.is_live = !pl.is_master && !has_endlist && seg_dur_sec > 0.0;
    pl
}

fn parse_byterange(spec: &str, default_offset: u64) -> Option<ByteRange> {
    let clean = spec.trim().trim_matches('"');
    if let Some((len_s, off_s)) = clean.split_once('@') {
        let len = len_s.trim().parse::<u64>().ok()?;
        let offset = off_s.trim().parse::<u64>().ok()?;
        Some(ByteRange { offset, len })
    } else {
        let len = clean.parse::<u64>().ok()?;
        Some(ByteRange { offset: default_offset, len })
    }
}

fn parse_attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    // Match exact attribute key (at start or immediately after a comma) so BANDWIDTH doesn't match AVERAGE-BANDWIDTH.
    let needle = format!("{key}=");
    let mut start = 0;
    while let Some(rel) = attrs[start..].find(&needle) {
        let pos = start + rel;
        let ok_boundary = pos == 0 || matches!(attrs.as_bytes()[pos - 1], b',' | b' ');
        if ok_boundary {
            let rest = &attrs[pos + needle.len()..];
            return if let Some(q) = rest.strip_prefix('"') {
                let end = q.find('"').unwrap_or(q.len());
                Some(&q[..end])
            } else {
                let end = rest.find(',').unwrap_or(rest.len());
                Some(rest[..end].trim())
            };
        }
        start = pos + 1;
    }
    None
}

pub fn resolve_url(base: &str, rel: &str) -> String {
    if rel.starts_with("http://") || rel.starts_with("https://") {
        return rel.to_string();
    }
    let clean_base = base.split('?').next().unwrap_or(base);
    if rel.starts_with('/') {
        if let Some(scheme_end) = clean_base.find("://") {
            let after = &clean_base[scheme_end + 3..];
            let host_end = after.find('/').map_or(clean_base.len(), |i| scheme_end + 3 + i);
            return format!("{}{rel}", &clean_base[..host_end]);
        }
    }
    if let Some(slash) = clean_base.rfind('/') {
        format!("{}/{rel}", &clean_base[..slash])
    } else {
        rel.to_string()
    }
}

// --- Embedded Pure-Rust 127.0.0.1 fMP4 HLS Streaming Proxy ---

struct Fmp4Entry {
    playlist: HlsPlaylist,
    init_cache: Mutex<Option<Vec<u8>>>,
    seg_lengths: Mutex<Vec<Option<u64>>>,
}

struct HlsProxy {
    port: u16,
    entries: Arc<Mutex<HashMap<u64, Arc<Fmp4Entry>>>>,
}

static HLS_PROXY: OnceLock<HlsProxy> = OnceLock::new();
static NEXT_HLS_ID: AtomicU64 = AtomicU64::new(1);

fn ensure_fmp4_proxy() -> Result<&'static HlsProxy, String> {
    if let Some(p) = HLS_PROXY.get() {
        return Ok(p);
    }
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("fMP4 proxy bind: {e}"))?;
    let port = listener.local_addr().map_err(|e| format!("fMP4 proxy addr: {e}"))?.port();
    let entries: Arc<Mutex<HashMap<u64, Arc<Fmp4Entry>>>> = Arc::new(Mutex::new(HashMap::new()));
    let srv_entries = entries.clone();

    thread::Builder::new()
        .name("hls-fmp4-proxy".into())
        .spawn(move || {
            for conn in listener.incoming().flatten() {
                let map = srv_entries.clone();
                let _ = thread::Builder::new().name("hls-fmp4-conn".into()).spawn(move || {
                    serve_fmp4_connection(conn, &map);
                });
            }
        })
        .map_err(|e| format!("fMP4 proxy thread: {e}"))?;

    let _ = HLS_PROXY.set(HlsProxy { port, entries });
    Ok(HLS_PROXY.get().expect("just set"))
}

/// Register a parsed fMP4 HLS media playlist with the embedded local HTTP proxy and return
/// a `http://127.0.0.1:<port>/fmp4/<id>.mp4` URL playable by Android `MediaPlayer`.
pub fn register_fmp4_proxy(playlist: HlsPlaylist) -> Result<String, String> {
    let proxy = ensure_fmp4_proxy()?;
    let id = NEXT_HLS_ID.fetch_add(1, Ordering::Relaxed);
    let init_lens: Vec<Option<u64>> = playlist
        .segments
        .iter()
        .map(|s| s.byterange.as_ref().map(|b| b.len))
        .collect();
    {
        let mut map = proxy.entries.lock().unwrap();
        if map.len() > 8 {
            if let Some(&oldest) = map.keys().min() {
                map.remove(&oldest);
            }
        }
        map.insert(
            id,
            Arc::new(Fmp4Entry {
                playlist,
                init_cache: Mutex::new(None),
                seg_lengths: Mutex::new(init_lens),
            }),
        );
    }
    Ok(format!("http://127.0.0.1:{}/fmp4/{id}.mp4", proxy.port))
}

fn serve_fmp4_connection(mut stream: TcpStream, entries: &Mutex<HashMap<u64, Arc<Fmp4Entry>>>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_nodelay(true);

    let mut req_line = String::new();
    let mut range_start: Option<u64> = None;
    let mut range_end: Option<u64> = None;
    {
        let mut br = BufReader::new(&stream);
        if br.read_line(&mut req_line).is_err() || req_line.is_empty() {
            return;
        }
        let mut hdr = String::new();
        while br.read_line(&mut hdr).is_ok() {
            let trimmed = hdr.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some(val) = trimmed
                .strip_prefix("Range:")
                .or_else(|| trimmed.strip_prefix("range:"))
                && let Some(spec) = val.trim().strip_prefix("bytes=")
                && let Some((s, e)) = spec.split_once('-')
            {
                range_start = s.trim().parse::<u64>().ok();
                range_end = e.trim().parse::<u64>().ok();
            }
            hdr.clear();
        }
    }
    let _ = stream.set_read_timeout(None);

    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_path = parts.next().unwrap_or("");
    let (path, _query) = raw_path.split_once('?').unwrap_or((raw_path, ""));

    let id = path
        .strip_prefix("/fmp4/")
        .and_then(|s| s.strip_suffix(".mp4"))
        .and_then(|s| s.parse::<u64>().ok());

    let Some(entry) = id.and_then(|i| entries.lock().unwrap().get(&i).cloned()) else {
        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    };

    let agent = http_agent();

    // Ensure init_map is fetched & cached so its exact byte length is known for Range offsets.
    let init_bytes: Vec<u8> = if let Some(ref map_seg) = entry.playlist.init_map {
        let cached = entry.init_cache.lock().unwrap().clone();
        match cached {
            Some(b) => b,
            None => match fetch_segment_bytes(&agent, map_seg) {
                Ok(b) => {
                    *entry.init_cache.lock().unwrap() = Some(b.clone());
                    b
                }
                Err(_) => {
                    let _ = stream.write_all(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    return;
                }
            },
        }
    } else {
        Vec::new()
    };

    let req_start = range_start.unwrap_or(0);
    // Estimate or compute exact total virtual length for valid HTTP 206 Content-Range headers.
    let total_est = {
        let lens = entry.seg_lengths.lock().unwrap();
        let all_known = lens.iter().all(|l| l.is_some());
        if all_known {
            init_bytes.len() as u64 + lens.iter().filter_map(|&l| l).sum::<u64>()
        } else {
            let known_sum: u64 = init_bytes.len() as u64 + lens.iter().filter_map(|&l| l).sum::<u64>();
            let unknown_cnt = lens.iter().filter(|l| l.is_none()).count() as u64;
            known_sum
                .saturating_add(unknown_cnt.saturating_mul(8 * 1024 * 1024))
                .max(req_start.saturating_add(64 * 1024 * 1024))
        }
    };

    if method.eq_ignore_ascii_case("HEAD") {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nAccept-Ranges: bytes\r\nContent-Length: {total_est}\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.write_all(hdr.as_bytes());
        return;
    }

    let max_bytes: Option<u64> = range_end.map(|e| e.saturating_sub(req_start).saturating_add(1));

    if range_start.is_some() {
        let end_hdr = range_end
            .map(|e| e.min(total_est.saturating_sub(1)))
            .unwrap_or_else(|| total_est.saturating_sub(1));
        let hdr = if let Some(len) = max_bytes {
            format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Type: video/mp4\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {req_start}-{end_hdr}/{total_est}\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
            )
        } else {
            format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Type: video/mp4\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {req_start}-{end_hdr}/{total_est}\r\nConnection: close\r\n\r\n"
            )
        };
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
    } else {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
    }

    let mut pos: u64 = 0;
    let mut remaining_limit = max_bytes;

    // 1. Stream (or skip) init segment bytes
    let init_len = init_bytes.len() as u64;
    if req_start < init_len {
        let off = req_start as usize;
        let mut slice = &init_bytes[off..];
        if let Some(rem) = remaining_limit {
            let take = (rem as usize).min(slice.len());
            slice = &slice[..take];
        }
        if stream.write_all(slice).is_err() {
            return;
        }
        if let Some(ref mut rem) = remaining_limit {
            *rem = rem.saturating_sub(slice.len() as u64);
            if *rem == 0 {
                return;
            }
        }
    }
    pos += init_len;

    // 2. Stream (or skip via Range) each fMP4 moof+mdat fragment
    let mut buf = vec![0u8; 64 * 1024];
    for (idx, seg) in entry.playlist.segments.iter().enumerate() {
        let known_len = entry.seg_lengths.lock().unwrap().get(idx).copied().flatten();
        if req_start > pos {
            // Need to skip ahead before emitting bytes: get segment length if unknown.
            let seg_len = match known_len {
                Some(l) => l,
                None => match probe_segment_len(&agent, seg) {
                    Some(l) => {
                        if let Some(slot) = entry.seg_lengths.lock().unwrap().get_mut(idx) {
                            *slot = Some(l);
                        }
                        l
                    }
                    None => return,
                },
            };
            if req_start >= pos + seg_len {
                pos += seg_len;
                continue;
            }
            // Partial skip inside this segment
            let skip_in_seg = req_start - pos;
            match stream_segment_to_socket(&agent, seg, skip_in_seg, &mut remaining_limit, &mut stream, &mut buf) {
                Ok(_) => {
                    pos += seg_len;
                    if remaining_limit == Some(0) {
                        return;
                    }
                }
                Err(()) => return,
            }
        } else {
            match stream_segment_to_socket(&agent, seg, 0, &mut remaining_limit, &mut stream, &mut buf) {
                Ok(seg_total_opt) => {
                    if let Some(l) = seg_total_opt {
                        if let Some(slot) = entry.seg_lengths.lock().unwrap().get_mut(idx) {
                            *slot = Some(l);
                        }
                        pos += l;
                    }
                    if remaining_limit == Some(0) {
                        return;
                    }
                }
                Err(()) => return,
            }
        }
    }
}

fn probe_segment_len(agent: &ureq::Agent, seg: &HlsSegment) -> Option<u64> {
    if let Some(ref br) = seg.byterange {
        return Some(br.len);
    }
    let resp = agent.head(&seg.url).header("User-Agent", "HoloVideo/0.1").call().ok()?;
    resp.headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
}

fn fetch_segment_bytes(agent: &ureq::Agent, seg: &HlsSegment) -> Result<Vec<u8>, String> {
    let mut req = agent.get(&seg.url).header("User-Agent", "HoloVideo/0.1");
    if let Some(ref br) = seg.byterange {
        let end = br.offset + br.len.saturating_sub(1);
        req = req.header("Range", &format!("bytes={}-{end}", br.offset));
    }
    let mut resp = req.call().map_err(|e| format!("init fetch: {e}"))?;
    let mut out = Vec::new();
    resp.body_mut()
        .as_reader()
        .read_to_end(&mut out)
        .map_err(|e| format!("init read: {e}"))?;
    Ok(out)
}

fn stream_segment_to_socket(
    agent: &ureq::Agent,
    seg: &HlsSegment,
    skip_in_seg: u64,
    remaining_limit: &mut Option<u64>,
    dst: &mut TcpStream,
    buf: &mut [u8],
) -> Result<Option<u64>, ()> {
    let mut req = agent.get(&seg.url).header("User-Agent", "HoloVideo/0.1");
    if let Some(ref br) = seg.byterange {
        let start = br.offset + skip_in_seg;
        let end = br.offset + br.len.saturating_sub(1);
        if start > end {
            return Ok(Some(br.len));
        }
        req = req.header("Range", &format!("bytes={start}-{end}"));
    } else if skip_in_seg > 0 {
        req = req.header("Range", &format!("bytes={skip_in_seg}-"));
    }
    let mut resp = req.call().map_err(|_| ())?;
    let hdr_len = if skip_in_seg == 0 {
        seg.byterange.as_ref().map(|b| b.len).or_else(|| {
            resp.headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
        })
    } else {
        seg.byterange.as_ref().map(|b| b.len)
    };
    let mut reader = resp.body_mut().as_reader();
    let mut read_total: u64 = 0;
    loop {
        let max_read = match *remaining_limit {
            Some(0) => break,
            Some(r) => (r as usize).min(buf.len()),
            None => buf.len(),
        };
        let n = reader.read(&mut buf[..max_read]).map_err(|_| ())?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n]).map_err(|_| ())?;
        read_total += n as u64;
        if let Some(ref mut r) = *remaining_limit {
            *r = r.saturating_sub(n as u64);
        }
    }
    Ok(hdr_len.or_else(|| if skip_in_seg == 0 && remaining_limit.is_none() { Some(read_total) } else { None }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_master_hls_and_resolves_relative_variants() {
        let m3u8 = r#"#EXTM3U
#EXT-X-STREAM-INF:AVERAGE-BANDWIDTH=1100000,BANDWIDTH=1200000,RESOLUTION=854x480
480p/index.m3u8
#EXT-X-STREAM-INF:AVERAGE-BANDWIDTH=5000000,BANDWIDTH=5200000,RESOLUTION=1920x1080
/live/1080p.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=5200000,RESOLUTION=1920x1080
/live/1080p.m3u8
"#;
        let pl = parse_m3u8("https://cdn.example.com/shows/ep1/master.m3u8?token=abc", m3u8);
        assert!(pl.is_master);
        // Duplicate variant URLs deduplicated; BANDWIDTH matched cleanly (not AVERAGE-BANDWIDTH)
        assert_eq!(pl.variants.len(), 2);
        assert_eq!(pl.variants[0].height, 1080);
        assert_eq!(pl.variants[0].bandwidth, 5_200_000);
        assert_eq!(pl.variants[0].url, "https://cdn.example.com/live/1080p.m3u8");
        assert_eq!(pl.variants[1].height, 480);
        assert_eq!(pl.variants[1].url, "https://cdn.example.com/shows/ep1/480p/index.m3u8");
    }

    #[test]
    fn detects_vod_vs_live_media_playlist() {
        let vod = "#EXTM3U\n#EXTINF:6.0,\nseg1.ts\n#EXTINF:4.5,\nseg2.ts\n#EXT-X-ENDLIST\n";
        let p = parse_m3u8("https://a.example/x.m3u8", vod);
        assert!(!p.is_live);
        assert!(!p.is_fmp4);
        assert_eq!(p.total_duration_ms, 10500);

        let live = "#EXTM3U\n#EXTINF:2.0,\nlive1.ts\n";
        assert!(parse_m3u8("https://a.example/live.m3u8", live).is_live);
    }

    #[test]
    fn parses_fmp4_ext_x_map_and_byteranges() {
        let m3u8 = r#"#EXTM3U
#EXT-X-VERSION:7
#EXT-X-MAP:URI="main.mp4",BYTERANGE="721@0"
#EXTINF:6.0,
#EXT-X-BYTERANGE:1000@721
main.mp4
#EXTINF:6.0,
#EXT-X-BYTERANGE:2000
main.mp4
#EXT-X-ENDLIST
"#;
        let pl = parse_m3u8("https://cdn.example.com/v9/prog_index.m3u8", m3u8);
        assert!(pl.is_fmp4);
        let init = pl.init_map.as_ref().expect("init map");
        assert_eq!(init.url, "https://cdn.example.com/v9/main.mp4");
        assert_eq!(init.byterange, Some(ByteRange { offset: 0, len: 721 }));
        assert_eq!(pl.segments.len(), 2);
        assert_eq!(pl.segments[0].byterange, Some(ByteRange { offset: 721, len: 1000 }));
        assert_eq!(pl.segments[1].byterange, Some(ByteRange { offset: 1721, len: 2000 }));
    }

    #[test]
    fn fmp4_proxy_concatenates_init_and_fragments_over_loopback() {
        // Tiny mock upstream HTTP server serving init + 2 fragments
        let upstream = TcpListener::bind("127.0.0.1:0").unwrap();
        let uport = upstream.local_addr().unwrap().port();
        thread::spawn(move || {
            for _ in 0..3 {
                if let Ok((mut s, _)) = upstream.accept() {
                    let mut line = String::new();
                    let _ = BufReader::new(&s).read_line(&mut line);
                    let body: &[u8] = if line.contains("/init.mp4") {
                        b"FTYPMOOV"
                    } else if line.contains("/s1.m4s") {
                        b"MOOF1"
                    } else {
                        b"MOOF2"
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = s.write_all(resp.as_bytes());
                    let _ = s.write_all(body);
                }
            }
        });

        let pl = HlsPlaylist {
            is_fmp4: true,
            init_map: Some(HlsSegment {
                url: format!("http://127.0.0.1:{uport}/init.mp4"),
                duration_ms: 0,
                byterange: None,
            }),
            segments: vec![
                HlsSegment { url: format!("http://127.0.0.1:{uport}/s1.m4s"), duration_ms: 5000, byterange: None },
                HlsSegment { url: format!("http://127.0.0.1:{uport}/s2.m4s"), duration_ms: 5000, byterange: None },
            ],
            ..Default::default()
        };
        let proxy_url = register_fmp4_proxy(pl).unwrap();
        let mut resp = ureq::get(&proxy_url).call().unwrap();
        let mut out = Vec::new();
        resp.body_mut().as_reader().read_to_end(&mut out).unwrap();
        assert_eq!(out, b"FTYPMOOVMOOF1MOOF2");
    }
}
