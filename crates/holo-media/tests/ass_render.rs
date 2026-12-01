use holo_media::ass::SubtitleDoc;
use holo_media::ass_render::AssCompositor;

const SCRIPT: &str = r#"[Script Info]
PlayResX: 1280
PlayResY: 720

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, ScaleX, ScaleY, Angle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV
Style: Default,DejaVuSans,48,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,100,100,0,2,0,2,20,20,20

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,Hello
"#;

#[test]
fn rasterises_an_active_cue() {
    let doc = SubtitleDoc::parse_auto(SCRIPT);
    let font = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/DejaVuSans.ttf")).unwrap();
    let mut comp = AssCompositor::new();
    comp.add_embedded_font("DejaVuSans.ttf", font);

    let (w, h, px, _) = comp.render(&doc, 2000, 0, 1280, 720, 100).expect("a cue is active at 2 s");
    assert!(w > 0 && h > 0);
    assert!(px.chunks(4).any(|p| p[3] > 0), "the cue drew some pixels");

    // When the cue ends, one empty "changed" frame tells the caller to clear, then nothing.
    let (w, h, _, changed) = comp.render(&doc, 5000, 0, 1280, 720, 100).expect("one clear signal");
    assert_eq!((w, h, changed), (0, 0, true));
    assert!(comp.render(&doc, 5100, 0, 1280, 720, 100).is_none(), "nothing is active after the clear");
}
