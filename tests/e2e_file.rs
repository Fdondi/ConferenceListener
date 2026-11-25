//! End-to-end file mode on real models (transcription only, first 60 s).
//!
//! Needs the models (scripts/fetch-models.sh) and a recording (scripts/fetch-eval-data.sh):
//!   TL_MODELS_DIR=<models root> cargo test --release -- --ignored
//! Optional: TL_TEST_AUDIO=<file> (default <data root>/eval/ES2004a-10min.wav).

use std::path::PathBuf;

use talk_listener::config::Config;
use talk_listener::pipeline::{ProcessOptions, process_file};
use talk_listener::store::Store;

#[test]
#[ignore = "needs downloaded models and audio"]
fn process_first_minute_without_llm() {
    let models = PathBuf::from(std::env::var("TL_MODELS_DIR").expect("set TL_MODELS_DIR"));
    let audio = std::env::var("TL_TEST_AUDIO").map_or_else(
        |_| talk_listener::paths::data_root().join("eval/ES2004a-10min.wav"),
        PathBuf::from,
    );
    let dir = tempfile::tempdir().unwrap();

    let mut cfg = Config::default();
    cfg.models.asr_dir = models.join("asr");
    cfg.models.diar_onnx = models.join("diar/nemotron3_diar_v3.onnx");
    cfg.storage.sessions_dir = dir.path().into();

    let out = process_file(
        &cfg,
        &ProcessOptions {
            input: audio,
            title: Some("e2e".into()),
            no_llm: true,
            max_secs: Some(60.0),
            db: None,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(
        (out.audio_secs - 60.0).abs() < 1.5,
        "audio {}",
        out.audio_secs
    );
    assert!(out.segments > 0);
    assert!(out.windows >= 1);

    let store = Store::open(&out.db_path).unwrap();
    let segs = store.segments().unwrap();
    assert!(
        segs.iter()
            .all(|s| s.t_end >= s.t_start && s.t_start < 61.0)
    );
    assert!(
        store
            .windows()
            .unwrap()
            .iter()
            .all(|w| w.status == "pending")
    );
    let report = std::fs::read_to_string(&out.report_path).unwrap();
    assert!(report.contains("## Transcript"));
    assert!(report.contains("run `tl extract` to complete"));
}
