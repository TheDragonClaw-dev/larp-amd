//! The log's writer (`larp_core::logging`) with `LARP_EXP_LOG_THREAD` on:
//! lines below `warn` are written by a thread of their own. Run in a child process (the log goes to its
//! stderr): every line arrives, a `warn` line after every line made before
//! it, and `flush` before an abrupt end loses nothing.

use std::process::Command;

const CHILD: &str = "LARP_CORE_LOGGING_ORDER_CHILD";
const BEFORE: usize = 2000;
const AFTER: usize = 500;

#[test]
fn lines_arrive_whole_and_in_order() {
    if std::env::var_os(CHILD).is_some() {
        larp_core::logging::init();
        for i in 0..BEFORE {
            tracing::info!("line {i}");
        }
        tracing::warn!("the warning");
        for i in BEFORE..BEFORE + AFTER {
            tracing::info!("line {i}");
        }
        larp_core::logging::flush();
        // An end that says nothing, as the title's end (`TerminateProcess`).
        std::process::exit(0);
    }
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "lines_arrive_whole_and_in_order", "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .env("LARP_EXP_LOG_THREAD", "1")
        .env("LARP_LOG", "info")
        .env("NO_COLOR", "1")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stderr);
    let mut seen = Vec::new();
    let mut warned_at = None;
    for line in text.lines() {
        if line.contains("the warning") {
            warned_at = Some(seen.len());
        } else if let Some(n) = line.rsplit("line ").next().and_then(|n| n.trim().parse::<usize>().ok()) {
            seen.push(n);
        }
    }
    assert_eq!(seen, (0..BEFORE + AFTER).collect::<Vec<_>>(), "every line, in order");
    assert_eq!(warned_at, Some(BEFORE), "the warning after every line made before it");
}
