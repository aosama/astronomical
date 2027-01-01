use std::time::Duration;

use astronomical_inference_worker::worker_process_runtime;
use ipc_protocol::{ChatModelCapabilities, ProtocolWriter, WorkerEvent};
use tokio::io::AsyncReadExt;

pub(crate) fn run() {
    let should_finish_with_blocked_stdin =
        std::env::args().any(|argument| argument == "--finish-with-blocked-stdin");
    worker_process_runtime::run_worker_future_with_bounded_runtime_shutdown(|| async move {
        if should_finish_with_blocked_stdin {
            let _blocked_stdin_read_task = tokio::spawn(async {
                let mut one_byte = [0_u8; 1];
                let _read_outcome = tokio::io::stdin().read(&mut one_byte).await;
            });
            tokio::time::sleep(Duration::from_millis(100)).await;
            return;
        }

        if ProtocolWriter::new(tokio::io::stdout())
            .send_event(&WorkerEvent::Ready {
                model_id: "astronomical/stubborn-worker".to_owned(),
                capabilities: ChatModelCapabilities {
                    supports_reasoning: false,
                    supports_tool_calls: false,
                    has_vision: false,
                    max_input_tokens: 241_664,
                    max_output_tokens: 20_480,
                    context_window: 262_144,
                    reasoning_efforts: Vec::new(),
                    default_reasoning_effort: None,
                }
                .into(),
            })
            .await
            .is_ok()
        {
            std::future::pending::<()>().await;
        }
    })
    .expect("the stubborn-worker fixture runtime should initialize");
}
