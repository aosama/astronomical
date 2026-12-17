use std::process::ExitCode;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match offline_model_tools::dispatch_subcommand(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error_message) => {
            eprintln!("{error_message}");
            ExitCode::FAILURE
        }
    }
}
