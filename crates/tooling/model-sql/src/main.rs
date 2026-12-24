use std::process::ExitCode;

fn main() -> ExitCode {
    let raw_arguments: Vec<String> = std::env::args().skip(1).collect();
    match model_sql::cli::execute_cli(&raw_arguments) {
        Ok(rendered_output) => {
            print!("{rendered_output}");
            ExitCode::SUCCESS
        }
        Err(error_message) => {
            eprintln!("{error_message}");
            ExitCode::FAILURE
        }
    }
}
