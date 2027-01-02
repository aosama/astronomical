use super::last_meaningful_line;

#[test]
fn should_show_the_last_real_error_line_after_library_warnings() {
    let error_output = "rfb.py:1132: CryptographyDeprecationWarning: TripleDES has moved\n  encryptor = Cipher()\nConnection refused\n\n";
    assert_eq!(last_meaningful_line(error_output), "Connection refused");
}

#[test]
fn should_answer_empty_text_when_there_is_no_error_output() {
    assert_eq!(last_meaningful_line(""), "");
    assert_eq!(last_meaningful_line("\n  \n"), "");
}
