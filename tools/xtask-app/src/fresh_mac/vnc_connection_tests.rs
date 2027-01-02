use super::connection_from_tart_output;

#[test]
fn should_read_the_address_tart_prints_when_headless() {
    let connection =
        connection_from_tart_output("VNC server is running at vnc://:pw-one@127.0.0.1:53992\n")
            .expect("an address");
    assert_eq!(connection.host, "127.0.0.1");
    assert_eq!(connection.port, 53992);
    assert_eq!(connection.password, "pw-one");
    assert_eq!(connection.vncdotool_server(), "127.0.0.1::53992");
}

#[test]
fn should_ignore_the_dots_after_the_port_when_tart_opens_screen_sharing() {
    let connection =
        connection_from_tart_output("Opening vnc://:pw@127.0.0.1:53991...").expect("an address");
    assert_eq!(connection.port, 53991);
}

#[test]
fn should_take_the_last_address_in_a_log_kept_across_boots() {
    let tart_output = "Opening vnc://:old@127.0.0.1:50000...\nVNC server is running at vnc://:new@127.0.0.1:50001\n";
    let connection = connection_from_tart_output(tart_output).expect("an address");
    assert_eq!(
        (connection.password.as_str(), connection.port),
        ("new", 50001)
    );
}

#[test]
fn should_find_no_address_before_tart_prints_one() {
    assert_eq!(connection_from_tart_output(""), None);
    assert_eq!(
        connection_from_tart_output("Booting the virtual machine\n"),
        None
    );
}

#[test]
fn should_refuse_an_address_without_a_password_or_a_valid_port() {
    assert_eq!(connection_from_tart_output("vnc://127.0.0.1:5900"), None);
    assert_eq!(connection_from_tart_output("vnc://:@127.0.0.1:5900"), None);
    assert_eq!(
        connection_from_tart_output("vnc://:pw@127.0.0.1:99999"),
        None
    );
    assert_eq!(connection_from_tart_output("vnc://:pw@127.0.0.1:"), None);
}
