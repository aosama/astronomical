The scheduled standalone build of the daemon failed.

Pull requests build the daemon together with every other package, so Cargo gives it the features of all of them. A release builds it alone. This check builds it alone once a night (`cargo build --locked --bins -p astronomical-daemon`), and a failure means the daemon now relies on a feature that only another package switches on.

To reproduce: run that command in a clean checkout, or `gh workflow run standalone-daemon-build.yml --ref <branch>`.

Close this issue when a night passes again.
