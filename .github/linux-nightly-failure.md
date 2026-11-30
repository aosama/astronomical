The scheduled Linux build of the workspace failed.

The workspace is built and tested on Linux x86_64 and aarch64 once a night by the `Linux MLX workspace` workflow, not on pull requests. A failure here means a change merged since the last passing night does not build, or does not pass its tests, on Linux.

To reproduce on a branch: `gh workflow run linux-mlx.yml --ref <branch>`.

Close this issue when a night passes again.
