use runtime_integration::{MlxMemoryLimits, MlxRuntime};

pub(crate) struct RuntimeMemoryLimitGuard {
    runtime: MlxRuntime,
    original_memory_limits: MlxMemoryLimits,
    has_restored_original_limits: bool,
}

impl RuntimeMemoryLimitGuard {
    pub(crate) fn new(
        mut runtime: MlxRuntime,
        original_memory_limits: MlxMemoryLimits,
        constrained_memory_limits: MlxMemoryLimits,
    ) -> Self {
        runtime
            .update_memory_limits(constrained_memory_limits)
            .expect("the test should install the constrained memory ceiling");
        Self {
            runtime,
            original_memory_limits,
            has_restored_original_limits: false,
        }
    }

    pub(crate) fn runtime(&self) -> &MlxRuntime {
        &self.runtime
    }

    pub(crate) fn restore(&mut self) {
        if self.has_restored_original_limits {
            return;
        }
        self.runtime
            .update_memory_limits(self.original_memory_limits)
            .expect("the test should restore the original memory limits");
        self.has_restored_original_limits = true;
    }
}

impl Drop for RuntimeMemoryLimitGuard {
    fn drop(&mut self) {
        if !self.has_restored_original_limits {
            let _restore_result = self
                .runtime
                .update_memory_limits(self.original_memory_limits);
        }
        let _cleanup_result = self
            .runtime
            .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
    }
}
