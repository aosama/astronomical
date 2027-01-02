//! Runs Apple's offline Metal compiler over the compile jobs, several at a
//! time, remembering each source that compiled so an unchanged kernel is
//! never compiled twice.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use super::alloca_spill_check::{
    array_alloca_budget_for_job, find_oversized_thread_memory_allocas, format_spill_violation,
};
use super::compile_jobs::CompileJob;

/// Where a compiled source's digest is remembered, under the target folder.
const COMPILED_SOURCE_STORE: &str = "target/metal-kernel-check";
/// How often a long run prints its progress.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(5);
/// MLX compiles custom kernels in safe math mode unless asked otherwise
/// (`CompileOptions::math_mode` in MLX's `custom_kernel.h`).
const MATH_MODE_FLAG: &str = "-fmetal-math-mode=safe";
/// Digest discriminator so cached digests re-run whenever static AIR spill
/// rules or optimization flags change.
const AIR_SPILL_CHECK_POLICY_VERSION: &str = "air-o2-alloca-spill-v1";

/// Resolved path and version signature of Apple's offline Metal compiler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MetalCompilerToolchain {
    pub(crate) compiler_path: PathBuf,
    pub(crate) version_signature: String,
}

/// Resolves the Metal compiler binary and version once through `xcrun`,
/// failing closed with `toolchain_hint` if the toolchain is missing.
pub(crate) fn resolve_metal_compiler(
    toolchain_hint: &str,
) -> Result<MetalCompilerToolchain, String> {
    let find_run = Command::new("xcrun")
        .args(["-sdk", "macosx", "--find", "metal"])
        .output()
        .map_err(|_| toolchain_hint.to_owned())?;
    if !find_run.status.success() {
        return Err(toolchain_hint.to_owned());
    }
    let resolved_path_text = String::from_utf8_lossy(&find_run.stdout).trim().to_owned();
    if resolved_path_text.is_empty() {
        return Err(toolchain_hint.to_owned());
    }
    let compiler_path = PathBuf::from(resolved_path_text);
    let version_run = Command::new(&compiler_path)
        .arg("--version")
        .output()
        .map_err(|_| toolchain_hint.to_owned())?;
    if !version_run.status.success() {
        return Err(toolchain_hint.to_owned());
    }
    let version_signature = format!(
        "{}\n{}",
        String::from_utf8_lossy(&version_run.stdout).trim(),
        String::from_utf8_lossy(&version_run.stderr).trim()
    )
    .trim()
    .to_owned();
    Ok(MetalCompilerToolchain {
        compiler_path,
        version_signature,
    })
}

/// Where the compiler is and what it compiles against.
pub(crate) struct OfflineCompiler {
    pub(crate) mlx_source_directory: PathBuf,
    pub(crate) compiled_source_store: PathBuf,
    pub(crate) scratch_directory: PathBuf,
    pub(crate) metal_toolchain: MetalCompilerToolchain,
}

/// One job that did not compile, with the compiler's words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompileFailure {
    pub(crate) description: String,
    pub(crate) compiler_output: String,
}

impl OfflineCompiler {
    pub(crate) fn new(
        repository_root: &Path,
        mlx_source_directory: PathBuf,
        scratch_directory: PathBuf,
        metal_toolchain: MetalCompilerToolchain,
    ) -> Self {
        Self {
            mlx_source_directory,
            compiled_source_store: repository_root.join(COMPILED_SOURCE_STORE),
            scratch_directory,
            metal_toolchain,
        }
    }

    /// The digest a job's compile is remembered by: the source, language,
    /// compiler version, and flags, so any flag or toolchain change compiles
    /// everything again.
    fn job_digest(&self, compile_job: &CompileJob) -> String {
        let mut hasher = Sha256::new();
        hasher.update(compile_job.full_source.as_bytes());
        hasher.update(compile_job.language_version.as_bytes());
        hasher.update(MATH_MODE_FLAG.as_bytes());
        hasher.update(AIR_SPILL_CHECK_POLICY_VERSION.as_bytes());
        hasher.update(self.metal_toolchain.version_signature.as_bytes());
        hasher.update(array_alloca_budget_for_job(&compile_job.description).to_le_bytes());
        hasher.update(self.mlx_source_directory.to_string_lossy().as_bytes());
        lowercase_hex::encode_lowercase_hex(&hasher.finalize())
    }

    /// The jobs not compiled before, by digest; the same source twice is one job.
    pub(crate) fn pending_jobs(
        &self,
        compile_jobs: Vec<CompileJob>,
        is_fresh_run: bool,
    ) -> Vec<(String, CompileJob)> {
        let mut pending_jobs: Vec<(String, CompileJob)> = Vec::new();
        for compile_job in compile_jobs {
            let job_digest = self.job_digest(&compile_job);
            let is_remembered =
                !is_fresh_run && self.compiled_source_store.join(&job_digest).is_file();
            let mut is_duplicate = false;
            for (pending_digest, _) in &pending_jobs {
                is_duplicate |= *pending_digest == job_digest;
            }
            if !is_remembered && !is_duplicate {
                pending_jobs.push((job_digest, compile_job));
            }
        }
        pending_jobs
    }

    /// Compiles every pending job on `worker_count` threads, printing
    /// progress every five seconds, and returns the failures.
    pub(crate) fn compile_all(
        &self,
        pending_jobs: &[(String, CompileJob)],
        worker_count: usize,
    ) -> Vec<CompileFailure> {
        let next_job_index = AtomicUsize::new(0);
        let completed_job_count = AtomicUsize::new(0);
        let failures = Mutex::new(Vec::new());
        let started_at = Instant::now();
        std::thread::scope(|thread_scope| {
            for _ in 0..worker_count.max(1) {
                thread_scope.spawn(|| {
                    self.compile_worker(
                        pending_jobs,
                        &next_job_index,
                        &completed_job_count,
                        &failures,
                    )
                });
            }
            report_progress_until_done(pending_jobs.len(), &completed_job_count, started_at);
        });
        failures.into_inner().unwrap_or_default()
    }

    fn compile_worker(
        &self,
        pending_jobs: &[(String, CompileJob)],
        next_job_index: &AtomicUsize,
        completed_job_count: &AtomicUsize,
        failures: &Mutex<Vec<CompileFailure>>,
    ) {
        loop {
            let job_index = next_job_index.fetch_add(1, Ordering::SeqCst);
            let Some((job_digest, compile_job)) = pending_jobs.get(job_index) else {
                return;
            };
            match self.compile_one(job_digest, compile_job) {
                Ok(()) => {
                    let _ = std::fs::write(self.compiled_source_store.join(job_digest), "");
                }
                Err(compile_failure) => {
                    if let Ok(mut recorded_failures) = failures.lock() {
                        recorded_failures.push(compile_failure);
                    }
                }
            }
            completed_job_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn compile_one(
        &self,
        job_digest: &str,
        compile_job: &CompileJob,
    ) -> Result<(), CompileFailure> {
        let source_file = self.scratch_directory.join(format!("{job_digest}.metal"));
        let air_ir_file = self.scratch_directory.join(format!("{job_digest}.ll"));
        let failure = |compiler_output: String| CompileFailure {
            description: compile_job.description.clone(),
            compiler_output,
        };
        std::fs::write(&source_file, &compile_job.full_source)
            .map_err(|write_error| failure(write_error.to_string()))?;
        // Emit optimized textual AIR LLVM IR (-S -O2) in the same single
        // compiler pass so syntax/type validation and static thread-memory
        // alloca spill checks share one invocation per kernel instantiation.
        let compiler_run = Command::new(&self.metal_toolchain.compiler_path)
            .args(["-S", "-O2", "-w", MATH_MODE_FLAG])
            .arg(format!("-std={}", compile_job.language_version))
            .arg("-I")
            .arg(&self.mlx_source_directory)
            .arg("-DMLX_METAL_JIT")
            .arg(&source_file)
            .arg("-o")
            .arg(&air_ir_file)
            .output()
            .map_err(|launch_error| {
                failure(format!(
                    "{} could not start: {launch_error}",
                    self.metal_toolchain.compiler_path.display()
                ))
            })?;
        if !compiler_run.status.success() {
            let _ = std::fs::remove_file(&air_ir_file);
            return Err(self.keep_failed_source(
                job_digest,
                &source_file,
                compile_job,
                &String::from_utf8_lossy(&compiler_run.stderr),
            ));
        }
        let air_ir_text = std::fs::read_to_string(&air_ir_file)
            .map_err(|read_error| failure(format!("could not read AIR IR: {read_error}")))?;
        let _ = std::fs::remove_file(&air_ir_file);
        let max_allowed_bytes = array_alloca_budget_for_job(&compile_job.description);
        let spill_findings = find_oversized_thread_memory_allocas(&air_ir_text, max_allowed_bytes);
        if !spill_findings.is_empty() {
            let diagnostic = format_spill_violation(&spill_findings, max_allowed_bytes);
            return Err(self.keep_failed_source(
                job_digest,
                &source_file,
                compile_job,
                &diagnostic,
            ));
        }
        let _ = std::fs::remove_file(&source_file);
        Ok(())
    }

    fn keep_failed_source(
        &self,
        job_digest: &str,
        source_file: &Path,
        compile_job: &CompileJob,
        diagnostic: &str,
    ) -> CompileFailure {
        // The failed source is kept beside the remembered digests, so the
        // line numbers in the compiler's words can be read after the run.
        let kept_source = self
            .compiled_source_store
            .join(format!("failed-{job_digest}.metal"));
        let _ = std::fs::rename(source_file, &kept_source);
        CompileFailure {
            description: compile_job.description.clone(),
            compiler_output: format!("{diagnostic}\n(source kept at {})", kept_source.display()),
        }
    }
}

fn report_progress_until_done(
    job_count: usize,
    completed_job_count: &AtomicUsize,
    started_at: Instant,
) {
    let mut last_report_at = Instant::now();
    loop {
        let completed_jobs = completed_job_count.load(Ordering::SeqCst);
        if completed_jobs >= job_count {
            return;
        }
        if last_report_at.elapsed() >= PROGRESS_INTERVAL {
            let elapsed_seconds = started_at.elapsed().as_secs_f64();
            let remaining_seconds = elapsed_seconds / completed_jobs.max(1) as f64
                * (job_count - completed_jobs) as f64;
            println!(
                "[check-metal-kernels] compiled {completed_jobs}/{job_count} ({:.0}%) elapsed={elapsed_seconds:.0}s eta={remaining_seconds:.0}s",
                completed_jobs as f64 * 100.0 / job_count as f64
            );
            last_report_at = Instant::now();
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}
