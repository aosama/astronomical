//! Source lists, consumer definitions, and embedded graph-view assets for the
//! pinned MLX performance profiler release.

/// MLX's consumer definitions for the Metal backend, as the profiler's CMake
/// passes them: the Metal surface, Accelerate's LAPACK layout and static
/// linkage. `NDEBUG` because MLX's headers change class layouts without it
/// and the linked MLX is a release build.
pub(crate) const METAL_CONSUMER_DEFINITIONS: [&str; 4] =
    ["MLX_STATIC", "_METAL_", "ACCELERATE_NEW_LAPACK", "NDEBUG"];

/// The library sources of the profiler's `CMakeLists.txt` at the pinned
/// release that every GPU backend compiles: capture, timelines, reports,
/// procedure comparisons, kernel launch records, data-and-arithmetic
/// judgements and the C API, without its demo, server or model code. One
/// more source is generated (`embedded_graph_view_assets`).
pub(crate) const PORTABLE_LIBRARY_SOURCES: [&str; 120] = [
    "graph_model.cpp",
    "node_work.cpp",
    "node_work_estimate.cpp",
    "custom_kernel_work.cpp",
    "cold_memory_sweep.cpp",
    "machine_ceilings.cpp",
    "work_limits.cpp",
    "timed_unit_work.cpp",
    "operation_totals.cpp",
    "advisor_foundations.cpp",
    "advisor_grouping.cpp",
    "plan_advisor.cpp",
    "plan_advisor_record.cpp",
    "logical_plan.cpp",
    "logical_plan_record.cpp",
    "advisor_rules/projection_pushdown_rule.cpp",
    "advisor_rules/sibling_projection_fusion_rule.cpp",
    "advisor_rules/whole_stage_fusion_rule.cpp",
    "advisor_rules/redundant_materialization_rule.cpp",
    "advisor_rules/topk_over_materialization_rule.cpp",
    "advisor_rules/sparse_gather_amplification_rule.cpp",
    "advisor_rules/serial_bubble_and_spill_rule.cpp",
    "advisor_rules/overlapping_slice_hoist_rule.cpp",
    "advisor_rules/memory_access_path_rule.cpp",
    "advisor_rules/strided_copy_and_tiny_chain_rule.cpp",
    "advisor_rules/occupancy_cliff_rule.cpp",
    "advisor_rules/host_stall_rule.cpp",
    "advisor_rules/async_pipelining_rule.cpp",
    "advisor_rules/cross_stream_stall_rule.cpp",
    "advisor_rules/command_buffer_fragmentation_rule.cpp",
    "advisor_rules/gemm_fusion_readiness_rule.cpp",
    "work_record.cpp",
    "host_span_recorder.cpp",
    "graph_build_timer.cpp",
    "telemetry.cpp",
    "latency_breakdown.cpp",
    "progress_reporter.cpp",
    "blocking_wait_summary.cpp",
    "dispatch_occupancy.cpp",
    "gpu_busy_time.cpp",
    "procedure_measurement.cpp",
    "round_profiler.cpp",
    "round_profile_record.cpp",
    "report_round_page.cpp",
    "run_memory_meter.cpp",
    "run_memory_record.cpp",
    "wired_memory_sample.cpp",
    "wired_memory_analysis.cpp",
    "wired_memory_sampler.cpp",
    "wired_memory_record.cpp",
    "report_wired_memory_section.cpp",
    "report_memory_verdict.cpp",
    "wire_release_probe.cpp",
    "report_procedure_page.cpp",
    "procedure_comparison_record.cpp",
    "procedure_report_files.cpp",
    "kernel_launch_summary.cpp",
    "gpu_timeline.cpp",
    "mixed_stream_overlap.cpp",
    "timeline_dependencies.cpp",
    "timed_units.cpp",
    "stage_plan.cpp",
    "stage_timeline.cpp",
    "timeline_console.cpp",
    "text_format.cpp",
    "latency_slices.cpp",
    "dot_writer.cpp",
    "embedded_graph_document.cpp",
    "exported_function_job.cpp",
    "graph_view_section.cpp",
    "report_assets.cpp",
    "report_components.cpp",
    "report_summary_section.cpp",
    "report_advisor_section.cpp",
    "report_logical_plan_section.cpp",
    "report_operation_totals_section.cpp",
    "report_task_table_section.cpp",
    "report_work_limits_section.cpp",
    "report_stage_table_section.cpp",
    "report_gantt_section.cpp",
    "report_comparison_page.cpp",
    "report_launch_comparison_section.cpp",
    "report_verdict_section.cpp",
    "comparison_record.cpp",
    "report_writer.cpp",
    "report_bundle.cpp",
    "sample_statistics.cpp",
    "output_agreement.cpp",
    "measurement_session.cpp",
    "paired_measurement.cpp",
    "sweep_measurement.cpp",
    "sweep_record.cpp",
    "report_sweep_page.cpp",
    "profile_diff.cpp",
    "profile_diff_record.cpp",
    "report_profile_diff_page.cpp",
    "multi_row_scaling_audit.cpp",
    "report_multi_row_audit_section.cpp",
    "speculative_plan_simulator.cpp",
    "speculative_plan_record.cpp",
    "report_speculative_plan_section.cpp",
    "sweep_cliff_analysis.cpp",
    "crossover_finder.cpp",
    "kernel_variant_sweep.cpp",
    "measurement_document.cpp",
    "measurement_file.cpp",
    "json_value.cpp",
    "json_writer.cpp",
    "console_output.cpp",
    "mlx_c_interop.cpp",
    "mlx_prefix_doctor.cpp",
    "c_api_advisor.cpp",
    "c_api_support.cpp",
    "c_api_graph_bridge.cpp",
    "mlx_perf_c_api.cpp",
    "mlx_perf_c_api_procedures.cpp",
    "mlx_perf_c_api_rounds.cpp",
    "mlx_perf_c_api_sweeps.cpp",
    "mlx_perf_c_api_wave4.cpp",
    "mlx_perf_c_api_wired_memory.cpp",
];

/// The Metal backend's sources (`MLX_PERF_METAL_BACKEND_SOURCES`): what
/// observes Metal command buffers, the device, the host clock and macOS's
/// memory readings. Their Metal and Objective-C headers exist only on macOS.
pub(crate) const METAL_BACKEND_SOURCES: [&str; 8] = [
    "metal_command_buffer_probe.cpp",
    "metal_gpu_device_facts.cpp",
    "metal_dispatch_recorder.cpp",
    "metal_object_classes.cpp",
    "metal_host_clock.cpp",
    "metal_submission_recorder.cpp",
    "macos_system_wired_memory.cpp",
    "macos_system_memory_pressure.cpp",
];

/// The CUDA backend's sources (`MLX_PERF_CUDA_BACKEND_SOURCES` at the pinned
/// release): the same observers over CUPTI and the CUDA driver, with Linux's
/// memory readings in place of macOS's. The Metal sources are not compiled.
pub(crate) const CUDA_BACKEND_SOURCES: [&str; 11] = [
    "cupti_session.cpp",
    "cuda_execution_probe.cpp",
    "cuda_mlx_streams.cpp",
    "cuda_gpu_synchronization.cpp",
    "cuda_host_hand_off.cpp",
    "cuda_gpu_device_facts.cpp",
    "cuda_dispatch_recorder.cpp",
    "cuda_host_clock.cpp",
    "cuda_submission_recorder.cpp",
    "linux_system_wired_memory.cpp",
    "linux_system_memory_pressure.cpp",
];

/// MLX's consumer definitions for the CUDA backend. `MLX_PERF_GPU_BACKEND_CUDA`
/// selects the CUDA branches of the profiler's headers, so every CUDA source
/// needs it. The rest match the Metal backend's: static linkage and `NDEBUG`.
pub(crate) const CUDA_CONSUMER_DEFINITIONS: [&str; 3] =
    ["MLX_STATIC", "MLX_PERF_GPU_BACKEND_CUDA", "NDEBUG"];

/// The report's interactive graph view: the function each embedded file is
/// served by and the file, in the pairs the profiler's `CMakeLists.txt`
/// declares. Two are vendored libraries (Cytoscape.js and its dagre layout,
/// MIT), the rest the profiler's own script and stylesheet.
pub(crate) const GRAPH_VIEW_ASSETS: [(&str, &str); 7] = [
    (
        "graph_view_cytoscape_script",
        "third_party/cytoscape/cytoscape.min.js",
    ),
    (
        "graph_view_dagre_layout_script",
        "third_party/cytoscape-dagre/cytoscape-dagre.min.js",
    ),
    (
        "graph_view_model_script",
        "src/graph_view/graph_view_model.js",
    ),
    (
        "graph_view_style_script",
        "src/graph_view/graph_view_style.js",
    ),
    (
        "graph_view_panels_script",
        "src/graph_view/graph_view_panels.js",
    ),
    ("graph_view_viewer_script", "src/graph_view/graph_view.js"),
    ("graph_view_stylesheet", "src/graph_view/graph_view.css"),
];
