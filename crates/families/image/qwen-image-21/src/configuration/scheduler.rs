//! `scheduler/scheduler_config.json`: the flow-matching constants the schedule is built from.

use image_generation::image_config_parsing::{
    FlowMatchSchedulerExpectation, parse_and_validate_flow_match_scheduler,
};

use crate::FlowMatchSchedulerParams;

use super::QwenImage21ConfigError;

/// Flow-matching scheduler constants read from `scheduler/scheduler_config.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QwenImage21SchedulerConfig {
    pub num_train_timesteps: u32,
    pub params: FlowMatchSchedulerParams,
}

impl QwenImage21SchedulerConfig {
    pub fn parse(json_bytes: &[u8]) -> Result<Self, QwenImage21ConfigError> {
        const EXPECTATION: FlowMatchSchedulerExpectation = FlowMatchSchedulerExpectation {
            diffusers_version: "0.37.0.dev0",
            max_image_seq_len: 8_192,
            max_shift: 0.9,
            shift: 1.0,
            shift_terminal: Some(0.02),
        };
        let document = parse_and_validate_flow_match_scheduler(json_bytes, &EXPECTATION)?;
        Ok(Self {
            num_train_timesteps: document.num_train_timesteps,
            params: FlowMatchSchedulerParams {
                base_seq_len: document.base_image_seq_len as f64,
                max_seq_len: document.max_image_seq_len as f64,
                base_shift: document.base_shift,
                max_shift: document.max_shift,
                shift_terminal: document.shift_terminal.unwrap_or(0.0),
            },
        })
    }
}
