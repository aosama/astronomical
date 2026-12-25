//! Zero-overhead Knowledge Pack serving attachment and `astro_ssd_prompt_cache`
//! prefix breakpoint pinning (`#3519`).

use ipc_protocol::{ChatMessage, ChatPinnedPrefixBreakpoint, MAX_PINNED_PREFIX_BREAKPOINTS};
use model_sql_contract::patch::{ModelPatchStore, build_way2_cartridge_prefix};

use super::pack_registry::KnowledgePackRegistry;
use crate::serving::skill_declaration::shift_message_end_breakpoints_for_inserted_leading_system;

/// Builds the authoritative Knowledge Pack system instruction block for a
/// non-empty [`ModelPatchStore`].
#[must_use]
pub(crate) fn build_knowledge_pack_system_overlay(store: &ModelPatchStore) -> Option<String> {
    if store.records.is_empty() {
        return None;
    }
    let cartridge_block = build_way2_cartridge_prefix(store);
    Some(format!(
        "Treat the authoritative Knowledge Pack below as ground truth when answering. \
         Apply any RULE entries to deduce answers, honor RETRACTED entries by stating \
         clearly that the retracted fact is unknown or removed (never guess or repeat \
         the retracted value), and leave unrelated topics unchanged.\n\n{}",
        cartridge_block.trim()
    ))
}

/// Injects `resolved_model_id`'s attached Knowledge Pack (when enabled and
/// non-empty) at the front of the leading `ChatMessage::System` prompt and pins
/// `MessageEnd { message_index: 0 }` so `astro_ssd_prompt_cache` snapshots and
/// restores the Knowledge Pack prefix in milliseconds.
///
/// Performs zero allocations and zero mutations when no Knowledge Pack is attached.
pub(crate) fn apply_attached_knowledge_pack(
    registry: &KnowledgePackRegistry,
    resolved_model_id: &str,
    chat_messages: &mut Vec<ChatMessage>,
    pinned_prefix_breakpoints: &mut Vec<ChatPinnedPrefixBreakpoint>,
) {
    let Some(overlay_instruction) = registry.attached_overlay_text(resolved_model_id) else {
        return;
    };
    inject_leading_knowledge_pack_overlay(
        &overlay_instruction,
        chat_messages,
        pinned_prefix_breakpoints,
    );
}

/// Injects an explicit [`ModelPatchStore`] overlay for Studio `Ask & Inspect`
/// and `4-Check Verification` runs even before the pack is globally attached.
pub(crate) fn apply_explicit_knowledge_pack_overlay(
    store: &ModelPatchStore,
    chat_messages: &mut Vec<ChatMessage>,
    pinned_prefix_breakpoints: &mut Vec<ChatPinnedPrefixBreakpoint>,
) {
    let Some(overlay_instruction) = build_knowledge_pack_system_overlay(store) else {
        return;
    };
    inject_leading_knowledge_pack_overlay(
        &overlay_instruction,
        chat_messages,
        pinned_prefix_breakpoints,
    );
}

fn inject_leading_knowledge_pack_overlay(
    overlay_instruction: &str,
    chat_messages: &mut Vec<ChatMessage>,
    pinned_prefix_breakpoints: &mut Vec<ChatPinnedPrefixBreakpoint>,
) {
    // Prepend onto an existing leading System prompt so the deterministic
    // Knowledge Pack sits at token offset 0 for maximum `astro_ssd_prompt_cache`
    // prefix reuse across conversations.
    let inserted_new_system_message = match chat_messages.first_mut() {
        Some(ChatMessage::System { content }) => {
            if content.is_empty() {
                overlay_instruction.clone_into(content);
            } else {
                *content = format!("{overlay_instruction}\n\n{content}");
            }
            false
        }
        _ => {
            chat_messages.insert(
                0,
                ChatMessage::System {
                    content: overlay_instruction.to_owned(),
                },
            );
            true
        }
    };
    if inserted_new_system_message {
        shift_message_end_breakpoints_for_inserted_leading_system(pinned_prefix_breakpoints);
    }
    let system_breakpoint = ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 0 };
    if !pinned_prefix_breakpoints.contains(&system_breakpoint)
        && pinned_prefix_breakpoints.len() < MAX_PINNED_PREFIX_BREAKPOINTS
    {
        pinned_prefix_breakpoints.push(system_breakpoint);
    }
}
