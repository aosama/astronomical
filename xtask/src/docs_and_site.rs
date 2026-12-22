//! Site pages and link checks, legal notices, shared palette, OpenCode plugin release,
//! and contract catalog tooling.

pub(crate) mod contract_catalog;
pub(crate) mod notices;
pub(crate) mod opencode_plugin_release;
pub(crate) mod shared_palette;
pub(crate) mod site_link_check;
pub(crate) mod site_pages;

#[cfg(test)]
mod contract_catalog_tests;
#[cfg(test)]
mod notices_tests;
#[cfg(test)]
mod opencode_plugin_release_tests;
#[cfg(test)]
mod shared_palette_tests;
#[cfg(test)]
mod site_link_check_tests;
