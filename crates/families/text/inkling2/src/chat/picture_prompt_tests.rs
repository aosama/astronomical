use crate::vision::vision_test_support::picture_of_regions;

use super::{PicturePromptRefusal, expanded};
use crate::chat::chat_format::IMAGE_PLACEHOLDER;

#[test]
fn should_repeat_each_placeholder_once_per_region_of_its_picture() {
    let rendered = format!("a{IMAGE_PLACEHOLDER}b{IMAGE_PLACEHOLDER}c");
    let expanded_prompt = expanded(&rendered, &[picture_of_regions(2), picture_of_regions(3)])
        .expect("the prompt expands");
    assert_eq!(
        expanded_prompt,
        format!(
            "a{}b{}c",
            IMAGE_PLACEHOLDER.repeat(2),
            IMAGE_PLACEHOLDER.repeat(3)
        )
    );
}

#[test]
fn should_expand_a_placeholder_at_either_end_of_the_prompt() {
    let rendered = format!("{IMAGE_PLACEHOLDER}{IMAGE_PLACEHOLDER}");
    let expanded_prompt = expanded(&rendered, &[picture_of_regions(1), picture_of_regions(1)])
        .expect("the prompt expands");
    assert_eq!(expanded_prompt, IMAGE_PLACEHOLDER.repeat(2));
}

#[test]
fn should_refuse_more_pictures_than_placeholders() {
    assert_eq!(
        expanded("no pictures here", &[picture_of_regions(1)]),
        Err(PicturePromptRefusal::PlaceholderCount {
            placeholder_count: 0,
            picture_count: 1
        })
    );
}

#[test]
fn should_refuse_more_placeholders_than_pictures() {
    let rendered = format!("{IMAGE_PLACEHOLDER}{IMAGE_PLACEHOLDER}");
    assert_eq!(
        expanded(&rendered, &[picture_of_regions(1)]),
        Err(PicturePromptRefusal::PlaceholderCount {
            placeholder_count: 2,
            picture_count: 1
        })
    );
}
