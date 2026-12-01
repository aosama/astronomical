use super::image_token_runs;

const IMAGE: u32 = 9;

#[test]
fn should_find_every_run_of_image_tokens() {
    assert_eq!(
        image_token_runs(&[1, IMAGE, IMAGE, 2, IMAGE, 3], IMAGE),
        vec![(1, 3), (4, 5)]
    );
}

#[test]
fn should_close_a_run_that_reaches_the_chunks_end() {
    assert_eq!(image_token_runs(&[1, IMAGE, IMAGE], IMAGE), vec![(1, 3)]);
    assert_eq!(image_token_runs(&[IMAGE], IMAGE), vec![(0, 1)]);
}

#[test]
fn should_find_no_run_in_a_chunk_without_image_tokens() {
    assert!(image_token_runs(&[1, 2, 3], IMAGE).is_empty());
    assert!(image_token_runs(&[], IMAGE).is_empty());
}
