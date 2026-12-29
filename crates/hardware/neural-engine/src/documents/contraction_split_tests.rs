use super::contraction_part_width;

#[test]
fn should_select_full_rate_contraction_part_widths_and_reject_indivisible_shallow_or_empty_depths()
{
    for (contraction_depths, expected_part_width) in [
        (&[4096, 12288][..], Some(2048)),
        (&[2048, 6144][..], Some(2048)),
        (&[1024, 3584][..], Some(512)),
        (&[2048][..], Some(2048)),
        (&[2049][..], Some(683)),
        (&[64, 128][..], Some(64)),
        (&[1021][..], Some(1021)),
        (&[1021, 4096][..], None),
        (&[63][..], None),
        (&[4096, 0][..], None),
        (&[][..], None),
    ] {
        assert_eq!(
            contraction_part_width(contraction_depths),
            expected_part_width,
            "depths {contraction_depths:?}"
        );
    }
}
