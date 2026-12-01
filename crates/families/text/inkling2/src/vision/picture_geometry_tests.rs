use super::SubPatchGrid;

#[test]
fn should_list_sub_patches_region_by_region_in_raster_order() {
    // Two regions side by side, two sub-patches a side: the first region's
    // four sub-patches, then the second's.
    let grid = SubPatchGrid::of(1, 2, 2);
    assert_eq!(grid.rows, vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
    assert_eq!(grid.columns, vec![0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 3.0]);
    assert_eq!((grid.row_count, grid.column_count), (2, 4));
    assert_eq!(grid.sub_patch_count(), 8);
}

#[test]
fn should_list_one_sub_patch_per_region_when_regions_are_not_split() {
    let grid = SubPatchGrid::of(2, 1, 1);
    assert_eq!(grid.rows, vec![0.0, 1.0]);
    assert_eq!(grid.columns, vec![0.0, 0.0]);
}
