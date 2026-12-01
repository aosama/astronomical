//! Picture files for the Inkling 2 engine journeys: a picture drawn for a
//! test, and a count of the pictures' rows an `astro_ssd_prompt_cache`
//! folder keeps.

/// How many pictures' rows the `astro_ssd_prompt_cache` under `root` keeps.
pub(super) fn kept_picture_files(root: &std::path::Path) -> usize {
    let mut kept_files = 0;
    let mut folders = vec![root.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder)
            .expect("the folder reads")
            .flatten()
        {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else if path
                .parent()
                .and_then(std::path::Path::file_name)
                .is_some_and(|folder_name| folder_name == "visual_embeddings")
            {
                kept_files += 1;
            }
        }
    }
    kept_files
}

pub(super) fn solid_png(width_pixels: u32, height_pixels: u32, colour: [u8; 3]) -> Vec<u8> {
    let mut encoded = Vec::new();
    image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
        width_pixels,
        height_pixels,
        image::Rgb(colour),
    ))
    .write_to(
        &mut std::io::Cursor::new(&mut encoded),
        image::ImageFormat::Png,
    )
    .expect("the picture encodes");
    encoded
}
