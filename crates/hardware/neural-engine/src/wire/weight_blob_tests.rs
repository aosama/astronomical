use super::{WeightBlobFile, pack_sub_byte_low_bits_first};

fn little_endian_u32(file_bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        file_bytes[offset..offset + 4]
            .try_into()
            .expect("four bytes"),
    )
}

fn little_endian_u64(file_bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        file_bytes[offset..offset + 8]
            .try_into()
            .expect("eight bytes"),
    )
}

#[test]
fn should_write_an_empty_version_two_header() {
    let file_bytes = WeightBlobFile::new().into_bytes();

    assert_eq!(file_bytes.len(), 64);
    assert_eq!(little_endian_u32(&file_bytes, 0), 0);
    assert_eq!(little_endian_u32(&file_bytes, 4), 2);
}

#[test]
fn should_describe_an_fp16_blob_with_a_sentinel_metadata_record() {
    let mut blob_file = WeightBlobFile::new();

    let metadata_offset = blob_file.append_fp16(&[0x3c00, 0xc100]);
    let file_bytes = blob_file.into_bytes();

    assert_eq!(metadata_offset, 64);
    assert_eq!(little_endian_u32(&file_bytes, 0), 1);
    assert_eq!(little_endian_u32(&file_bytes, 64), 0xDEAD_BEEF);
    assert_eq!(little_endian_u32(&file_bytes, 68), 1, "Float16 type code");
    assert_eq!(little_endian_u64(&file_bytes, 72), 4, "size in bytes");
    assert_eq!(little_endian_u64(&file_bytes, 80), 128, "data offset");
    assert_eq!(&file_bytes[128..132], &[0x00, 0x3c, 0x00, 0xc1]);
}

#[test]
fn should_start_every_blob_on_a_sixty_four_byte_boundary() {
    let mut blob_file = WeightBlobFile::new();

    let first_offset = blob_file.append_fp16(&[0; 3]);
    let second_offset = blob_file.append_uint4(&[1, 2, 3]);
    let file_bytes = blob_file.into_bytes();

    assert_eq!(first_offset, 64);
    assert_eq!(second_offset, 192);
    assert_eq!(file_bytes.len() % 64, 0);
    assert_eq!(little_endian_u32(&file_bytes, 0), 2);
}

#[test]
fn should_record_the_unused_high_nibble_of_an_odd_uint4_blob() {
    let mut blob_file = WeightBlobFile::new();

    blob_file.append_uint4(&[1, 2, 3]);
    let file_bytes = blob_file.into_bytes();

    assert_eq!(little_endian_u32(&file_bytes, 68), 11, "UInt4 type code");
    assert_eq!(little_endian_u64(&file_bytes, 72), 2, "size in bytes");
    assert_eq!(little_endian_u64(&file_bytes, 88), 4, "padding bits");
}

#[test]
fn should_record_no_padding_for_an_even_uint4_blob() {
    let mut blob_file = WeightBlobFile::new();

    blob_file.append_uint4(&[1, 2]);
    let file_bytes = blob_file.into_bytes();

    assert_eq!(little_endian_u64(&file_bytes, 88), 0);
}

#[test]
fn should_store_uint8_codes_one_per_byte() {
    let mut blob_file = WeightBlobFile::new();

    blob_file.append_uint8(&[7, 200, 255]);
    let file_bytes = blob_file.into_bytes();

    assert_eq!(little_endian_u32(&file_bytes, 68), 3, "UInt8 type code");
    assert_eq!(little_endian_u64(&file_bytes, 72), 3, "size in bytes");
    assert_eq!(&file_bytes[128..131], &[7, 200, 255]);
}

#[test]
fn should_store_int8_values_as_twos_complement_bytes_with_type_code_four() {
    let mut blob_file = WeightBlobFile::new();

    blob_file.append_int8(&[-128, -1, 0, 127]);
    let file_bytes = blob_file.into_bytes();

    assert_eq!(little_endian_u32(&file_bytes, 68), 4, "Int8 type code");
    assert_eq!(little_endian_u64(&file_bytes, 72), 4, "size in bytes");
    assert_eq!(&file_bytes[128..132], &[0x80, 0xff, 0x00, 0x7f]);
}

#[test]
fn should_pack_the_first_code_into_the_low_nibble() {
    assert_eq!(
        pack_sub_byte_low_bits_first(&[0x1, 0xf, 0x7], 4),
        vec![0xf1, 0x07]
    );
    assert_eq!(pack_sub_byte_low_bits_first(&[], 4), Vec::<u8>::new());
}

fn assert_blob_record(
    bytes: &[u8],
    offset: u64,
    expected_type_code: u32,
    expected_byte_len: u64,
    expected_padding_bits: u64,
    expected_payload: &[u8],
) {
    let base = offset as usize;
    assert_eq!(little_endian_u32(bytes, base + 4), expected_type_code);
    assert_eq!(little_endian_u64(bytes, base + 8), expected_byte_len);
    assert_eq!(little_endian_u64(bytes, base + 24), expected_padding_bits);
    assert_eq!(
        &bytes[base + 64..base + 64 + expected_payload.len()],
        expected_payload
    );
}

#[test]
fn should_store_uint1_uint2_and_uint3_blobs_with_exact_codes_and_padding() {
    let mut blob_file = WeightBlobFile::new();
    let offset_u1 = blob_file.append_uint1(&[1, 0, 1, 1, 0]);
    let offset_u2 = blob_file.append_uint2(&[1, 2, 3]);
    let offset_u3 = blob_file.append_uint3(&[5, 6, 7]);
    let bytes = blob_file.into_bytes();

    // UInt1 (code 9): 5 bits -> 1 byte (0b0000_1101), 3 padding bits.
    assert_blob_record(&bytes, offset_u1, 9, 1, 3, &[0b0000_1101]);
    // UInt2 (code 10): 6 bits -> 1 byte (1 | (2<<2) | (3<<4) = 0x39), 2 padding bits.
    assert_blob_record(&bytes, offset_u2, 10, 1, 2, &[0x39]);
    // UInt3 (code 12): 9 bits -> 2 bytes ([0xf5, 0x01]), 7 padding bits.
    assert_blob_record(&bytes, offset_u3, 12, 2, 7, &[0xf5, 0x01]);
}
