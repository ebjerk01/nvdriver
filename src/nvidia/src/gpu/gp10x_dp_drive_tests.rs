//! Synthetic DP tables only: no VBIOS bytes. Every value below is made up for the test.
use super::*;

const BIT_AT: usize = 0x10;
const TOKEN_PTR_AT: usize = 0x40;
const TABLE_AT: usize = 0x80;

/// A ROM with a BIT directory holding one `'d'` token (`version`, `size`) whose data is a
/// 16-bit pointer to `table`.
fn rom_with_token(rom: &mut [u8], tok_version: u8, tok_size: u16, table: u16) {
    let hdr = [0xff, 0xb8, b'B', b'I', b'T', 0, 0, 0, 12, 6, 2, 0];
    let mut i = 0;
    while i < hdr.len() {
        rom[BIT_AT + i] = hdr[i];
        i += 1;
    }
    // Token 0: an unrelated 'B' token; token 1: 'd'.
    let t0 = BIT_AT + 12;
    rom[t0] = b'B';
    let t1 = t0 + 6;
    rom[t1] = BIT_TOKEN_DP;
    rom[t1 + 1] = tok_version;
    idx::put_u16(rom, t1 + 2, tok_size);
    idx::put_u16(rom, t1 + 4, TOKEN_PTR_AT as u16);
    idx::put_u16(rom, TOKEN_PTR_AT, table);
}

/// A version 0x42 table: two output records (groups 0 and 1), two groups of ten 3-byte entries
/// where entry `n` is `{dc 0x10 + n, pe 0x40 + n, pu 0x80 + n}`.
fn v42_rom() -> [u8; 0x200] {
    let mut rom = [0u8; 0x200];
    rom_with_token(&mut rom, 1, 2, TABLE_AT as u16);
    let t = TABLE_AT;
    // version, header len 8, output entry len 2, 2 outputs, record hdr 0x13, 2 groups,
    // entry len 3, 10 per group.
    let h = [0x42, 8, 2, 2, 0x13, 2, 3, 10];
    let mut i = 0;
    while i < h.len() {
        rom[t + i] = h[i];
        i += 1;
    }
    idx::put_u16(&mut rom, t + 8, 0x140);
    idx::put_u16(&mut rom, t + 10, 0x160);
    // Record 0: type 6, mask 0x0f41, group 0. Record 1: type 6, mask 0x0f44, group 1.
    idx::put_u16(&mut rom, 0x140, 0x0006);
    idx::put_u16(&mut rom, 0x142, 0x0f41);
    rom[0x144] = 0x02;
    rom[0x140 + 0x11] = 0;
    idx::put_u16(&mut rom, 0x160, 0x0006);
    idx::put_u16(&mut rom, 0x162, 0x0f44);
    rom[0x160 + 0x11] = 1;
    let cfg = t + 8 + 2 * 2;
    let mut n = 0;
    while n < 20 {
        rom[cfg + n * 3] = 0x10 + n as u8;
        rom[cfg + n * 3 + 1] = 0x40 + n as u8;
        rom[cfg + n * 3 + 2] = 0x80 + n as u8;
        n += 1;
    }
    rom
}

#[test]
fn drive_luts_into_matches_drive_luts_and_drops_stale_valid_bits() {
    let rom = v42_rom();
    let t = DpInfoTable::find(&rom, BIT_AT as u32).unwrap().unwrap();
    let out = t.find_output(&rom, 6, 0x0044).unwrap().unwrap();
    let mut luts = DpDriveLuts::EMPTY;
    luts.valid = u64::MAX;
    t.drive_luts_into(&rom, &out, &mut luts).unwrap();
    assert_eq!(luts, t.drive_luts(&rom, &out).unwrap());
    assert_eq!(luts.valid.count_ones(), 10);
    assert_eq!(
        luts.lookup(0, 0, 1),
        None,
        "a stale bit no longer marks entry 16 valid"
    );
}

#[test]
fn lut_index_is_stocks_pe_plus_vs_times_4_plus_pc_times_16() {
    assert_eq!(lut_index(0, 0, 0), 0);
    assert_eq!(lut_index(0, 3, 0), 3);
    assert_eq!(lut_index(1, 0, 0), 4);
    assert_eq!(lut_index(0, 0, 1), 0x10);
    assert_eq!(lut_index(2, 1, 0), 9);
    assert_eq!(lut_index(3, 3, 3), 3 + 12 + 0x30);
}

#[test]
fn v42_table_fills_the_ten_legal_pairs_of_the_outputs_group() {
    let rom = v42_rom();
    let t = DpInfoTable::find(&rom, BIT_AT as u32).unwrap().unwrap();
    assert_eq!((t.version, t.output_count, t.cfg_count()), (0x42, 2, 20));
    assert!(!t.has_postcursor());
    let out = t.find_output(&rom, 6, 0x0044).unwrap().unwrap();
    assert_eq!((out.mask_hash, out.group), (0x0f44, 1));
    let luts = t.drive_luts(&rom, &out).unwrap();
    assert_eq!(luts.valid.count_ones(), 10);
    // Group 1 starts at entry 10; (VS 1, PE 2) is entry 10 + 4 + 2.
    let v = luts.lookup(1, 2, 0).unwrap();
    assert_eq!(
        (v.drive_current, v.preemphasis, v.tx_pu, v.postcursor),
        (0x10 + 16, 0x40 + 16, 0x80 + 16, 0)
    );
    // (VS 3, PE 0) is the last pair of the group.
    assert_eq!(luts.lookup(3, 0, 0).unwrap().drive_current, 0x10 + 19);
    assert_eq!(luts.lookup(0, 0, 0).unwrap().drive_current, 0x10 + 10);
    // DP-illegal and absent settings.
    assert_eq!(luts.lookup(2, 2, 0), None);
    assert_eq!(
        luts.lookup(0, 0, 1),
        None,
        "no postcursor levels in a 0x42 table"
    );
    assert_eq!(luts.lookup(4, 0, 0), None);
    // Group 0 output.
    let o0 = t.find_output(&rom, 6, 0x0041).unwrap().unwrap();
    assert_eq!(
        t.drive_luts(&rom, &o0)
            .unwrap()
            .lookup(0, 3, 0)
            .unwrap()
            .preemphasis,
        0x40 + 3
    );
}

#[test]
fn v41_table_reads_the_postcursor_levels() {
    let mut rom = [0u8; 0x200];
    rom_with_token(&mut rom, 1, 2, TABLE_AT as u16);
    let t = TABLE_AT;
    // One output, record header 0x12 (has the group byte), 1 group of 40 4-byte entries.
    let h = [0x41, 8, 2, 1, 0x12, 1, 4, 40];
    let mut i = 0;
    while i < h.len() {
        rom[t + i] = h[i];
        i += 1;
    }
    idx::put_u16(&mut rom, t + 8, 0x1e0);
    idx::put_u16(&mut rom, 0x1e0, 0x0006);
    idx::put_u16(&mut rom, 0x1e2, 0x0f42);
    let cfg = t + 8 + 2;
    let mut n = 0;
    while n < 40 {
        rom[cfg + n * 4] = (n / 10) as u8; // postcursor level
        rom[cfg + n * 4 + 1] = n as u8;
        n += 1;
    }
    let tbl = DpInfoTable::find(&rom, BIT_AT as u32).unwrap().unwrap();
    assert!(tbl.has_postcursor());
    let out = tbl.output(&rom, 0).unwrap().unwrap();
    let luts = tbl.drive_luts(&rom, &out).unwrap();
    assert_eq!(luts.valid.count_ones(), 40);
    let v = luts.lookup(0, 1, 2).unwrap();
    assert_eq!((v.drive_current, v.postcursor), (21, 2));
    assert_eq!(luts.lookup(2, 1, 3).unwrap().drive_current, 30 + 7 + 1);
}

#[test]
fn missing_or_null_dp_table_is_none() {
    let mut rom = [0u8; 0x100];
    rom_with_token(&mut rom, 1, 2, 0);
    assert_eq!(DpInfoTable::find(&rom, BIT_AT as u32), Ok(None));
    rom[BIT_AT + 18] = b'x';
    assert_eq!(DpInfoTable::find(&rom, BIT_AT as u32), Ok(None));
}

#[test]
fn malformed_tables_are_errors_not_panics() {
    let rom = v42_rom();
    // Truncated before the drive-settings block ends.
    assert_eq!(
        DpInfoTable::find(&rom[..TABLE_AT + 20], BIT_AT as u32),
        Err(DpTableError::Bounds)
    );
    let mut bad = rom;
    bad[TABLE_AT] = 0x30;
    assert_eq!(
        DpInfoTable::find(&bad, BIT_AT as u32),
        Err(DpTableError::Version(0x30))
    );
    let mut bad = rom;
    bad[BIT_AT + 12 + 6 + 1] = 2;
    assert_eq!(
        DpInfoTable::find(&bad, BIT_AT as u32),
        Err(DpTableError::Token)
    );
    // A group past the drive-settings block.
    let t = DpInfoTable::find(&rom, BIT_AT as u32).unwrap().unwrap();
    let mut o = t.output(&rom, 1).unwrap().unwrap();
    o.group = 2;
    assert_eq!(t.drive_luts(&rom, &o), Err(DpTableError::Bounds));
    // Output index out of range; output pointer past the ROM.
    assert_eq!(t.output(&rom, 2), Err(DpTableError::Bounds));
    let mut bad = rom;
    idx::put_u16(&mut bad, TABLE_AT + 8, 0x1ff);
    assert_eq!(t.output(&bad, 0), Err(DpTableError::Bounds));
    assert_eq!(DpInfoTable::find(&[0u8; 4], 0), Err(DpTableError::Bit));
}
