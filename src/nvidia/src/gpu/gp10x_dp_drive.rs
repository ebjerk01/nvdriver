//! Pascal (GP10x) DisplayPort drive settings from the board's own VBIOS DP table.
//!
//! `[S]` (580.178.04 `_nv026587rm` table path): stock keeps four parallel 64-entry `u32` LUTs
//! in the DP link object (`+0xf18`, `+0x1018`, `+0x1118`, `+0x1218`), indexed by
//! `PE + VS * 4 + PC * 0x10` (pre-emphasis, voltage swing and post-cursor 2 level, 0..=3 each;
//! the argument order is the one its caller `_nv000932rm` passes the sink's adjust request
//! in), and fills them at display init from the board VBIOS DP table. The values are board
//! data, not driver literals, so they are parsed from the card's ROM at runtime.
//!
//! `[G]` The DP table layout, as this parser reads it (checked against a GP106 board's ROM
//! through the drive levels below, `[R]`): BIT token `'d'` version 1 holds a 16-bit pointer
//! to the DP info table; the table header is `{version, header length, output entry length,
//! output count}` then, for versions `0x40..=0x42`, byte 4 = output record header length,
//! byte 5 = drive-settings group count, byte 6 = drive-settings entry length, byte 7 = entries
//! per group. Output entries are 16-bit pointers to output records (`type` u16, `mask` u16,
//! `flags` u8, ..., group u8 at `+0x11`).
//! The drive-settings block follows the output entries; each group lists the ten DP-legal
//! `(VS, PE)` pairs (`VS + PE <= 3`) in VS-major order, and an entry is
//! `{postcursor, drive current, pre-emphasis, TX power-up}` (versions `0x40`/`0x41`, groups of
//! forty: ten per postcursor level) or `{drive current, pre-emphasis, TX power-up}` (`0x42`,
//! no postcursor).
//!
//! The LUTs here are named by the table field they hold. On GP10x stock's programmer (SOR HAL
//! `_nv057145rm` / `_nv057143rm` / `_nv057174rm`) writes `+0x1118` to `0x61c118`, `+0x1018` to
//! `0x61c120` and `+0x1218` to `0x61c130` bits 11:8 `[S]`; `gp10x_sor_dp_link` writes
//! `drive_current`, `preemphasis` and `tx_pu` there, which a GP106 readback of the GOP's
//! trained levels matches for the first two (`[R]`).
//!
//! Every ROM access is bounds-checked; a short or inconsistent table is an error, never a panic.

use crate::gpu::rom_bit;
use crate::le::idx;

/// BIT token id of the DP info table pointer (`'d'`).
pub const BIT_TOKEN_DP: u8 = b'd';
/// Entries per LUT: [`lut_index`] for VS, PE, PC in `0..=3`.
pub const LUT_ENTRIES: usize = 64;
/// `(VS, PE)` pairs per postcursor level: the DP-legal combinations with `VS + PE <= 3`.
pub const PAIRS_PER_LEVEL: usize = 10;
/// Start of each voltage-swing run within a level (`VS` 0..=3 have 4, 3, 2, 1 pre-emphasis
/// levels).
const VS_RUN_START: [usize; 4] = [0, 4, 7, 9];

/// `[S]` The LUT index stock uses for `(VS, PE, PC)` (`_nv026587rm`): `PE + VS * 4 + PC * 0x10`.
pub const fn lut_index(vs: u8, pe: u8, pc: u8) -> usize {
    (pe as usize & 3) + (vs as usize & 3) * 4 + (pc as usize & 3) * 0x10
}

/// Why a DP table could not be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpTableError {
    /// The BIT directory could not be read.
    Bit,
    /// BIT token `'d'` is not version 1 or is shorter than 2 bytes.
    Token,
    /// The table version is not one this parser knows (`0x40..=0x42`).
    Version(u8),
    /// A pointer, length or count leaves the ROM, or a length is too small for its entry.
    Bounds,
}

fn rd8(rom: &[u8], off: usize) -> Result<u8, DpTableError> {
    rom.get(off).copied().ok_or(DpTableError::Bounds)
}

fn rd16(rom: &[u8], off: usize) -> Result<u16, DpTableError> {
    let end = off.checked_add(2).ok_or(DpTableError::Bounds)?;
    rom.get(off..end)
        .map(|b| idx::u16(b, 0))
        .ok_or(DpTableError::Bounds)
}

/// The DP info table header (versions `0x40..=0x42`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpInfoTable {
    /// ROM offset of the table.
    pub offset: usize,
    pub version: u8,
    pub header_len: u8,
    pub output_entry_len: u8,
    pub output_count: u8,
    /// Length of an output record's header; the group byte at `+0x11` exists when it is
    /// `>= 0x12` (versions `0x40`/`0x41`).
    pub output_header_len: u8,
    pub group_count: u8,
    pub cfg_entry_len: u8,
    pub entries_per_group: u8,
}

/// One output record of the DP info table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpOutput {
    /// ROM offset of the record.
    pub offset: usize,
    /// The record's type hash (`+0x00`).
    pub type_hash: u16,
    /// The record's mask hash (`+0x02`): output resource and link bits.
    pub mask_hash: u16,
    pub flags: u8,
    /// Drive-settings group of this output (`+0x11`), 0 when the record has none.
    pub group: u8,
}

impl DpOutput {
    /// A record serves an output whose type hash is equal and whose mask hash bits are
    /// all present in the record's mask.
    pub const fn matches(&self, type_hash: u16, mask_hash: u16) -> bool {
        self.type_hash == type_hash && self.mask_hash & mask_hash == mask_hash
    }
}

impl DpInfoTable {
    /// Finds and checks the DP info table through BIT token `'d'`. `Ok(None)` when the ROM has
    /// no such token or a null pointer (no DP outputs).
    pub fn find(rom: &[u8], bit_offset: u32) -> Result<Option<Self>, DpTableError> {
        let hdr = rom_bit::parse_bit_header(rom, bit_offset).map_err(|_| DpTableError::Bit)?;
        let mut i = 0usize;
        while i < usize::from(hdr.token_entries) {
            let tok =
                rom_bit::read_bit_token(rom, bit_offset, &hdr, i).map_err(|_| DpTableError::Bit)?;
            if tok.id == BIT_TOKEN_DP {
                if tok.data_version != 1 || tok.data_size < 2 {
                    return Err(DpTableError::Token);
                }
                let ptr = usize::from(rd16(rom, tok.data_ptr as usize)?);
                if ptr == 0 {
                    return Ok(None);
                }
                return Self::parse(rom, ptr).map(Some);
            }
            i += 1;
        }
        Ok(None)
    }

    /// Reads the table header at `offset` and checks that its output entries and drive-settings
    /// block lie inside the ROM.
    pub fn parse(rom: &[u8], offset: usize) -> Result<Self, DpTableError> {
        let version = rd8(rom, offset)?;
        if !(0x40..=0x42).contains(&version) {
            return Err(DpTableError::Version(version));
        }
        let t = Self {
            offset,
            version,
            header_len: rd8(rom, offset + 1)?,
            output_entry_len: rd8(rom, offset + 2)?,
            output_count: rd8(rom, offset + 3)?,
            output_header_len: rd8(rom, offset + 4)?,
            group_count: rd8(rom, offset + 5)?,
            cfg_entry_len: rd8(rom, offset + 6)?,
            entries_per_group: rd8(rom, offset + 7)?,
        };
        let min_cfg = if version == 0x42 { 3 } else { 4 };
        if t.header_len < 8 || t.output_entry_len < 2 || t.cfg_entry_len < min_cfg {
            return Err(DpTableError::Bounds);
        }
        let end = t
            .cfg_offset()
            .checked_add(t.cfg_count() * usize::from(t.cfg_entry_len))
            .ok_or(DpTableError::Bounds)?;
        if end > rom.len() {
            return Err(DpTableError::Bounds);
        }
        Ok(t)
    }

    /// ROM offset of the first drive-settings entry: after the header and the output entries.
    pub const fn cfg_offset(&self) -> usize {
        self.offset
            + self.header_len as usize
            + self.output_entry_len as usize * self.output_count as usize
    }

    /// Number of drive-settings entries (`groups * entries per group`).
    pub const fn cfg_count(&self) -> usize {
        self.group_count as usize * self.entries_per_group as usize
    }

    /// Whether entries carry a postcursor level (versions `0x40`/`0x41`).
    pub const fn has_postcursor(&self) -> bool {
        self.version < 0x42
    }

    /// Output record `i`; `Ok(None)` for an unused (null) entry.
    pub fn output(&self, rom: &[u8], i: usize) -> Result<Option<DpOutput>, DpTableError> {
        if i >= usize::from(self.output_count) {
            return Err(DpTableError::Bounds);
        }
        let ptr = usize::from(rd16(
            rom,
            self.offset + usize::from(self.header_len) + i * usize::from(self.output_entry_len),
        )?);
        if ptr == 0 {
            return Ok(None);
        }
        let has_group = self.version == 0x42 || self.output_header_len >= 0x12;
        Ok(Some(DpOutput {
            offset: ptr,
            type_hash: rd16(rom, ptr)?,
            mask_hash: rd16(rom, ptr + 2)?,
            flags: rd8(rom, ptr + 4)?,
            group: if has_group { rd8(rom, ptr + 0x11)? } else { 0 },
        }))
    }

    /// The first output record matching `(type_hash, mask_hash)` (see [`DpOutput::matches`]).
    pub fn find_output(
        &self,
        rom: &[u8],
        type_hash: u16,
        mask_hash: u16,
    ) -> Result<Option<DpOutput>, DpTableError> {
        let mut i = 0usize;
        while i < usize::from(self.output_count) {
            if let Some(o) = self.output(rom, i)? {
                if o.matches(type_hash, mask_hash) {
                    return Ok(Some(o));
                }
            }
            i += 1;
        }
        Ok(None)
    }

    /// Fills the four LUTs for `out` from its drive-settings group.
    pub fn drive_luts(&self, rom: &[u8], out: &DpOutput) -> Result<DpDriveLuts, DpTableError> {
        let mut luts = DpDriveLuts::EMPTY;
        self.drive_luts_into(rom, out, &mut luts)?;
        Ok(luts)
    }

    /// [`Self::drive_luts`] into caller storage (the kernel object keeps the LUTs in a static, as
    /// moving the 1 KiB struct by value emits `memcpy`). Clears `luts.valid` first; entries the
    /// table does not provide keep their old values but are not marked valid. On `Err` the LUTs
    /// are partially filled and must not be used.
    pub fn drive_luts_into(
        &self,
        rom: &[u8],
        out: &DpOutput,
        luts: &mut DpDriveLuts,
    ) -> Result<(), DpTableError> {
        luts.valid = 0;
        let levels = if self.has_postcursor() { 4 } else { 1 };
        let group_span = PAIRS_PER_LEVEL * levels;
        let base_entry = usize::from(out.group) * group_span;
        if base_entry + group_span > self.cfg_count() {
            return Err(DpTableError::Bounds);
        }
        let len = usize::from(self.cfg_entry_len);
        let mut pc = 0u8;
        while usize::from(pc) < levels {
            let mut vs = 0u8;
            while vs < 4 {
                let mut pe = 0u8;
                while vs + pe <= 3 {
                    let n = base_entry
                        + usize::from(pc) * PAIRS_PER_LEVEL
                        + VS_RUN_START[usize::from(vs)]
                        + usize::from(pe);
                    let e = self.cfg_offset() + n * len;
                    let (pcv, dc, pev, pu) = if self.has_postcursor() {
                        (
                            rd8(rom, e)?,
                            rd8(rom, e + 1)?,
                            rd8(rom, e + 2)?,
                            rd8(rom, e + 3)?,
                        )
                    } else {
                        (0, rd8(rom, e)?, rd8(rom, e + 1)?, rd8(rom, e + 2)?)
                    };
                    let i = lut_index(vs, pe, pc);
                    luts.drive_current[i] = u32::from(dc);
                    luts.preemphasis[i] = u32::from(pev);
                    luts.tx_pu[i] = u32::from(pu);
                    luts.postcursor[i] = u32::from(pcv);
                    luts.valid |= 1u64 << i;
                    pe += 1;
                }
                vs += 1;
            }
            pc += 1;
        }
        Ok(())
    }
}

/// Pad drive values for one DP output, indexed by [`lut_index`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpDriveLuts {
    pub drive_current: [u32; LUT_ENTRIES],
    pub preemphasis: [u32; LUT_ENTRIES],
    pub tx_pu: [u32; LUT_ENTRIES],
    pub postcursor: [u32; LUT_ENTRIES],
    /// Bit `i` set when entry `i` was filled from the table.
    pub valid: u64,
}

impl Default for DpDriveLuts {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// The four values for one `(VS, PE, PC)` setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriveValues {
    pub drive_current: u32,
    pub preemphasis: u32,
    pub tx_pu: u32,
    pub postcursor: u32,
}

impl DpDriveLuts {
    /// No entries; a `const` so a `static` can hold it without runtime zeroing.
    pub const EMPTY: Self = Self {
        drive_current: [0; LUT_ENTRIES],
        preemphasis: [0; LUT_ENTRIES],
        tx_pu: [0; LUT_ENTRIES],
        postcursor: [0; LUT_ENTRIES],
        valid: 0,
    };

    /// The values for `(vs, pe, pc)`, `None` for a level above 3, a DP-illegal `VS + PE > 3`, or
    /// an entry the table did not provide (a postcursor level of a version `0x42` table).
    pub fn lookup(&self, vs: u8, pe: u8, pc: u8) -> Option<DriveValues> {
        if vs > 3 || pe > 3 || pc > 3 || vs + pe > 3 {
            return None;
        }
        let i = lut_index(vs, pe, pc);
        if self.valid & (1u64 << i) == 0 {
            return None;
        }
        Some(DriveValues {
            drive_current: self.drive_current[i],
            preemphasis: self.preemphasis[i],
            tx_pu: self.tx_pu[i],
            postcursor: self.postcursor[i],
        })
    }
}

#[cfg(test)]
#[path = "gp10x_dp_drive_tests.rs"]
mod tests;
