//! Golden text for `/proc/driver/nvidia-uvm` against stock 580's format strings
//! (`uvm_gpu.c` `gpu_info_print_common`, `init_parent_procfs_dir`, `init_procfs_dirs`).
extern crate std;

use super::procfs::*;
use std::format;
use std::string::String;
use std::vec;

const UUID: [u8; 16] = [
    0x6f, 0x0b, 0xb2, 0xa8, 0x1c, 0x3d, 0x4e, 0x5f, 0x80, 0x91, 0xa2, 0xb3, 0xc4, 0xd5, 0xe6, 0xf7,
];
const UUID_TEXT: &str = "6f0bb2a8-1c3d-4e5f-8091-a2b3c4d5e6f7";

fn info_text(info: &GpuInfo) -> String {
    let mut out = [0u8; INFO_TEXT_MAX];
    let n = format_gpu_info(info, &mut out);
    String::from_utf8(out[..n].to_vec()).unwrap()
}

fn c_str(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).expect("NUL-terminated");
    core::str::from_utf8(&bytes[..end]).unwrap()
}

/// `uvm_gpu_id_from_sub_processor_index(slot, 0)`: CPU is 0, parent slot `i` starts at
/// `1 + 8 * i`.
#[test]
fn gpu_id_value_follows_sub_processor_layout() {
    assert_eq!(gpu_id_value(0), 1);
    assert_eq!(gpu_id_value(1), 9);
    assert_eq!(gpu_id_value(31), 249);
}

/// The lines stock prints without `uvm_enable_debug_procfs`, minus `ecc`, with a GPU that
/// has no NUMA affinity (`dev_to_node` -1).
#[test]
fn info_matches_stock_format_without_numa_node() {
    let text = info_text(&GpuInfo {
        id_value: 1,
        uuid: UUID,
        retained_count: 1,
        closest_cpu_numa_node: -1,
    });
    let expected = format!(
        "GPU ID 1: GPU-{UUID_TEXT} GI-{UUID_TEXT}\n\
         retained_count                         1\n\
         nvlink status and recovery             disabled\n\
         closest_cpu_numa_node                  n/a\n"
    );
    assert_eq!(text, expected);
}

#[test]
fn info_matches_stock_format_with_numa_node() {
    let text = info_text(&GpuInfo {
        id_value: 9,
        uuid: UUID,
        retained_count: 12,
        closest_cpu_numa_node: 1,
    });
    let expected = format!(
        "GPU ID 9: GPU-{UUID_TEXT} GI-{UUID_TEXT}\n\
         retained_count                         12\n\
         nvlink status and recovery             disabled\n\
         closest_cpu_numa_node                  1\n"
    );
    assert_eq!(text, expected);
}

/// Every value column starts at column 39, as in stock's format strings.
#[test]
fn info_value_column_is_39() {
    let text = info_text(&GpuInfo {
        id_value: 1,
        uuid: UUID,
        retained_count: 3,
        closest_cpu_numa_node: 0,
    });
    for line in text.lines().skip(1) {
        let value = line.rfind(' ').unwrap() + 1;
        assert_eq!(value, 39, "{line:?}");
    }
}

/// The widest output fits `INFO_TEXT_MAX`, and a short buffer truncates without panicking.
#[test]
fn info_fits_buffer_and_truncates() {
    let widest = GpuInfo {
        id_value: u32::MAX,
        uuid: [0xff; 16],
        retained_count: u64::MAX,
        closest_cpu_numa_node: i32::MIN,
    };
    let text = info_text(&widest);
    assert!(text.ends_with("closest_cpu_numa_node                  -2147483648\n"));
    assert!(text.contains("retained_count                         18446744073709551615\n"));
    assert!(text.len() < INFO_TEXT_MAX);
    let full = text.as_bytes();
    for cap in 0..full.len() {
        let mut short = vec![0u8; cap];
        let n = format_gpu_info(&widest, &mut short);
        assert_eq!(n, cap);
        assert_eq!(&short[..], &full[..cap]);
    }
}

/// `init_parent_procfs_dir` and `init_procfs_dirs`: `gpus/GPU-<uuid>/0`, with the symlinks
/// `gpus/<id>` and `gpus/GI-<uuid>` to `GPU-<uuid>/0`.
#[test]
fn entry_names_match_stock() {
    let mut names = EntryNames::EMPTY;
    names.write(0, &UUID);
    assert_eq!(c_str(&names.parent_dir), format!("GPU-{UUID_TEXT}"));
    assert_eq!(c_str(&names.gpu_dir), "0");
    assert_eq!(c_str(&names.id_link), "1");
    assert_eq!(c_str(&names.instance_link), format!("GI-{UUID_TEXT}"));
    assert_eq!(c_str(&names.link_target), format!("GPU-{UUID_TEXT}/0"));
    names.write(31, &[0xab; 16]);
    assert_eq!(c_str(&names.id_link), "249");
    assert_eq!(
        c_str(&names.link_target),
        "GPU-abababab-abab-abab-abab-abababababab/0"
    );
    // The buffer is reused: a shorter name keeps no bytes of the longer one before it.
    names.parent_dir.fill(b'x');
    names.write(0, &UUID);
    assert_eq!(c_str(&names.id_link), "1");
    assert!(names.id_link[1..].iter().all(|&b| b == 0));
    assert!(names.parent_dir[40..].iter().all(|&b| b == 0));
}

const UUID_B: [u8; 16] = [0x11; 16];
const UUID_C: [u8; 16] = [0x22; 16];

fn first(table: &mut GpuTable, uuid: &[u8; 16]) -> (u8, u64) {
    match table.retain(uuid, 0) {
        Some(Retained::First { slot, token }) => {
            table.set_published(slot);
            (slot, token)
        }
        other => panic!("expected a first retain, got {other:?}"),
    }
}

#[test]
fn first_two_retained_gpus_get_ids_one_and_nine_independent_of_minor() {
    let mut table = GpuTable::new();
    let mut names = EntryNames::EMPTY;
    for (uuid, expected_slot, expected_id) in [(&UUID, 0, "1"), (&UUID_B, 1, "9")] {
        let (slot, _) = first(&mut table, uuid);
        assert_eq!(slot, expected_slot);
        names.write(slot, uuid);
        assert_eq!(c_str(&names.id_link), expected_id);
    }
}

/// `find_unused_gpu_id` takes the lowest free parent slot; the slot is freed with the last
/// release and reused.
#[test]
fn table_assigns_lowest_free_slot_and_counts_retains() {
    let mut table = GpuTable::new();
    let (slot, a) = first(&mut table, &UUID);
    assert_eq!(slot, 0);
    assert_eq!(
        table.retain(&UUID, 0),
        Some(Retained::Again {
            slot: 0,
            count: 2,
            token: a,
            published: true
        })
    );
    let (slot, b) = first(&mut table, &UUID_B);
    assert_eq!(slot, 1);
    assert_eq!(first(&mut table, &UUID_C).0, 2);
    assert_eq!(
        table.release(a),
        Some(Released::Still {
            slot: 0,
            count: 1,
            published: true
        })
    );
    assert_eq!(
        table.release(a),
        Some(Released::Last {
            slot: 0,
            published: true
        })
    );
    assert_eq!(table.release(a), None);
    assert_eq!(
        table.release(b),
        Some(Released::Last {
            slot: 1,
            published: true
        })
    );
    let (slot, d) = first(&mut table, &[0x33; 16]);
    assert_eq!(slot, 0);
    assert_eq!(first(&mut table, &UUID).0, 1);
    assert_eq!(
        table.release(d),
        Some(Released::Last {
            slot: 0,
            published: true
        })
    );
    assert_eq!(table.release(0), None);
    assert_eq!(table.release(999), None);
}

#[test]
fn table_full_refuses_a_new_gpu() {
    let mut table = GpuTable::new();
    for i in 0..MAX_PARENT_GPUS as u8 {
        assert_eq!(first(&mut table, &[i + 1; 16]).0, i);
    }
    assert_eq!(table.retain(&[0xee; 16], 0), None);
    assert!(matches!(
        table.retain(&[6; 16], 0),
        Some(Retained::Again {
            slot: 5,
            count: 2,
            published: true,
            ..
        })
    ));
}

/// A replacement GPU that takes over a minor has another UUID. It gets its own slot and
/// count and the old GPU's entry keeps its count, whichever order they release in.
#[test]
fn replacement_gpu_does_not_inherit_the_old_entry_or_count() {
    let mut table = GpuTable::new();
    let (old_slot, old) = first(&mut table, &UUID);
    let (new_slot, new) = first(&mut table, &UUID_B);
    assert_ne!((old_slot, old), (new_slot, new));
    // A second VA space retains the replacement: its count is its own.
    assert_eq!(
        table.retain(&UUID_B, 0),
        Some(Retained::Again {
            slot: new_slot,
            count: 2,
            token: new,
            published: true
        })
    );
    // A release that arrives late for the old registration leaves the new entry alone.
    assert_eq!(
        table.release(old),
        Some(Released::Last {
            slot: old_slot,
            published: true
        })
    );
    assert_eq!(table.release(old), None);
    assert_eq!(
        table.release(new),
        Some(Released::Still {
            slot: new_slot,
            count: 1,
            published: true
        })
    );
    assert_eq!(
        table.release(new),
        Some(Released::Last {
            slot: new_slot,
            published: true
        })
    );
}

/// A GPU that comes back on another minor while a VA space still retains it joins its
/// publication: one slot, one count, no second set of UUID-derived names.
#[test]
fn returning_uuid_joins_the_existing_publication() {
    let mut table = GpuTable::new();
    let (slot, token) = first(&mut table, &UUID);
    assert_eq!(
        table.retain(&UUID, 0),
        Some(Retained::Again {
            slot,
            count: 2,
            token,
            published: true
        })
    );
    assert_eq!(
        table.release(token),
        Some(Released::Still {
            slot,
            count: 1,
            published: true
        })
    );
    assert_eq!(
        table.release(token),
        Some(Released::Last {
            slot,
            published: true
        })
    );
}

/// A freed slot's next registration gets a new token, so a stale release of the previous
/// registration cannot touch it.
#[test]
fn a_reused_slot_gets_a_new_token() {
    let mut table = GpuTable::new();
    let (slot, old) = first(&mut table, &UUID);
    assert_eq!(
        table.release(old),
        Some(Released::Last {
            slot,
            published: true
        })
    );
    let (again, new) = first(&mut table, &UUID);
    assert_eq!(again, slot);
    assert_ne!(old, new);
    assert_eq!(table.release(old), None);
    assert_eq!(
        table.release(new),
        Some(Released::Last {
            slot,
            published: true
        })
    );
}

/// A GPU whose entries were skipped (a foreign tree owns the path) or failed holds its slot
/// and count but no entries: it is offered for publication, not removed or updated, and is
/// not published until its entries exist.
#[test]
fn unpublish_all_makes_every_retained_gpu_pending_again() {
    let mut table = GpuTable::new();
    let (a, ta) = first(&mut table, &UUID);
    let (b, tb) = first(&mut table, &UUID_B);
    table.set_published(a);
    table.set_published(b);
    assert_eq!(table.pending(0), None);
    table.unpublish_all();
    let pending = |from| table.pending(from).map(|p| p.slot);
    assert_eq!(pending(0), Some(a));
    assert_eq!(pending(a + 1), Some(b));
    // The count survives, and a later release is not a release of entries.
    assert_eq!(
        table.release(tb),
        Some(Released::Last {
            slot: b,
            published: false
        })
    );
    assert_eq!(
        table.retain(&UUID, 7),
        Some(Retained::Again {
            slot: a,
            count: 2,
            token: ta,
            published: false
        })
    );
    // Entries made again after the stock module is gone.
    table.set_published(a);
    assert_eq!(table.pending(0), None);
}

#[test]
fn unpublished_retains_are_pending_until_published() {
    let mut table = GpuTable::new();
    let Some(Retained::First { slot: a, token: ta }) = table.retain(&UUID, 7) else {
        panic!("first retain");
    };
    let (b, tb) = first(&mut table, &UUID_B);
    assert_eq!(
        table.pending(0),
        Some(Pending {
            slot: a,
            uuid: UUID,
            gpu_id: 7,
            count: 1
        })
    );
    // Another VA space retains the pending GPU: its count rises but nothing is published.
    assert_eq!(
        table.retain(&UUID, 7),
        Some(Retained::Again {
            slot: a,
            count: 2,
            token: ta,
            published: false
        })
    );
    assert_eq!(table.pending(0).map(|p| (p.slot, p.count)), Some((a, 2)));
    // Publishing it leaves nothing pending; the published GPU `b` was never listed.
    assert_eq!(table.pending(a + 1), None);
    table.set_published(a);
    assert_eq!(table.pending(0), None);
    assert_eq!(
        table.release(ta),
        Some(Released::Still {
            slot: a,
            count: 1,
            published: true
        })
    );
    assert_eq!(
        table.release(tb),
        Some(Released::Last {
            slot: b,
            published: true
        })
    );
}

/// Releasing a retain that never had entries reports it, so no entry is removed (and the
/// live-entry count of the C side is not decremented) for it.
#[test]
fn releasing_an_unpublished_gpu_reports_no_entries() {
    let mut table = GpuTable::new();
    let Some(Retained::First { slot, token }) = table.retain(&UUID, 0) else {
        panic!("first retain");
    };
    assert!(matches!(
        table.retain(&UUID, 0),
        Some(Retained::Again { .. })
    ));
    assert_eq!(
        table.release(token),
        Some(Released::Still {
            slot,
            count: 1,
            published: false
        })
    );
    assert_eq!(
        table.release(token),
        Some(Released::Last {
            slot,
            published: false
        })
    );
    assert_eq!(table.pending(0), None);
}

/// `pending` walks the slots in order from `from`, so a failed publication is tried once per
/// pass.
#[test]
fn pending_lists_unpublished_gpus_in_slot_order() {
    let mut table = GpuTable::new();
    for uuid in [&UUID, &UUID_B, &UUID_C] {
        assert!(matches!(
            table.retain(uuid, 0),
            Some(Retained::First { .. })
        ));
    }
    table.set_published(1);
    assert_eq!(table.pending(0).map(|p| p.slot), Some(0));
    assert_eq!(table.pending(1).map(|p| p.slot), Some(2));
    assert_eq!(table.pending(3), None);
    assert_eq!(table.pending(u8::MAX), None);
}
