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

#[test]
fn first_two_retained_gpus_get_ids_one_and_nine_independent_of_minor() {
    let mut table = GpuTable::new();
    let mut names = EntryNames::EMPTY;
    for (minor, expected_slot, expected_id) in [(3, 0, "1"), (0, 1, "9")] {
        let Some(Retained::First { slot }) = table.retain(minor) else {
            panic!("expected first retain of minor {minor}");
        };
        assert_eq!(slot, expected_slot);
        names.write(slot, &UUID);
        assert_eq!(c_str(&names.id_link), expected_id);
    }
}

/// `find_unused_gpu_id` takes the lowest free parent slot; the slot is freed with the last
/// release and reused.
#[test]
fn table_assigns_lowest_free_slot_and_counts_retains() {
    let mut table = GpuTable::new();
    assert_eq!(table.retain(3), Some(Retained::First { slot: 0 }));
    assert_eq!(table.retain(3), Some(Retained::Again { slot: 0, count: 2 }));
    assert_eq!(table.retain(0), Some(Retained::First { slot: 1 }));
    assert_eq!(table.retain(8), Some(Retained::First { slot: 2 }));
    assert_eq!(
        table.release(3),
        Some(Released::Still { slot: 0, count: 1 })
    );
    assert_eq!(table.release(3), Some(Released::Last { slot: 0 }));
    assert_eq!(table.release(3), None);
    assert_eq!(table.release(0), Some(Released::Last { slot: 1 }));
    assert_eq!(table.retain(7), Some(Retained::First { slot: 0 }));
    assert_eq!(table.retain(0), Some(Retained::First { slot: 1 }));
    assert_eq!(table.release(0), Some(Released::Last { slot: 1 }));
    assert_eq!(table.release(7), Some(Released::Last { slot: 0 }));
    assert_eq!(table.release(9), None);
}

#[test]
fn table_full_refuses_a_new_gpu() {
    let mut table = GpuTable::new();
    for minor in 0..MAX_PARENT_GPUS as u8 {
        assert_eq!(table.retain(minor), Some(Retained::First { slot: minor }));
    }
    assert_eq!(table.retain(200), None);
    assert_eq!(table.retain(5), Some(Retained::Again { slot: 5, count: 2 }));
}
