//! Global UVM parent GPU indices for unpartitioned devices. Callers serialize access.

/// `UVM_PARENT_ID_MAX_GPUS` in the 580 driver.
pub const PARENT_SLOTS: usize = 32;

#[derive(Clone, Copy)]
struct ParentSlot {
    minor: u8,
    retains: u64,
}

/// The parent indices assigned by `find_unused_gpu_id` (`uvm_gpu.c`).
pub struct GpuSlots {
    slots: [ParentSlot; PARENT_SLOTS],
}

impl Default for GpuSlots {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuSlots {
    pub const fn new() -> Self {
        Self {
            slots: [ParentSlot {
                minor: 0,
                retains: 0,
            }; PARENT_SLOTS],
        }
    }

    /// Parent GPU index assigned to this device minor while it is retained.
    pub fn slot(&self, minor: u8) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| slot.retains != 0 && slot.minor == minor)
    }

    /// Reuse the existing index, or allocate the lowest free one.
    pub fn retain(&mut self, minor: u8) -> Option<usize> {
        if let Some(index) = self.slot(minor) {
            let slot = &mut self.slots[index];
            slot.retains = slot.retains.checked_add(1)?;
            return Some(index);
        }

        let index = self.slots.iter().position(|slot| slot.retains == 0)?;
        self.slots[index] = ParentSlot { minor, retains: 1 };
        Some(index)
    }

    /// The last release makes the index available for another GPU.
    pub fn release(&mut self, minor: u8) {
        if let Some(index) = self.slot(minor) {
            self.slots[index].retains -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GpuSlots, PARENT_SLOTS};

    #[test]
    fn parent_slot_is_reused_lowest_first_after_last_release() {
        let mut slots = GpuSlots::new();
        assert_eq!(slots.retain(3), Some(0));
        assert_eq!(slots.retain(7), Some(1));
        assert_eq!(slots.retain(3), Some(0));
        slots.release(3);
        assert_eq!(slots.slot(3), Some(0));
        assert_eq!(slots.retain(9), Some(2));

        slots.release(7);
        slots.release(3);
        assert_eq!(slots.slot(3), None);
        assert_eq!(slots.retain(10), Some(0));
        assert_eq!(slots.retain(11), Some(1));
        assert_eq!(slots.slot(9), Some(2));
    }

    #[test]
    fn full_parent_slot_table_still_retains_existing_gpu() {
        let mut slots = GpuSlots::new();
        for index in 0..PARENT_SLOTS {
            assert_eq!(slots.retain(index as u8), Some(index));
        }
        let extra = PARENT_SLOTS as u8;
        assert_eq!(slots.retain(extra), None);
        assert_eq!(slots.slot(extra), None);
        assert_eq!(slots.retain(3), Some(3));
        slots.release(3);
        assert_eq!(slots.retain(extra), None);
        slots.release(3);
        assert_eq!(slots.retain(extra), Some(3));
    }
}
