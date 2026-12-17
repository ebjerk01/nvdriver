"""Built-in UVM procfs entries are removed with no driver lock held.

proc_remove waits for the readers of an info file or a link, and a reader's user copy can fault
for as long as userspace wants. The uvm_node.c functions run on the host against a fixture whose
proc_remove fails when nv_rs_uvm_lock or the RM node lock is held, and whose work queue runs only
when flushed. A GPU registered while a removal is pending does not wait for it: the work
publishes the GPU once the removal is done.
"""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "kernel-open/nvidia/uvm_node.c"


def definition(source, pattern, name):
    match = re.search(pattern, source)
    if match is None:
        raise AssertionError(f"{name} not found in {SOURCE}")
    return match.group()


def function(source, name):
    return definition(
        source, rf"(?m)^(?:static )?(?:bool|int|void) {name}\([^)]*\)\n\{{[\s\S]*?\n\}}", name
    )


def struct(source, name):
    return definition(source, rf"(?m)^struct {name} \{{[\s\S]*?\n\}};", name)


FIXTURE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int64_t s64;
typedef struct { s64 counter; } atomic64_t;
static void atomic64_set(atomic64_t *v, s64 value) { v->counter = value; }
#define BIT(n) (1UL << (n))
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define EINVAL 22
#define ENOMEM 12
#define NUMA_NO_NODE (-1)
#define NOTIFY_DONE 0
#define S_IFDIR 0040000
#define S_IRUGO 0444
#define S_IXUGO 0111
#define pr_info(...) ((void)0)
#define pr_info_once(...) ((void)0)
#define pr_warn_once(...) ((void)0)
#define NV_RS_UVM_PROCFS_SLOTS 32
#define NV_RS_UVM_PROCFS_DIR_MODE (S_IFDIR | S_IRUGO | S_IXUGO)
enum { MODULE_STATE_LIVE, MODULE_STATE_COMING, MODULE_STATE_GOING };
struct module { const char *name; };
struct notifier_block { int unused; };
struct seq_file;
struct device { int node; };

static bool locked, rm_locked;
struct mutex { int unused; };
static struct mutex nv_rs_uvm_lock;
static void mutex_lock(struct mutex *lock) { assert(lock == &nv_rs_uvm_lock && !locked); locked = true; }
static void mutex_unlock(struct mutex *lock) { assert(lock == &nv_rs_uvm_lock && locked); locked = false; }
/* Taken before nv_rs_uvm_lock. */
static void nv_rs_rmapi_node_lock(void) { assert(!locked && !rm_locked); rm_locked = true; }
static void nv_rs_rmapi_node_unlock(void) { assert(rm_locked); rm_locked = false; }

struct proc_dir_entry { int unused; };
static struct proc_dir_entry entries[128];
static unsigned made, removed, created_info;
static bool fail_symlink;
static s64 info_retained;
static struct proc_dir_entry *make(void) { assert(made < 128); return &entries[made++]; }
static struct proc_dir_entry *proc_mkdir_mode(const char *name, unsigned mode, struct proc_dir_entry *parent)
{
    (void)name; (void)mode; (void)parent;
    return make();
}
static struct proc_dir_entry *proc_symlink(const char *name, struct proc_dir_entry *parent, const char *dest)
{
    (void)name; (void)parent; (void)dest;
    return fail_symlink ? NULL : make();
}
/* Waits for the entry's readers: never with the UVM lock or the RM node lock. */
static void proc_remove(struct proc_dir_entry *entry)
{
    assert(!locked && !rm_locked);
    if (entry)
        removed++;
}
/* A path lookup, with no driver lock held: whether a foreign driver/nvidia-uvm exists. */
static bool foreign;
static unsigned lookups;
static bool nv_rs_uvm_proc_tree_exists(void) { assert(!locked && !rm_locked); lookups++; return foreign; }

struct work_struct { void (*func)(struct work_struct *); bool queued; };
#define NV_RS_SYSTEM_DFL_WQ 0
static bool queue_work(int wq, struct work_struct *work) { (void)wq; work->queued = true; return true; }
static void flush_work(struct work_struct *work)
{
    assert(!locked);
    while (work->queued) {
        work->queued = false;
        work->func(work);
    }
}
static struct device the_device = { .node = 1 };
static struct device *nv_rs_rmapi_gpu_device_get(u32 gpu_id) { (void)gpu_id; return &the_device; }
static void put_device(struct device *dev) { (void)dev; }
static int dev_to_node(struct device *dev) { return dev->node; }
static bool dev_is_pci(struct device *dev) { (void)dev; return true; }
static int numa_mem_id(void) { return 0; }
static bool nv_rs_uvm_stock_uvm_present(void) { return false; }
static unsigned unpublished;
static void nv_rs_uvm_procfs_unpublish_all(void) { assert(locked); unpublished++; }

static unsigned int nv_rs_uvm_proc_live, nv_rs_uvm_proc_gen;
static bool nv_rs_uvm_proc_exists, nv_rs_uvm_proc_yield, nv_rs_uvm_proc_deferred;
static u32 nv_rs_uvm_proc_dying;
static struct proc_dir_entry *nv_rs_uvm_proc_dying_root;
static struct proc_dir_entry *nv_rs_uvm_proc_root, *nv_rs_uvm_proc_gpus;
"""

AFTER_STRUCTS = r"""
static struct nv_rs_uvm_procfs_gpu nv_rs_uvm_proc_gpu[NV_RS_UVM_PROCFS_SLOTS];
static void nv_rs_uvm_proc_reap(struct work_struct *work);
static struct work_struct nv_rs_uvm_proc_reap_work = { .func = nv_rs_uvm_proc_reap };
static int nv_rs_uvm_proc_gpu_info_show(struct seq_file *m, void *v) { (void)m; (void)v; return 0; }
static void *proc_create_single_data(const char *name, unsigned mode, struct proc_dir_entry *parent,
                                     int (*show)(struct seq_file *, void *), void *data)
{
    (void)name; (void)mode; (void)parent; (void)show;
    created_info++;
    /* Readable from here on: the count must already be the GPU's. */
    info_retained = ((struct nv_rs_uvm_procfs_gpu *)data)->retained.counter;
    return make();
}
void nv_rs_uvm_procfs_remove_gpu(u32 slot);
void nv_rs_uvm_procfs_publish_pending(void);
"""

CHECKS = r"""
static const struct nv_rs_uvm_procfs_names names;
static const u8 uuid[16] = { 1 };
/* The Rust side: the retained_count of each GPU retained without entries. */
static u64 pending[NV_RS_UVM_PROCFS_SLOTS];
static unsigned publications;

/* procfs_publish_pending: under both locks, every pending GPU with its current count. */
void nv_rs_uvm_procfs_publish_pending(void)
{
    u32 slot;

    assert(locked && rm_locked);
    publications++;
    for (slot = 0; slot < NV_RS_UVM_PROCFS_SLOTS; slot++)
        if (pending[slot] &&
            nv_rs_uvm_procfs_add_gpu(slot, slot + 1, 0, uuid, pending[slot], &names) == 0)
            pending[slot] = 0;
}

/* The first retain of the GPU in `slot`, as REGISTER_GPU makes it. */
static int add(u32 slot, u64 retained)
{
    int rc;

    nv_rs_rmapi_node_lock();
    mutex_lock(&nv_rs_uvm_lock);
    rc = nv_rs_uvm_procfs_add_gpu(slot, slot + 1, 0, uuid, retained, &names);
    pending[slot] = rc ? retained : 0;
    mutex_unlock(&nv_rs_uvm_lock);
    nv_rs_rmapi_node_unlock();
    return rc;
}

static void remove_gpu(u32 slot)
{
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_procfs_remove_gpu(slot);
    mutex_unlock(&nv_rs_uvm_lock);
}

int main(void)
{
    struct module stock = { .name = "nvidia_uvm" };
    struct proc_dir_entry *old_dir;
    unsigned before, gen, gone;

    /* A GPU first published with two retains shows two as soon as info exists. */
    assert(add(0, 2) == 0 && info_retained == 2);
    assert(add(1, 1) == 0 && info_retained == 1);
    assert(nv_rs_uvm_proc_live == 2 && nv_rs_uvm_proc_root);

    /* The last release under the UVM lock only takes the entries out of use: the info data
     * stays for running readers, and the slot is not reused until they are removed. */
    old_dir = nv_rs_uvm_proc_gpu[0].parent_dir;
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_procfs_remove_gpu(0);
    assert(removed == 0 && nv_rs_uvm_proc_dying == BIT(0) && nv_rs_uvm_proc_reap_work.queued);
    assert(nv_rs_uvm_proc_gpu[0].id_value == 1 && nv_rs_uvm_proc_gpu[0].parent_dir == old_dir);
    /* A second removal of a dying slot is ignored. */
    nv_rs_uvm_procfs_remove_gpu(0);
    assert(nv_rs_uvm_proc_live == 1);
    mutex_unlock(&nv_rs_uvm_lock);

    /* A registration meanwhile does not wait for the removal: its GPU, here in the dying slot,
     * is retained without entries, and the old entries and their data stay as they are. */
    before = created_info;
    assert(add(0, 3) == 1 && pending[0] == 3 && nv_rs_uvm_proc_deferred);
    assert(created_info == before && nv_rs_uvm_proc_gpu[0].parent_dir == old_dir);
    gen = nv_rs_uvm_proc_gen;
    flush_work(&nv_rs_uvm_proc_reap_work);
    /* The work removes the old entries with no lock held, then publishes the GPU under both
     * locks with its count. */
    assert(removed == 3 && !nv_rs_uvm_proc_dying && nv_rs_uvm_proc_gen != gen);
    assert(publications == 1 && !pending[0] && !nv_rs_uvm_proc_deferred);
    assert(created_info == before + 1 && info_retained == 3 && nv_rs_uvm_proc_live == 2);
    assert(nv_rs_uvm_proc_gpu[0].parent_dir && nv_rs_uvm_proc_gpu[0].parent_dir != old_dir);

    /* A removal that put nothing off publishes nothing. */
    remove_gpu(0);
    flush_work(&nv_rs_uvm_proc_reap_work);
    assert(removed == 6 && publications == 1);

    /* The last GPU takes the tree with it, also after the locks are dropped. */
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_procfs_remove_gpu(1);
    assert(nv_rs_uvm_proc_live == 0 && !nv_rs_uvm_proc_root && nv_rs_uvm_proc_dying_root);
    mutex_unlock(&nv_rs_uvm_lock);
    /* A registration in between does not make a second tree next to the dying one (which its
     * own lookup found). The work makes the new tree once the old one is gone, after looking
     * again for a foreign one. */
    nv_rs_uvm_proc_exists = true;
    assert(add(2, 1) == 1 && !nv_rs_uvm_proc_root && removed == 6);
    before = lookups;
    flush_work(&nv_rs_uvm_proc_reap_work);
    assert(removed == 10 && !nv_rs_uvm_proc_dying_root && !nv_rs_uvm_proc_dying);
    assert(lookups == before + 1 && !nv_rs_uvm_proc_exists && nv_rs_uvm_proc_root);
    assert(publications == 2 && !pending[2] && nv_rs_uvm_proc_live == 1);

    /* A foreign tree that appeared meanwhile keeps the GPU pending. */
    remove_gpu(2);
    assert(add(4, 1) == 1);
    foreign = true;
    flush_work(&nv_rs_uvm_proc_reap_work);
    assert(removed == 14 && !nv_rs_uvm_proc_root && nv_rs_uvm_proc_exists);
    assert(publications == 3 && pending[4] == 1 && !nv_rs_uvm_proc_deferred);
    foreign = false;
    nv_rs_uvm_proc_exists = false;
    pending[4] = 0;

    /* A publication that fails after a removal removes its partial entries, but that removal
     * does not try it again: a persistent failure does not keep the work busy. */
    assert(add(5, 1) == 0);
    remove_gpu(5);
    assert(add(6, 1) == 1 && add(7, 1) == 1);
    fail_symlink = true;
    flush_work(&nv_rs_uvm_proc_reap_work);
    assert(!nv_rs_uvm_proc_reap_work.queued && publications == 4);
    assert(!nv_rs_uvm_proc_reap_pending() && !nv_rs_uvm_proc_deferred && !nv_rs_uvm_proc_root);
    assert(pending[6] == 1 && pending[7] == 1 && nv_rs_uvm_proc_live == 0);
    fail_symlink = false;
    pending[6] = pending[7] = 0;

    /* A stock nvidia_uvm coming up: the notifier returns once the tree is removed, and it
     * removes it with no driver lock held. Nothing is published for the GPUs it unpublished. */
    assert(add(3, 1) == 0 && nv_rs_uvm_proc_live == 1);
    gone = removed;
    before = publications;
    assert(nv_rs_uvm_proc_module_event(NULL, MODULE_STATE_COMING, &stock) == NOTIFY_DONE);
    assert(!locked && nv_rs_uvm_proc_yield && unpublished == 1);
    assert(!nv_rs_uvm_proc_reap_work.queued && removed == gone + 4 && publications == before);
    assert(!nv_rs_uvm_proc_root && !nv_rs_uvm_proc_dying_root && !nv_rs_uvm_proc_dying);
    assert(nv_rs_uvm_proc_live == 0 && nv_rs_uvm_proc_gpu[3].id_value == 0);
    assert(nv_rs_uvm_proc_module_event(NULL, MODULE_STATE_GOING, &stock) == NOTIFY_DONE);
    assert(!nv_rs_uvm_proc_yield);
    return 0;
}
"""


class DeferredRemoveTest(unittest.TestCase):
    def test_proc_remove_runs_without_driver_locks(self):
        source = SOURCE.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "uvm-procfs-deferred-remove.c"
            binary = Path(tmp) / "uvm-procfs-deferred-remove"
            src.write_text("\n".join((
                FIXTURE,
                struct(source, "nv_rs_uvm_procfs_names"),
                struct(source, "nv_rs_uvm_procfs_gpu"),
                AFTER_STRUCTS,
                function(source, "nv_rs_uvm_proc_reap_pending"),
                function(source, "nv_rs_uvm_proc_publish_due"),
                function(source, "nv_rs_uvm_proc_publish_deferred"),
                function(source, "nv_rs_uvm_proc_reap"),
                function(source, "nv_rs_uvm_proc_detach_gpu"),
                function(source, "nv_rs_uvm_proc_root_remove"),
                function(source, "nv_rs_uvm_proc_root_create"),
                function(source, "nv_rs_uvm_procfs_remove_gpu"),
                function(source, "nv_rs_uvm_proc_module_event"),
                function(source, "nv_rs_uvm_procfs_add_gpu"),
                CHECKS,
            )))
            subprocess.run(
                [os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
                 "-Wno-unused-parameter", src, "-o", binary],
                check=True,
            )
            subprocess.run([binary], check=True, timeout=5)


if __name__ == "__main__":
    unittest.main()
