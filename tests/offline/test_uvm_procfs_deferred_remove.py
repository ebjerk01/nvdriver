"""Built-in UVM procfs entries are removed with no driver lock held.

proc_remove waits for the readers of an info file or a link, and a reader's user copy can fault
for as long as userspace wants. The uvm_node.c functions run on the host against a fixture whose
proc_remove fails when nv_rs_uvm_lock is held, and whose work queue runs only when flushed.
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

static bool locked;
struct mutex { int unused; };
static struct mutex nv_rs_uvm_lock;
static void mutex_lock(struct mutex *lock) { assert(lock == &nv_rs_uvm_lock && !locked); locked = true; }
static void mutex_unlock(struct mutex *lock) { assert(lock == &nv_rs_uvm_lock && locked); locked = false; }

struct proc_dir_entry { int unused; };
static struct proc_dir_entry entries[64];
static unsigned made, removed, created_info;
static s64 info_retained;
static struct proc_dir_entry *make(void) { assert(made < 64); return &entries[made++]; }
static struct proc_dir_entry *proc_mkdir_mode(const char *name, unsigned mode, struct proc_dir_entry *parent)
{
    (void)name; (void)mode; (void)parent;
    return make();
}
static struct proc_dir_entry *proc_symlink(const char *name, struct proc_dir_entry *parent, const char *dest)
{
    (void)name; (void)parent; (void)dest;
    return make();
}
/* Waits for the entry's readers: never with the UVM lock (or the RM node lock taken before it). */
static void proc_remove(struct proc_dir_entry *entry)
{
    assert(!locked);
    if (entry)
        removed++;
}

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
static unsigned wakeups;
static int nv_rs_uvm_proc_reap_wq;
static void wake_up_all(int *wq) { assert(wq == &nv_rs_uvm_proc_reap_wq && !locked); wakeups++; }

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
static bool nv_rs_uvm_proc_exists, nv_rs_uvm_proc_yield;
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
"""

CHECKS = r"""
static const struct nv_rs_uvm_procfs_names names;
static const u8 uuid[16] = { 1 };

static int add(u32 slot, u64 retained)
{
    int rc;

    mutex_lock(&nv_rs_uvm_lock);
    rc = nv_rs_uvm_procfs_add_gpu(slot, slot + 1, 0, uuid, retained, &names);
    mutex_unlock(&nv_rs_uvm_lock);
    return rc;
}

int main(void)
{
    struct module stock = { .name = "nvidia_uvm" };
    unsigned before, gen;

    /* A GPU first published with two retains shows two as soon as info exists. */
    assert(add(0, 2) == 0 && info_retained == 2);
    assert(add(1, 1) == 0 && info_retained == 1);
    assert(nv_rs_uvm_proc_live == 2 && nv_rs_uvm_proc_root);

    /* The last release under the UVM lock only takes the entries out of use: the info data
     * stays for running readers, and the slot is not reused until they are removed. */
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_procfs_remove_gpu(0);
    assert(removed == 0 && nv_rs_uvm_proc_dying == BIT(0) && nv_rs_uvm_proc_reap_work.queued);
    assert(nv_rs_uvm_proc_gpu[0].id_value == 1 && nv_rs_uvm_proc_gpu[0].parent_dir);
    before = created_info;
    assert(nv_rs_uvm_procfs_add_gpu(0, 9, 0, uuid, 1, &names) == 1);
    assert(created_info == before && nv_rs_uvm_proc_gpu[0].id_value == 1);
    /* A second removal of a dying slot is ignored. */
    nv_rs_uvm_procfs_remove_gpu(0);
    assert(nv_rs_uvm_proc_live == 1);
    mutex_unlock(&nv_rs_uvm_lock);
    gen = nv_rs_uvm_proc_gen;
    flush_work(&nv_rs_uvm_proc_reap_work);
    assert(removed == 3 && !nv_rs_uvm_proc_dying && wakeups == 1);
    assert(nv_rs_uvm_proc_gpu[0].id_value == 0 && !nv_rs_uvm_proc_gpu[0].parent_dir);
    assert(nv_rs_uvm_proc_gen != gen);
    assert(add(0, 1) == 0);
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_procfs_remove_gpu(0);
    mutex_unlock(&nv_rs_uvm_lock);
    flush_work(&nv_rs_uvm_proc_reap_work);
    assert(removed == 6);

    /* The last GPU takes the tree with it, also after the locks are dropped. */
    mutex_lock(&nv_rs_uvm_lock);
    nv_rs_uvm_procfs_remove_gpu(1);
    assert(nv_rs_uvm_proc_live == 0 && !nv_rs_uvm_proc_root && nv_rs_uvm_proc_dying_root);
    /* A registration in between does not make a second tree next to the dying one. */
    assert(nv_rs_uvm_procfs_add_gpu(2, 3, 0, uuid, 1, &names) == 1 && !nv_rs_uvm_proc_root);
    mutex_unlock(&nv_rs_uvm_lock);
    assert(removed == 6);
    flush_work(&nv_rs_uvm_proc_reap_work);
    assert(removed == 10 && !nv_rs_uvm_proc_dying_root && !nv_rs_uvm_proc_dying);

    /* A stock nvidia_uvm coming up: the notifier returns once the tree is removed, and it
     * removes it with no driver lock held. */
    assert(add(3, 1) == 0 && nv_rs_uvm_proc_live == 1);
    assert(nv_rs_uvm_proc_module_event(NULL, MODULE_STATE_COMING, &stock) == NOTIFY_DONE);
    assert(!locked && nv_rs_uvm_proc_yield && unpublished == 1);
    assert(!nv_rs_uvm_proc_reap_work.queued && removed == 14);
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
