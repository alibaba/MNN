#include "dsp/mmap_mgr.h"

#include <HAP_mem.h>
#include <stdint.h>
#include <string.h>

#include "dsp/power.h"

struct MapInfo {
    int fd;
    void* ptr;
};

#define MAX_MMAP_CACHE_SIZE 512
#define MMAP_HASH_SIZE      1024
#define MMAP_HASH_MASK      (MMAP_HASH_SIZE - 1)

struct MmapHashSlot {
  uint32_t gen;
  int      fd;
  void    *ptr;
};

struct MmapManager {
  int          last_fd0;
  void        *last_ptr0;
  int          last_fd1;
  void        *last_ptr1;
  uint32_t     hash_gen;
  int          count;
  MapInfo      entries[MAX_MMAP_CACHE_SIZE];
  MmapHashSlot hash[MMAP_HASH_SIZE];
};

static inline void mmap_manager_remember_mru(MmapManager *manager, int fd, void *ptr) {
  manager->last_fd1  = manager->last_fd0;
  manager->last_ptr1 = manager->last_ptr0;
  manager->last_fd0  = fd;
  manager->last_ptr0 = ptr;
}

static inline uint32_t mmap_hash_fd(int fd) {
  return ((uint32_t) fd * 2654435761u) >> 22;
}

static inline void mmap_hash_insert(MmapManager *manager, int fd, void *ptr) {
  const uint32_t gen = manager->hash_gen;
  uint32_t       h   = mmap_hash_fd(fd) & MMAP_HASH_MASK;
  for (int step = 0; step < MMAP_HASH_SIZE; ++step) {
    MmapHashSlot &slot = manager->hash[h];
    if (slot.gen != gen || slot.fd == fd) {
      slot.gen = gen;
      slot.fd  = fd;
      slot.ptr = ptr;
      return;
    }
    h = (h + 1u) & MMAP_HASH_MASK;
  }
}

static MmapManager  g_local_mmap_mgr;
static volatile int g_local_mmap_mgr_in_use = 0;

extern "C" {

MmapManager* mmap_manager_init_local() {
  MmapManager *manager = nullptr;
  if (__sync_bool_compare_and_swap(&g_local_mmap_mgr_in_use, 0, 1)) {
    manager = &g_local_mmap_mgr;
  } else {
    manager = new MmapManager();
    if (manager) {
      memset(manager->hash, 0, sizeof(manager->hash));
      manager->hash_gen = 0;
    }
  }
  if (manager) {
    manager->last_fd0  = -1;
    manager->last_ptr0 = nullptr;
    manager->last_fd1  = -1;
    manager->last_ptr1 = nullptr;
    manager->count     = 0;
    ++manager->hash_gen;
    if (manager->hash_gen == 0) {
      memset(manager->hash, 0, sizeof(manager->hash));
      manager->hash_gen = 1;
    }
  }
  return manager;
}

void mmap_manager_destroy_local(MmapManager* manager) {
  if (manager) {
    for (int i = 0; i < manager->count; ++i) {
      HAP_mmap_put(manager->entries[i].fd);
    }
    manager->count = 0;
    if (manager == &g_local_mmap_mgr) {
      __atomic_store_n(&g_local_mmap_mgr_in_use, 0, __ATOMIC_RELEASE);
    } else {
      delete manager;
    }
  }
}

void *mmap_manager_get_map(int fd) {
  void *p;
  int   err = HAP_mmap_get(fd, &p, nullptr);
  if (err) {
    return nullptr;
  }

  return p;
}

void *mmap_manager_get_map_local(MmapManager* manager, int fd) {
  if (manager == nullptr) {
    return mmap_manager_get_map(fd);
  }
  if (manager->last_fd0 == fd) {
    return manager->last_ptr0;
  }
  if (manager->last_fd1 == fd) {
    void *p            = manager->last_ptr1;
    manager->last_fd1  = manager->last_fd0;
    manager->last_ptr1 = manager->last_ptr0;
    manager->last_fd0  = fd;
    manager->last_ptr0 = p;
    return p;
  }
  const uint32_t gen = manager->hash_gen;
  uint32_t       h   = mmap_hash_fd(fd) & MMAP_HASH_MASK;
  for (int step = 0; step < MMAP_HASH_SIZE; ++step) {
    const MmapHashSlot &slot = manager->hash[h];
    if (slot.gen != gen) {
      break;
    }
    if (slot.fd == fd) {
      void *p = slot.ptr;
      mmap_manager_remember_mru(manager, fd, p);
      return p;
    }
    h = (h + 1u) & MMAP_HASH_MASK;
  }

  if (manager->count >= MAX_MMAP_CACHE_SIZE) {
    return nullptr;
  }

  void *p;
  int   err = HAP_mmap_get(fd, &p, nullptr);
  if (err) {
    return nullptr;
  }

  int idx                   = manager->count++;
  manager->entries[idx].fd  = fd;
  manager->entries[idx].ptr = p;
  mmap_hash_insert(manager, fd, p);
  mmap_manager_remember_mru(manager, fd, p);

  return p;
}

void mmap_manager_release_all() {}
}
