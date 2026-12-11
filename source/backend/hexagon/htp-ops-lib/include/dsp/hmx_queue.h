#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*hmx_queue_callback_t)(void*);

void hmx_queue_setup();
void hmx_queue_reset();
void hmx_queue_begin();
void hmx_queue_end();
void hmx_queue_execute(hmx_queue_callback_t callback, void* data);
void hmx_queue_execute_with_spin(hmx_queue_callback_t callback, void* data, unsigned int spin_count);

// Asynchronous submission: the caller provides task storage that must stay alive until
// hmx_queue_task_wait returns. Jobs run on the queue thread in submission order.
typedef struct {
  // 8-byte aligned: hmx_queue.cc overlays an MNNHmxQueueJob (contains pointers) on this storage.
  _Alignas(8) unsigned char storage[32];
} hmx_queue_task_t;

// Not re-entrant: must be called from a thread other than the queue thread. Waiting inside a queue
// callback deadlocks (only that thread marks the job done), and a task slot must not be resubmitted
// until its hmx_queue_task_wait has returned. The caller's task storage must stay alive until wait
// returns; keep it alive a little longer than the bare minimum because the queue thread issues a
// futex wake on it after publishing done.
void hmx_queue_execute_async(hmx_queue_callback_t callback, void* data, hmx_queue_task_t* task);
void hmx_queue_task_wait(hmx_queue_task_t* task);
int hmx_queue_available(void);

#ifdef __cplusplus
}
#endif
