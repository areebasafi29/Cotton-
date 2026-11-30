# Cotton Runtime

**Cotton** is a lightweight, header-friendly **async–finish task-parallel runtime** for C++11.
It lets you express parallelism with two simple ideas — *spawn a task* (`async`) and *wait for a
group of tasks* (`finish`) — and runs them efficiently across CPU cores using a **work-stealing
scheduler** built on POSIX threads.

Think of it as a tiny, easy-to-read alternative to Cilk / OpenMP tasks / Habanero, small enough to
read end-to-end in one sitting, but real enough to run recursive, irregular workloads like the
N-Queens benchmark with near-linear speedup.

> Origin: built for the parallel-runtimes coursework (CSE 502, IIIT-Delhi), using benchmark
> harnesses derived from the Habanero project (Rice University) and the Barcelona OpenMP Tasks
> Suite (BOTS).

---

## Why you might care

- **Simple mental model** — just `async` and `finish`; no thread management in your code.
- **Work stealing** — idle cores automatically steal work from busy cores, so irregular,
  recursively-spawned task trees stay balanced.
- **Small & readable** — the entire runtime is a single, well-commented `.cpp` file.
- **Scalable** — pick the number of workers at runtime via the `COTTON_WORKERS` environment
  variable and measure how speedup changes.
- **Heterogeneous experiments** — an optional example offloads matrix multiplication to the GPU
  via OpenCL, plus an experimental CPU/GPU energy-aware scheduling interface.

---

## The programming model in 30 seconds

```cpp
#include "cotton.h"

cotton::init_runtime();      // start the worker pool

cotton::start_finish();      // open a "finish" scope
cotton::async([=]() {        // spawn a task…
    do_some_work();
});
do_other_work();             // …meanwhile the current thread keeps going
cotton::end_finish();        // block here until ALL async tasks above have completed

cotton::finalize_runtime();  // shut the pool down and release resources
```

- **`async(lambda)`** hands a piece of work to the runtime to run in parallel.
- **`start_finish()` … `end_finish()`** defines a scope that only completes once every `async`
  spawned inside it (including tasks those tasks spawn) has finished. It is your synchronization
  barrier.

### Real example — parallel N-Queens

Each legal partial placement recursively spawns more tasks; a single `finish` in `main` waits for
the whole tree:

```cpp
void nqueens_kernel(int* A, int depth, int size) {
    if (size == depth) { __sync_fetch_and_add(atomic, 1); return; }
    for (int i = 0; i < size; i++) {
        int* B = /* copy board + place queen at row i */;
        if (ok(depth + 1, B)) {
            cotton::async([=]() {          // explore this branch in parallel
                nqueens_kernel(B, depth + 1, size);
            });
        }
    }
}

// in main():
cotton::start_finish();
nqueens_kernel(a, 0, n);
cotton::end_finish();        // waits for the entire recursive task tree
```

---

## How it works

```
Worker 0        Worker 1        Worker 2        Worker 3
 ┌─────┐         ┌─────┐         ┌─────┐         ┌─────┐
 │ deq │         │ deq │         │ deq │         │ deq │   each worker owns a
 │ ▓▓▓ │         │ ▓   │         │     │◄─ steal │ ▓▓▓ │   double-ended queue
 └──▲──┘         └─────┘         └──┬──┘         └─────┘
    │ push/pop (own end)            └── idle worker randomly steals
    │                                   from a victim's queue
```

- **Per-worker deques.** Every worker thread has its own task deque. When you call `async`, the
  task is pushed onto the **current** worker's deque, so freshly created work stays local (good for
  cache locality).
- **Work stealing.** A worker always tries its own deque first. If it is empty, it picks a random
  victim and steals a task from the other end of that victim's deque. This keeps all cores busy on
  unbalanced workloads.
- **The `finish` counter.** A shared counter tracks how many tasks are still outstanding inside the
  current `finish` scope. `end_finish()` doesn't just idle — it *helps out* by executing available
  tasks until the counter reaches zero.
- **Thread pinning.** Workers are pinned to CPU cores (`pthread_setaffinity_np`) and identify
  themselves through thread-local storage (`pthread` keys) to index their own deque.
- **Runtime-configurable pool.** The number of workers is read from `COTTON_WORKERS` at startup.

---

## Project layout

```
cotton-runtime/
├── inc/
│   ├── cotton.h              # Public API you include in your programs
│   ├── cotton-runtime.h      # Internal runtime declarations
│   └── wrapperinterface.h    # (Experimental) CPU/GPU energy-aware scheduling interface
├── src/
│   ├── cotton-runtime.cpp    # The runtime: deques, work stealing, finish, workers
│   ├── nqueens.cpp           # N-Queens benchmark (recursive task parallelism)
│   ├── matrix.cpp            # Matrix multiply with OpenCL GPU offload
│   └── mymatrixkernel.cl     # OpenCL kernel used by the matrix example
├── make/
│   └── makefile              # Build rules
├── bin/                      # Built executables + convenience run scripts
└── ReadMe.txt               # Original terse build notes
```

---

## Getting started

### Prerequisites

- A C++11 compiler (`g++`)
- POSIX threads (`-lpthread`) — standard on Linux
- **Only for the matrix example:** an OpenCL SDK/runtime and the C++ bindings (`-lOpenCL`,
  `CL/cl.hpp`)

> Core-affinity (`pthread_setaffinity_np`) is Linux-specific, so the runtime is intended to be
> built and run on Linux.

### Build

```bash
cd make
make clean     # remove old objects/executables and (re)create bin/ and obj/
make all       # build both examples → bin/NQueens.e and bin/Matrix.e
```

Build a single target instead:

```bash
make nqueens   # only bin/NQueens.e   (no OpenCL needed)
make matrix    # only bin/Matrix.e    (requires OpenCL)
```

### Run

`COTTON_WORKERS` **must** be set — it tells the runtime how many worker threads to spawn.

```bash
cd bin

# Solve 12-Queens using 4 worker threads
COTTON_WORKERS=4 ./NQueens.e 12
```

The program verifies the solution count and prints the wall-clock time, e.g.:

```
OK
NQueens(12) Time = 0.83sec
```

**Measure scalability** by varying the worker count and watching the time drop:

```bash
for w in 1 2 4 8; do
    echo -n "workers=$w  "
    COTTON_WORKERS=$w ./NQueens.e 12
done
```

---

## API reference (`cotton.h`)

| Function | Purpose |
|---|---|
| `void init_runtime()` | Create the worker pool (sized by `COTTON_WORKERS`) and initialize per-worker deques. Call once at startup. |
| `void async(std::function<void()>&& f)` | Spawn `f` as a parallel task on the current worker's deque. |
| `void start_finish()` | Begin a finish scope (reset the outstanding-task counter). |
| `void end_finish()` | Block until every task spawned in the current finish scope has completed (helping execute tasks while waiting). |
| `void finalize_runtime()` | Signal workers to stop, join them, and free all resources. Call once at shutdown. |

---

## The matrix example & experimental heterogeneous scheduling

`src/matrix.cpp` performs matrix multiplication and can **offload part of the work to the GPU**
through OpenCL (`mymatrixkernel.cl`), splitting computation between CPU tasks and the GPU.

`inc/wrapperinterface.h` sketches an **energy-aware scheduling (EAS)** layer for heterogeneous
CPU/GPU execution — online profiling (CPU/GPU time, cache-miss rates, retired instructions via
`perf_event_open`), objective functions such as Energy-Delay Product (EDP / EDP²), and an `alpha`
value describing the fraction of work to offload to the GPU. This is research/experimental and not
required to build or run the N-Queens benchmark.

---

## Roadmap / Future Scope

The current runtime is intentionally small and readable. Natural next steps — several of which the
code is already structured to support — include:

**Scheduler & data structures**
- **Lock-free work-stealing deque.** Replace the mutex-guarded deque with a Chase–Lev style
  lock-free deque so owners push/pop and thieves steal without contending on a lock — the single
  biggest scalability win.
- **Growable / unbounded task pools.** Today each deque is a fixed `DEQ_SIZE` (10000) array that
  aborts on overflow; a dynamically resized or segmented deque would remove that hard limit.
- **Smarter victim selection.** Stealing currently tries one random victim once. Retrying across
  victims, plus proper distributed **termination detection**, would improve balance on deep,
  irregular task trees.
- **Task-pool / arena allocation.** Task closures are individually `new`/`delete`-ed; pooling them
  would cut allocation overhead on fine-grained workloads.

**Power & responsiveness**
- **Idle backoff instead of busy-spinning.** Workers currently spin in `find_and_execute_task()`.
  A condition-variable / exponential-backoff sleep for idle workers would reclaim CPU and energy
  when there's no work.
- **NUMA- and topology-aware stealing.** Prefer stealing from nearby cores/sockets to reduce
  cross-node memory traffic.

**Programming model**
- **Futures / data-driven tasks.** Add `async` variants that return values (promises/futures) and
  tasks that fire when their inputs become available.
- **Nested & named finish scopes.** Generalize the single global `finish` counter into properly
  nested finish scopes for more expressive synchronization.

**Heterogeneous & energy-aware execution**
- **Complete the EAS layer.** `wrapperinterface.h` sketches an energy-aware CPU/GPU scheduler —
  finish the implementation: online profiling via `perf_event_open` (cache-miss rates, retired
  instructions), auto-tuning the GPU **offload fraction (`alpha`)**, and optimizing objective
  functions such as **EDP / EDP²**.
- **Automatic CPU⇄GPU work partitioning.** Use the profiling feedback to split each parallel loop
  between CPU tasks and the OpenCL kernel at runtime, instead of a fixed split.

**Portability, tooling & quality**
- **Cross-platform support.** Core pinning (`pthread_setaffinity_np`) is Linux-only; add macOS /
  Windows fallbacks so Cotton builds beyond Linux.
- **More benchmarks & correctness tests.** Port additional BOTS/Habanero benchmarks and add unit
  tests plus a CI pipeline.
- **Packaging & tracing.** Ship as an installable library with a header/pkg-config, and add
  optional task-level tracing to visualize stealing and load balance.

---

## Acknowledgements

- N-Queens harness adapted from the **Barcelona OpenMP Tasks Suite (BOTS)** and the original
  Cilk implementation (MIT).
- Async–finish model and course framing from the **Habanero** project (Jun Shirako, Vivek Sarkar —
  Rice University), adapted for **CSE 502, IIIT-Delhi**.
