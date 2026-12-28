# MNN Project Instructions

MNN is an inference engine for mobile and server platforms. Prioritize runtime performance and binary size.

## Restricted Access

> **Do not read, modify, or reference** files matching `*/private/**` or `*/internal/**` from the repository root. The first `*` matches exactly one directory.

## Scope

- **Get the developer's agreement before changing behavior outside the request.** Explain the impact on callers and the alternatives. Check defaults, fallbacks and explicit settings for indirect effects. A shared cache switch can disable both mmap and OpenCL cache reuse.
- Preserve public APIs, including `include/MNN/`, `llm.hpp`, CV, audio and bindings. Internal signatures can change. Migrate callers together and preserve existing functionality.
- Keep optional code and data out of builds that do not use them. Measure size in a representative linked app. Limit model-specific pruning to a separate deployment build.

## Skills

Read the matching `SKILL.md` first and verify each relevant step before continuing. The table lists public skills. For packaging, releases, integration, MTL or crash reports, first search `skills/**/SKILL.md` for local instructions.

| Task | Start here |
|---|---|
| Design, changes to shared scheduling or memory lifetimes, new cross-layer interfaces, author self-review or CR/PR review | [Collaborative review](skills/collaborative-cr/SKILL.md) |
| Measure linked size, diagnose growth or tailor a model-specific build | [Binary size](skills/binary-size/SKILL.md) |
| Add a model or operator | [LLM](skills/support-new-llm/SKILL.md) · [Operators](skills/add-new-op/SKILL.md) |
| CPU diagnosis, dispatch or kernel development on ARM, x86_64 or RISC-V | [CPU](skills/cpu/SKILL.md) |
| GPU performance, kernels or device features | [Metal](skills/metal-optimize/SKILL.md) · [OpenCL](skills/opencl-optimize/SKILL.md) · [Vulkan](skills/vulkan-optimize/SKILL.md) |
| Qualcomm NPU or DSP | [QNN](skills/qnn-debug/SKILL.md) · [Hexagon](skills/hexagon/SKILL.md) |
| Correctness regressions, memory, precision or concurrency | [Debugging](skills/general-debug/SKILL.md) |
| Host and device tests, CI stages, iOS podspec or LLM benchmarks | [Test and CI](skills/test-ci/SKILL.md) |

Use [Retrospective](skills/retrospective/SKILL.md) after non-trivial tasks only when there is a reusable lesson.

## Where to change code

- Change the narrowest layer that owns the behavior. For inference, trace the affected call through `Interpreter` and `Session` or Express `Module::onForward`. Before editing shared code, check a caller whose behavior must stay the same.
- Handle model-specific mappings in export or conversion when possible. For LLMs, separate export (`transformers/llm/export/`) from runtime behavior (`transformers/llm/engine/`).
- For operators, change only the layers involved. Output shapes belong in `source/shape/`, decomposition in `source/geometry/` and device execution in `source/backend/`. Check tensor layout and packing at backend boundaries.

## Coding style

- Follow `.clang-format` and local naming (`PascalCase` classes, `camelCase` functions, `mCamelCase` members). C++ defaults to C++11. Do not rely on RTTI or exceptions. Use standard Python conventions.
- Brace every `if`, `else if` and `else` in C-family code and shaders, including single statements and embedded shaders.
- **No dynamic initialization at C++ namespace scope**, including headers. Use constant initialization, lazy function-local statics or on-demand construction.
- Use FlatBuffers builders (`OpBuilder`, `NetBuilder`, `<Table>T`), not positional `CreateOp` or `CreateNet`.
- Keep a single helper in its owning file when practical.
- Give new hand-written sources the module's standard header with the correct filename, project, creation date and copyright. Preserve shebangs and use the language's comment syntax. Update generated files through their generators.
- Group related functions. Explain non-obvious decisions in one or two sentences. Prefer one class or struct overview and leave change history to commits.

## Build & test

- Build and run test binaries inside the current working directory, preferably under `build/`. Run each from its output directory. Never use `/tmp`, `/private/tmp` or other temporary directories, including their subdirectories.
- For host unit tests, configure with `-DMNN_BUILD_TEST=ON`, build `run_test.out` and run `./run_test.out <registered-prefix>`. Check which cases and backend ran, then verify `passed`, `failed` and `skipped` counts. **An unmatched prefix exits successfully with zero tests.**
- Verify every fix. Reuse existing tests or a local reproduction. Add a permanent case only for a specific coverage gap, preferably a small input or assertion in an existing test.
- When adding, removing, renaming or moving iOS SDK sources or changing target membership, flags or frameworks, run the [iOS podspec check](skills/test-ci/SKILL.md#ios-podspec) and include required `MNN.podspec` updates in the same change.

## Git

Prefer a single commit per CR or PR.
Use `feature/<short-description>` and one-line English commits in the form `[Module:Type] Summary`, e.g. `[LLM:Feature] Add streaming support`.
Types are `Feature`, `Bugfix`, `Perf`, `Refact`, `Style`, `Doc`, `Test`, `Chore` and `Release`.
