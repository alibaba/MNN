// Embed master llm_bench.cpp; expose a C-linkage llm_bench_main for the NAPI bench channel.
#define main llm_bench_main_cpp
#include "../../../../../../../transformers/llm/engine/tools/llm_bench.cpp"
#undef main
extern "C" int llm_bench_main(int argc, char ** argv) {
    return llm_bench_main_cpp(argc, argv);
}
