//
//  prompt_cache_demo.cpp
//
//  Multi-turn greedy chat with prompt_cache on. After every turn it checks that KV held exactly the full render's
//  tokens when decoding started: kept plus prefilled tokens equal the render, and the kept ones prefix the old KV.
//

#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include "llm/llm.hpp"
using namespace MNN::Transformer;

int main(int argc, const char* argv[]) {
    if (argc < 3) {
        std::cout << "Usage: " << argv[0]
                  << " config.json prompts.txt [max_new_tokens=64] [cap_turns e.g. 2,5] [thinking on|off]"
                     " [extra_config_json]\n"
                     "  prompts.txt: one user message per line. Turns in cap_turns stop after 8 new tokens.\n"
                     "  Pass - to keep a default.\n";
        return 0;
    }
    auto arg = [&](int i) { return argc > i && std::string(argv[i]) != "-" ? std::string(argv[i]) : std::string(); };
    const int maxNew = arg(3).empty() ? 64 : std::stoi(arg(3));
    std::vector<int> capTurns;
    {
        std::istringstream list(arg(4));
        for (std::string item; std::getline(list, item, ',');) {
            capTurns.push_back(std::stoi(item));
        }
    }
    std::unique_ptr<Llm, void (*)(Llm*)> llm(Llm::createLLM(argv[1]), Llm::destroy);
    if (!llm) {
        std::cerr << "Cannot open " << argv[1] << "\n";
        return 1;
    }
    llm->set_config(R"({"sampler_type":"greedy","prompt_cache":true})");
    if (!arg(5).empty()) {
        llm->set_config(std::string(R"({"jinja":{"context":{"enable_thinking":)") +
                        (arg(5) == "on" ? "true" : "false") + "}}}");
    }
    if (!arg(6).empty()) {
        llm->set_config(arg(6));
    }
    if (!llm->load()) {
        std::cerr << "Cannot load " << argv[1] << "\n";
        return 1;
    }
    std::ifstream file(argv[2]);
    ChatMessages messages;
    std::vector<int> kv; // What KV held after the previous turn: its render plus the forwarded reply tokens.
    int turn = 0, failures = 0, reusedTotal = 0, prefilledTotal = 0;
    for (std::string line; std::getline(file, line);) {
        if (line.empty()) {
            continue;
        }
        ++turn;
        messages.emplace_back("user", line);
        const auto render = llm->tokenizer_encode(llm->apply_chat_template(messages), !llm->has_chat_template());
        const bool capped = std::find(capTurns.begin(), capTurns.end(), turn) != capTurns.end();
        std::ostringstream reply;
        llm->response(messages, &reply, "", capped ? 8 : maxNew);
        const auto context = llm->getContext();
        const auto& output = context->output_tokens;
        // A sampled stop token ends the turn without being forwarded.
        const bool eos = context->status == LlmStatus::NORMAL_FINISHED;
        const int forwarded = static_cast<int>(output.size()) - (eos ? 1 : 0);
        const int prefilled = context->prompt_len;
        const int reused = context->all_seq_len - prefilled - forwarded;
        const int missing = static_cast<int>(render.size()) - reused - prefilled;
        const bool pass = missing == 0 && reused >= 0 && reused <= static_cast<int>(kv.size()) &&
                          std::equal(kv.begin(), kv.begin() + reused, render.begin());
        failures += pass ? 0 : 1;
        reusedTotal += reused;
        prefilledTotal += prefilled;
        printf("turn %d: render=%zu reused=%d prefilled=%d missing=%d prefill_ms=%.1f end=%s gen=%zu %s\n", turn,
               render.size(), reused, prefilled, missing, context->prefill_us / 1000.0,
               eos ? "EOS" : (context->status == LlmStatus::MAX_TOKENS_FINISHED ? "LIMIT" : "OTHER"), output.size(),
               pass ? "PASS" : "FAIL");
        fflush(stdout);
        kv = render;
        kv.insert(kv.end(), output.begin(), output.begin() + forwarded);
        messages.emplace_back("assistant", context->generate_str);
    }
    printf("turns=%d reused=%d prefilled=%d failures=%d\n", turn, reusedTotal, prefilledTotal, failures);
    return failures == 0 ? 0 : 1;
}
