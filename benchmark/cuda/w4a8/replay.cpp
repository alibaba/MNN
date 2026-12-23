#include <llm/llm.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

using MNN::Transformer::Llm;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s config.json new-logits.bin\n", argv[0]);
        return 1;
    }
    unsetenv("PP_W4_PREFILL");
    std::unique_ptr<Llm, decltype(&Llm::destroy)> model(Llm::createLLM(argv[1]), Llm::destroy);
    if (!model ||
        !model->set_config(
            R"({"sampler_type":"greedy","ignore_eos":true,"async":false,"dynamic_option":8,"attention_mode":8})") ||
        !model->load())
        return 1;
    std::unique_ptr<FILE, int (*)(FILE*)> output(std::fopen(argv[2], "wbx"), std::fclose);
    if (!output)
        return 1;
    size_t vocab = 0;
    for (int prompt = 0; prompt < 2; ++prompt) {
        model->reset();
        model->generate_init(nullptr, "\n");
        std::vector<int> ids(512, 16);
        if (prompt) {
            for (int i = 0; i < 512; ++i)
                ids[i] = 100 + (i * 997 + 171) % 15000;
        }
        for (int step = 0; step <= 64; ++step) {
            if (step == 0)
                setenv("PP_W4_PREFILL", "1", 1);
            else
                unsetenv("PP_W4_PREFILL");
            auto result = model->forward(ids, step == 0);
            if (!result.get() || !result->getInfo() || result->getInfo()->size <= 0)
                return 1;
            const size_t count = result->getInfo()->size;
            if (!vocab)
                vocab = count;
            if (count != vocab)
                return 1;
            const float* logits = result->readMap<float>();
            if (!logits)
                return 1;
            for (size_t i = 0; i < count; ++i) {
                if (!std::isfinite(logits[i]))
                    return 1;
            }
            if (std::fwrite(logits, sizeof(float), count, output.get()) != count)
                return 1;
            ids.assign(1, 100 + (step * 997 + 171) % 15000);
        }
    }
    return std::fclose(output.release()) == 0 ? 0 : 1;
}
