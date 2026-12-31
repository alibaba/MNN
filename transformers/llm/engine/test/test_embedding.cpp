//
//  test_embedding.cpp
//  MNN
//
//  Unit test for transformer Embedding models (BERT/BGE sentence embeddings):
//    1. load config/tokenizer/model, dim() > 0
//    2. txt_embedding: non-null, size == dim, L2 normalized (|norm - 1| < 1e-3)
//    3. determinism: repeated calls produce the same vector
//    4. similarity sanity: related sentences are closer than unrelated ones
//    5. max_length truncation (config "max_length" > 0): a long input yields the same
//       embedding as explicitly feeding the truncated ids (head max_length-1 + tail special token),
//       which matches HuggingFace tokenizer(..., truncation=True, max_length=N)
//    6. optional golden reference JSON (PyTorch output, e.g. tests/ref_output.json):
//         [{"text": "...", "ids": [...], "embedding": [...]}, ...]
//       checks token ids (after max_length truncation) and embedding cosine >= 0.98
//
//  Usage: test_embedding <config.json> [golden.json]
//
#include "llm/llm.hpp"
#include "jsonhpp/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace MNN::Transformer;
using json = nlohmann::json;

static int gFail = 0;

#define CHECK(cond, msg)                              \
    do {                                              \
        if (!(cond)) {                                \
            printf("FAIL: %s\n", msg);                \
            gFail++;                                  \
        } else {                                      \
            printf("ok: %s\n", msg);                  \
        }                                             \
    } while (0)

static std::string DirOf(const std::string& path) {
    auto pos = path.find_last_of("/\\");
    return pos == std::string::npos ? std::string() : path.substr(0, pos + 1);
}

static json ReadJsonFile(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        return json();
    }
    std::ostringstream oss;
    oss << f.rdbuf();
    auto j = json::parse(oss.str(), nullptr, false);
    return j.is_discarded() ? json() : j;
}

struct EmbedConfig {
    bool is_embedding = false;
    int max_length = 0;
};

static EmbedConfig LoadEmbedConfig(const std::string& config_path) {
    EmbedConfig out;
    json cfg = ReadJsonFile(config_path);
    if (cfg.is_object()) {
        out.is_embedding = cfg.value("is_embedding", false);
        out.max_length = cfg.value("max_length", 0);
        const std::string lc_name = cfg.value("llm_config", "llm_config.json");
        json lcfg = ReadJsonFile(DirOf(config_path) + lc_name);
        if (lcfg.is_object()) {
            out.is_embedding = lcfg.value("is_embedding", out.is_embedding);
            out.max_length = lcfg.value("max_length", out.max_length);
        }
    }
    return out;
}

static float Cosine(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) {
        return 0.0f;
    }
    return (float)(dot / (std::sqrt(na) * std::sqrt(nb)));
}

static float MaxAbsDiff(const float* a, const float* b, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static std::vector<float> CopyVar(MNN::Express::VARP var, int& size) {
    std::vector<float> out;
    if (var == nullptr || var->getInfo() == nullptr) {
        size = 0;
        return out;
    }
    size = (int)var->getInfo()->size;
    auto p = var->readMap<float>();
    if (p == nullptr) {
        size = 0;
        return out;
    }
    out.assign(p, p + size);
    return out;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printf("Usage: %s <config.json> [golden.json]\n", argv[0]);
        return 1;
    }
    const std::string config_path = argv[1];
    const std::string golden_path = argc > 2 ? argv[2] : "";
    const EmbedConfig cfg = LoadEmbedConfig(config_path);

    std::unique_ptr<Embedding> emb(Embedding::createEmbedding(config_path));
    const bool loaded = emb != nullptr && emb->getContext() != nullptr &&
                        emb->getContext()->status == LlmStatus::RUNNING;
    CHECK(loaded, "createEmbedding + load");
    if (!loaded) {
        printf("TEST_NAME_EMBEDDING: FAILED\n");
        return 1;
    }
    const int dim = emb->dim();
    CHECK(dim > 0, "dim() > 0");
    printf("info: dim=%d max_length=%d is_embedding=%d\n", dim, cfg.max_length, (int)cfg.is_embedding);

    // 2/3: basic output + determinism
    int n0 = 0;
    auto v0 = CopyVar(emb->txt_embedding("证明哥德巴赫猜想"), n0);
    CHECK(n0 == dim, "txt_embedding size == dim");
    double norm = 0.0;
    for (float x : v0) norm += (double)x * x;
    norm = std::sqrt(norm);
    printf("info: norm=%.6f\n", norm);
    CHECK(std::fabs(norm - 1.0) < 1e-3, "embedding is L2 normalized");
    int n0b = 0;
    auto v0b = CopyVar(emb->txt_embedding("证明哥德巴赫猜想"), n0b);
    CHECK(n0b == dim && MaxAbsDiff(v0.data(), v0b.data(), dim) < 1e-5f, "txt_embedding deterministic");

    // 4: similarity sanity (same texts as embedding_demo)
    int na = 0, nb = 0, nc = 0;
    auto va = CopyVar(emb->txt_embedding("在春暖花开的季节，走在樱花缤纷的道路上，人们纷纷拿出手机拍照留念。樱花树下，情侣手牵手享受着这绝美的春光。"), na);
    auto vb = CopyVar(emb->txt_embedding("春天到了，樱花树悄然绽放，吸引了众多游客前来观赏。小朋友们在花瓣飘落的树下玩耍，而恋人们则在这浪漫的景色中尽情享受二人世界。"), nb);
    auto vc = CopyVar(emb->txt_embedding("在炎热的夏日里，沙滩上的游客们穿着泳装享受着海水的清凉。孩子们在海边堆沙堡，大人们则在太阳伞下品尝冷饮，享受悠闲的时光。"), nc);
    const float cos_ab = Cosine(va.data(), vb.data(), dim);
    const float cos_ac = Cosine(va.data(), vc.data(), dim);
    printf("info: cos(spring,spring)=%.6f cos(spring,summer)=%.6f\n", cos_ab, cos_ac);
    CHECK(cos_ab > cos_ac && cos_ab > 0.7f, "related sentences are closer than unrelated ones");

    // 5: max_length truncation equivalence
    if (cfg.max_length > 1) {
        std::string long_text;
        for (int i = 0; i < 20; ++i) {
            long_text += "这是一段很长的文本用于测试分词和截断";
        }
        auto ids = emb->tokenizer_encode(emb->apply_chat_template(long_text));
        CHECK((int)ids.size() > cfg.max_length, "long text exceeds max_length");
        std::vector<int> trunc(ids.begin(), ids.begin() + (cfg.max_length - 1));
        trunc.push_back(ids.back());
        int n1 = 0, n2 = 0;
        auto v1 = CopyVar(emb->ids_embedding(ids), n1);
        auto v2 = CopyVar(emb->ids_embedding(trunc), n2);
        const float c = (n1 == dim && n2 == dim) ? Cosine(v1.data(), v2.data(), dim) : 0.0f;
        const float d = (n1 == dim && n2 == dim) ? MaxAbsDiff(v1.data(), v2.data(), dim) : 1.0f;
        printf("info: truncation raw_ids=%zu trunc_ids=%zu cos=%.6f maxdiff=%.6f\n", ids.size(), trunc.size(), c, d);
        CHECK(c > 0.99999f && d < 1e-4f, "max_length truncation matches explicit truncated ids");
    } else {
        printf("info: max_length not configured, skip truncation test\n");
    }

    // 6: optional golden comparison
    if (!golden_path.empty()) {
        json golden = ReadJsonFile(golden_path);
        CHECK(golden.is_array() && !golden.empty(), "golden JSON loaded");
        if (golden.is_array() && !golden.empty()) {
            float min_cos = 1.0f, max_diff = 0.0f;
            int id_ok = 0, n_items = (int)golden.size();
            for (const auto& item : golden) {
                if (!item.is_object() || !item.contains("text")) continue;
                std::string text = item["text"].get<std::string>();
                auto ids = emb->tokenizer_encode(emb->apply_chat_template(text));
                if (cfg.max_length > 1 && (int)ids.size() > cfg.max_length) {
                    std::vector<int> trunc(ids.begin(), ids.begin() + (cfg.max_length - 1));
                    trunc.push_back(ids.back());
                    ids.swap(trunc);
                }
                if (item.contains("ids")) {
                    auto exp_ids = item["ids"].get<std::vector<int>>();
                    if (exp_ids == ids) {
                        id_ok++;
                    } else {
                        printf("  id mismatch: text=%.24s got=%zu exp=%zu\n", text.c_str(), ids.size(), exp_ids.size());
                    }
                }
                int nv = 0;
                auto vec = CopyVar(emb->ids_embedding(ids), nv);
                auto exp = item["embedding"].get<std::vector<float>>();
                if (nv != dim || (int)exp.size() != dim) {
                    continue;
                }
                const float c = Cosine(vec.data(), exp.data(), dim);
                const float d = MaxAbsDiff(vec.data(), exp.data(), dim);
                if (c < min_cos) min_cos = c;
                if (d > max_diff) max_diff = d;
            }
            printf("info: golden items=%d id_exact=%d/%d cos_min=%.6f maxdiff_max=%.6f\n",
                   n_items, id_ok, n_items, min_cos, max_diff);
            CHECK(id_ok == n_items, "golden token ids match HuggingFace tokenizer");
            CHECK(min_cos >= 0.98f, "golden embedding cosine >= 0.98");
        }
    }

    if (gFail != 0) {
        printf("TEST_NAME_EMBEDDING: FAILED (%d)\n", gFail);
        return 1;
    }
    printf("TEST_NAME_EMBEDDING: PASSED\n");
    return 0;
}
