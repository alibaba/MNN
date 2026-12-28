#include "sana_session.h"
#include <MNN/expr/ExprCreator.hpp>
#include <cstring>
#include <unistd.h>
#include "mls_log.h"

namespace mls {

SanaSession::SanaSession(std::string resource_path, int memory_mode, int backend_type, int width, int height,
                         int grid_size)
    : resource_path_(std::move(resource_path)),
      memory_mode_(memory_mode),
      backend_type_(backend_type),
      width_(width),
      height_(height),
      grid_size_(grid_size) {}

SanaSession::~SanaSession() {
    diffusion_.reset();
    sana_llm_.reset();
}

void SanaSession::Load() {
    // Defer heavy loading to Run() so LLM and Diffusion never overlap in memory.
    loaded_ = true;
}

bool SanaSession::Run(const std::string& prompt,
                      const std::string& image_path,
                      const std::string& output_path,
                      int steps,
                      int seed,
                      bool use_cfg,
                      float cfg_scale,
                      const std::function<void(int)>& progressCallback) {
    last_error_.clear();
    diffusion_.reset();
    sana_llm_.reset();

    if (!image_path.empty() && access(image_path.c_str(), R_OK) != 0) {
        last_error_ = "Input image file is missing or unreadable: " + image_path;
        MNN_ERROR("%s", last_error_.c_str());
        return false;
    }

    sana_llm_ = std::make_unique<SanaLlm>(resource_path_ + "/llm");
    VARP llm_out = use_cfg ? sana_llm_->process(prompt, true, "") : sana_llm_->process(prompt, false);
    if (llm_out.get() == nullptr) {
        sana_llm_.reset();
        last_error_ = "Sana LLM feature extraction failed";
        MNN_ERROR("%s", last_error_.c_str());
        return false;
    }

    // Materialize LLM features into a standalone tensor and release SanaLlm before loading Diffusion.
    const auto* info = llm_out->getInfo();
    const void* src = info ? llm_out->readMap<void>() : nullptr;
    if (!info || !src || info->size <= 0 || info->type.bytes() == 0) {
        if (src) {
            llm_out->unMap();
        }
        llm_out = nullptr;
        sana_llm_.reset();
        last_error_ = "Sana LLM returned an invalid feature tensor";
        MNN_ERROR("%s", last_error_.c_str());
        return false;
    }
    const size_t bytes = static_cast<size_t>(info->size) * info->type.bytes();
    VARP standalone = MNN::Express::_Input(info->dim, info->order, info->type);
    void* dst = standalone.get() ? standalone->writeMap<void>() : nullptr;
    if (!dst) {
        llm_out->unMap();
        llm_out = nullptr;
        sana_llm_.reset();
        last_error_ = "Failed to allocate standalone feature tensor (insufficient memory)";
        MNN_ERROR("%s", last_error_.c_str());
        return false;
    }
    std::memcpy(dst, src, bytes);
    llm_out->unMap();
    standalone->unMap();
    standalone.fix(MNN::Express::VARP::CONSTANT);
    llm_out = standalone;
    standalone = nullptr;
    sana_llm_.reset();

    diffusion_.reset(
        Diffusion::createDiffusion(resource_path_, (DiffusionModelType)2, (MNNForwardType)backend_type_, memory_mode_));
    if (!diffusion_ || !diffusion_->load()) {
        llm_out = nullptr;
        diffusion_.reset();
        last_error_ = "Sana diffusion model load failed (check free memory or switch backend to CPU)";
        MNN_ERROR("%s", last_error_.c_str());
        return false;
    }

    const std::string mode = image_path.empty() ? "text2img" : "img2img";
    const bool success = diffusion_->run(llm_out, mode, image_path, output_path, width_, height_, steps, seed, use_cfg,
                                         cfg_scale, progressCallback);
    llm_out = nullptr;
    diffusion_.reset();
    if (!success) {
        last_error_ = "Sana diffusion generation failed";
        MNN_ERROR("%s (mode=%s, backend=%d, mem=%d)", last_error_.c_str(), mode.c_str(), backend_type_, memory_mode_);
        return false;
    }
    progressCallback(100);
    return true;
}

} // namespace mls
