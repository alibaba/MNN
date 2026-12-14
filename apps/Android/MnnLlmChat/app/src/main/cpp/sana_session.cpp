#include "sana_session.h"
#include <cstdint>
#include <future>
#include <unistd.h>
#include "mls_log.h"

namespace mls {

bool SanaSession::deviceSupportsResidentMode() {
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page_size <= 0) {
        return false;
    }
    const uint64_t total_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    // Keep Diffusion resident across consecutive edits on >= 10 GB devices; serialize on <= 8 GB devices.
    return total_bytes >= (10ULL * 1000ULL * 1000ULL * 1000ULL);
}

SanaSession::SanaSession(std::string resource_path,
                         int memory_mode,
                         int backend_type,
                         int width,
                         int height,
                         int grid_size,
                         std::string cache_dir)
    : resource_path_(std::move(resource_path)),
      cache_dir_(std::move(cache_dir)),
      memory_mode_(memory_mode),
      effective_memory_mode_(memory_mode),
      backend_type_(backend_type),
      width_(width),
      height_(height),
      grid_size_(grid_size) {
    keep_resident_ = (memory_mode_ == 1) || (memory_mode_ != 0 && deviceSupportsResidentMode());
    if (keep_resident_) {
        effective_memory_mode_ = 1;
    }
}

SanaSession::~SanaSession() {
    diffusion_.reset();
    sana_llm_.reset();
}

void SanaSession::Load() {
    if (!sana_llm_) {
        sana_llm_ = std::make_unique<SanaLlm>(resource_path_ + "/llm", cache_dir_);
    }
    if (keep_resident_ && !diffusion_) {
        diffusion_.reset(Diffusion::createDiffusion(
            resource_path_, SANA_DIFFUSION, static_cast<MNNForwardType>(backend_type_), effective_memory_mode_));
        if (auto* sana_diff = static_cast<SanaDiffusion*>(diffusion_.get())) {
            sana_diff->setCacheDir(cache_dir_);
        }
        if (diffusion_) {
            diffusion_->load();
        }
    }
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
    if (!sana_llm_) {
        sana_llm_ = std::make_unique<SanaLlm>(resource_path_ + "/llm", cache_dir_);
    }

    VARP llm_out;
    if (keep_resident_) {
        const bool need_diff_load = (diffusion_ == nullptr);
        const bool cached_prompt = sana_llm_->hasCached(prompt, use_cfg, "");
        if (need_diff_load && !cached_prompt) {
            // Overlap CPU LLM prompt encoding with GPU Diffusion module initialization on cold run.
            auto llm_future = std::async(std::launch::async, [&]() {
                return use_cfg ? sana_llm_->process(prompt, true, "") : sana_llm_->process(prompt, false);
            });
            diffusion_.reset(Diffusion::createDiffusion(
                resource_path_, SANA_DIFFUSION, static_cast<MNNForwardType>(backend_type_), effective_memory_mode_));
            if (auto* sana_diff = static_cast<SanaDiffusion*>(diffusion_.get())) {
                sana_diff->setCacheDir(cache_dir_);
            }
            bool diff_ok = diffusion_ && diffusion_->load();
            llm_out = llm_future.get();
            if (!diff_ok || llm_out.get() == nullptr) {
                return false;
            }
        } else {
            llm_out = use_cfg ? sana_llm_->process(prompt, true, "") : sana_llm_->process(prompt, false);
            if (llm_out.get() == nullptr) {
                return false;
            }
            if (!diffusion_) {
                diffusion_.reset(Diffusion::createDiffusion(
                    resource_path_, SANA_DIFFUSION, static_cast<MNNForwardType>(backend_type_), effective_memory_mode_));
                if (auto* sana_diff = static_cast<SanaDiffusion*>(diffusion_.get())) {
                    sana_diff->setCacheDir(cache_dir_);
                }
                if (!diffusion_ || !diffusion_->load()) {
                    return false;
                }
            }
        }
    } else {
        // Low-RAM (<10 GB) path: strictly serialize LLM and Diffusion lifecycles to minimize peak RSS.
        diffusion_.reset();
        llm_out = use_cfg ? sana_llm_->process(prompt, true, "") : sana_llm_->process(prompt, false);
        sana_llm_->releaseLlm();
        if (llm_out.get() == nullptr) {
            return false;
        }
        diffusion_.reset(Diffusion::createDiffusion(
            resource_path_, SANA_DIFFUSION, static_cast<MNNForwardType>(backend_type_), effective_memory_mode_));
        if (auto* sana_diff = static_cast<SanaDiffusion*>(diffusion_.get())) {
            sana_diff->setCacheDir(cache_dir_);
        }
        if (!diffusion_ || !diffusion_->load()) {
            llm_out = nullptr;
            diffusion_.reset();
            return false;
        }
    }

    const std::string mode = image_path.empty() ? "text2img" : "img2img";
    const bool success = diffusion_->run(
        llm_out, mode, image_path, output_path, width_, height_, steps, seed, use_cfg, cfg_scale, progressCallback);
    llm_out = nullptr;

    if (!keep_resident_) {
        diffusion_.reset();
    }
    if (!success) {
        MNN_ERROR("SanaSession::Run Diffusion::run() failed.");
        return false;
    }
    if (progressCallback) {
        progressCallback(100);
    }
    return true;
}

} // namespace mls
