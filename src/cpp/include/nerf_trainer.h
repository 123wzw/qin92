#pragma once
#include "nerf_renderer.h"
#include <cuda_runtime.h>
#include <vector>
#include <functional>

namespace nerstudio {

struct TrainingConfig {
    int batch_size = 4096;
    float learning_rate = 1e-2f;
    float lr_decay_rate = 0.33f;
    float lr_decay_steps = 100000;
    int max_steps = 200000;
    int preview_every = 1000;
    int save_every = 5000;
    float lambda_sparsity = 1e-10f;
    float lambda_distortion = 0.005f;
};

struct TrainingMetrics {
    int step = 0;
    float loss = 0.0f;
    float psnr = 0.0f;
    float psnr_ema = 0.0f;
    float lr = 0.0f;
    float it_per_sec = 0.0f;
};

using PreviewCallback = std::function<void(const TrainingMetrics&, const float* preview_image, int w, int h)>;

class NeRFTrainer {
public:
    NeRFTrainer(NeRFRenderer* renderer);
    ~NeRFTrainer();

    void set_config(const TrainingConfig& cfg);
    void set_training_data(const float* images, const Camera* cameras, int num_images);
    void set_preview_callback(PreviewCallback cb);

    void step();
    void train(int max_steps = -1);
    void stop();

    TrainingMetrics current_metrics() const { return metrics_; }
    void save_checkpoint(const char* path);
    void load_checkpoint(const char* path);

private:
    NeRFRenderer* renderer_;
    TrainingConfig config_;
    TrainingMetrics metrics_;
    PreviewCallback preview_cb_;
    bool should_stop_ = false;

    float* train_images_ = nullptr;
    Camera* train_cameras_ = nullptr;
    int num_train_images_ = 0;

    float* optimizer_state_hash_ = nullptr;
    float* optimizer_state_mlp_ = nullptr;

    float* batch_rays_o_ = nullptr;
    float* batch_rays_d_ = nullptr;
    float* batch_pixels_ = nullptr;
    int* batch_img_idx_ = nullptr;
};

}
