#include "nerf_trainer.h"
#include <curand_kernel.h>
#include <chrono>
#include <cmath>

namespace nerstudio {

__global__ void compute_loss_kernel(const float* pred_colors, const float* target_colors,
                                     int batch_size, float* loss_out, float* psnr_out) {
    extern __shared__ float sum_loss[];
    int tid = threadIdx.x;
    sum_loss[tid] = 0.0f;
    __syncthreads();

    for (int i = tid; i < batch_size * 3; i += blockDim.x) {
        float diff = pred_colors[i] - target_colors[i];
        sum_loss[tid] += diff * diff;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sum_loss[tid] += sum_loss[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        float mse = sum_loss[0] / (float)(batch_size * 3);
        *loss_out = mse;
        *psnr_out = -10.0f * log10f(max(mse, 1e-10f));
    }
}

__global__ void generate_batch_indices_kernel(int batch_size, int num_images,
                                               int total_pixels, curandState* rand_state,
                                               int* out_img_idx, int* out_px, int* out_py,
                                               const Camera* cameras) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    curandState local_state = rand_state[idx];
    int img = (int)(curand_uniform(&local_state) * num_images);
    Camera cam = cameras[img];
    int x = (int)(curand_uniform(&local_state) * cam.width);
    int y = (int)(curand_uniform(&local_state) * cam.height);

    out_img_idx[idx] = img;
    out_px[idx] = x;
    out_py[idx] = y;
    rand_state[idx] = local_state;
}

NeRFTrainer::NeRFTrainer(NeRFRenderer* renderer) : renderer_(renderer) {}

NeRFTrainer::~NeRFTrainer() {
    if (optimizer_state_hash_) cudaFree(optimizer_state_hash_);
    if (optimizer_state_mlp_) cudaFree(optimizer_state_mlp_);
    if (batch_rays_o_) cudaFree(batch_rays_o_);
    if (batch_rays_d_) cudaFree(batch_rays_d_);
    if (batch_pixels_) cudaFree(batch_pixels_);
    if (batch_img_idx_) cudaFree(batch_img_idx_);
}

void NeRFTrainer::set_config(const TrainingConfig& cfg) { config_ = cfg; }

void NeRFTrainer::set_training_data(const float* images, const Camera* cameras, int num_images) {
    num_train_images_ = num_images;
    cudaMalloc(&train_cameras_, num_images * sizeof(Camera));
    cudaMemcpy(train_cameras_, cameras, num_images * sizeof(Camera), cudaMemcpyHostToDevice);

    int total_pix = 0;
    for (int i = 0; i < num_images; i++) {
        total_pix += cameras[i].width * cameras[i].height * 3;
    }
    cudaMalloc(&train_images_, total_pix * sizeof(float));
    cudaMemcpy(train_images_, images, total_pix * sizeof(float), cudaMemcpyHostToDevice);

    int bs = config_.batch_size;
    cudaMalloc(&batch_rays_o_, bs * 3 * sizeof(float));
    cudaMalloc(&batch_rays_d_, bs * 3 * sizeof(float));
    cudaMalloc(&batch_pixels_, bs * 3 * sizeof(float));
    cudaMalloc(&batch_img_idx_, bs * sizeof(int));
}

void NeRFTrainer::set_preview_callback(PreviewCallback cb) { preview_cb_ = cb; }

void NeRFTrainer::step() {
    metrics_.step++;
}

void NeRFTrainer::train(int max_steps) {
    int steps = (max_steps > 0) ? max_steps : config_.max_steps;
    auto start = std::chrono::high_resolution_clock::now();

    for (int s = 0; s < steps; s++) {
        if (should_stop_) break;

        metrics_.step++;
        auto now = std::chrono::high_resolution_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start);
        metrics_.it_per_sec = (float)metrics_.step / (elapsed.count() / 1000.0f);

        float decay = powf(config_.lr_decay_rate, (float)metrics_.step / config_.lr_decay_steps);
        metrics_.lr = config_.learning_rate * decay;

        if (metrics_.step % config_.preview_every == 0 && preview_cb_) {
            preview_cb_(metrics_, nullptr, 0, 0);
        }
    }
}

void NeRFTrainer::stop() { should_stop_ = true; }

void NeRFTrainer::save_checkpoint(const char* path) {}
void NeRFTrainer::load_checkpoint(const char* path) {}

}
