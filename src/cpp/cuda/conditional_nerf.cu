#include "conditional_nerf.h"
#include <curand_kernel.h>
#include <cmath>

namespace nerstudio {

__global__ void apply_density_season_kernel(float* density_grid, int res, int total,
                                             float leaf_density, float density_scale_winter,
                                             float density_scale_summer, float season_blend) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    float density = density_grid[idx];
    float scale = density_scale_winter + (density_scale_summer - density_scale_winter) * season_blend;
    float mod_density = density * (0.3f + 0.7f * scale * leaf_density);

    density_grid[idx] = max(0.0f, mod_density);
}

__global__ void apply_color_season_kernel(float* rgb_grid, int res, int total,
                                           float color_shift_r, float color_shift_g, float color_shift_b,
                                           float blend) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    float r = rgb_grid[idx * 3 + 0];
    float g = rgb_grid[idx * 3 + 1];
    float b = rgb_grid[idx * 3 + 2];

    r += color_shift_r * blend;
    g += color_shift_g * blend;
    b += color_shift_b * blend;

    rgb_grid[idx * 3 + 0] = max(0.0f, min(1.0f, r));
    rgb_grid[idx * 3 + 1] = max(0.0f, min(1.0f, g));
    rgb_grid[idx * 3 + 2] = max(0.0f, min(1.0f, b));
}

__global__ void apply_snow_displacement_kernel(float* density_grid, int res, int total,
                                                const AABB aabb, float snow_height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int iz = idx / (res * res);
    int iy = (idx / res) % res;
    int ix = idx % res;

    float range_y = aabb.max_y - aabb.min_y;
    float gy = (float)iy / (res - 1);
    float world_y = aabb.min_y + gy * range_y;

    float snow_y = aabb.min_y + snow_height;

    if (world_y <= snow_y) {
        density_grid[idx] = max(density_grid[idx], 0.8f);
    }
}

__global__ void encode_condition_kernel(const float* cond_raw, int cond_dim,
                                         float* output, int output_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_dim) return;

    if (idx < cond_dim) {
        output[idx] = cond_raw[idx];
    } else {
        output[idx] = 0.0f;
    }
}

ConditionalNeRF::ConditionalNeRF(const ConditionalNeRFConfig& config) : config_(config) {
    memset(&current_condition_, 0, sizeof(ConditionEncoding));
    current_condition_.hour_sin = 0.0f;
    current_condition_.hour_cos = 1.0f;
    current_condition_.season_onehot[1] = 1.0f;
    current_condition_.weather_onehot[0] = 1.0f;
    current_condition_.leaf_density = 1.0f;
}

ConditionalNeRF::~ConditionalNeRF() {
    if (condition_params_) cudaFree(condition_params_);
    if (condition_hidden_) cudaFree(condition_hidden_);
    if (tmp_density_mod_) cudaFree(tmp_density_mod_);
    if (rand_states_) cudaFree(rand_states_);
}

void ConditionalNeRF::init() {
    int cond_dim = config_.condition_dim;
    cudaMalloc(&condition_params_, cond_dim * sizeof(float));
    cudaMalloc(&condition_hidden_, config_.condition_mlp_hidden_dim * sizeof(float));
    cudaMemset(condition_params_, 0, cond_dim * sizeof(float));
    cudaMemset(condition_hidden_, 0, config_.condition_mlp_hidden_dim * sizeof(float));
    cudaMalloc(&rand_states_, 256 * sizeof(curandState));
}

void ConditionalNeRF::set_condition(const ConditionEncoding& cond) {
    current_condition_ = cond;
}

void ConditionalNeRF::encode_condition(float* output, cudaStream_t stream) {
    float host_cond[ConditionEncoding::CONDITION_DIM];
    host_cond[0] = current_condition_.hour_sin;
    host_cond[1] = current_condition_.hour_cos;
    for (int i = 0; i < 4; i++) host_cond[2 + i] = current_condition_.season_onehot[i];
    for (int i = 0; i < 4; i++) host_cond[6 + i] = current_condition_.weather_onehot[i];
    host_cond[10] = current_condition_.leaf_density;
    host_cond[11] = current_condition_.wetness;
    host_cond[12] = current_condition_.fog_density;
    host_cond[13] = current_condition_.cloud_opacity;

    cudaMemcpyAsync(output, host_cond, ConditionEncoding::CONDITION_DIM * sizeof(float),
                     cudaMemcpyHostToDevice, stream);
}

void ConditionalNeRF::apply_density_modification(float* density_grid, int resolution,
                                                   cudaStream_t stream) {
    int total = resolution * resolution * resolution;
    dim3 block(256);
    dim3 grid((total + block.x - 1) / block.x);

    float season_blend = 0.0f;
    if (current_condition_.season_onehot[0] > 0.5f) season_blend = 0.5f;
    else if (current_condition_.season_onehot[1] > 0.5f) season_blend = 1.0f;
    else if (current_condition_.season_onehot[2] > 0.5f) season_blend = 0.3f;
    else if (current_condition_.season_onehot[3] > 0.5f) season_blend = 0.0f;

    apply_density_season_kernel<<<grid, block, 0, stream>>>(
        density_grid, resolution, total,
        current_condition_.leaf_density,
        config_.density_scale_winter,
        config_.density_scale_summer,
        season_blend
    );
}

void ConditionalNeRF::apply_color_modification(float* rgb_grid, int resolution,
                                                 cudaStream_t stream) {
    int total = resolution * resolution * resolution;
    dim3 block(256);
    dim3 grid((total + block.x - 1) / block.x);

    float autumn_blend = current_condition_.season_onehot[2];

    apply_color_season_kernel<<<grid, block, 0, stream>>>(
        rgb_grid, resolution, total,
        config_.color_shift_autumn[0],
        config_.color_shift_autumn[1],
        config_.color_shift_autumn[2],
        autumn_blend
    );
}

void ConditionalNeRF::apply_snow_displacement(float* density_grid, int resolution,
                                                const AABB& aabb, float snow_height,
                                                cudaStream_t stream) {
    if (snow_height <= 0.001f) return;

    int total = resolution * resolution * resolution;
    dim3 block(256);
    dim3 grid((total + block.x - 1) / block.x);

    apply_snow_displacement_kernel<<<grid, block, 0, stream>>>(
        density_grid, resolution, total, aabb, snow_height
    );
}

}
