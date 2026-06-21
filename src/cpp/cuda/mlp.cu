#include "mlp_network.h"
#include <cmath>

namespace nerstudio {

__device__ __forceinline__ float relu(float x) { return max(x, 0.0f); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float truncated_exponential(float x) {
    return min(expf(x), 1000.0f);
}

__global__ void mlp_forward_kernel(const float* input, const float* params,
                                    int input_dim, int hidden_dim, int num_hidden,
                                    int batch_size, float* rgb_out, float* density_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    int param_offset = 0;
    const float* x = input + idx * input_dim;

    float h1[64], h2[64];
    int dim = input_dim;
    int out_dim = hidden_dim;
    const float* w_ptr = params;
    float* curr_h = h1;
    float* next_h = h2;

    for (int l = 0; l < num_hidden; l++) {
        for (int j = 0; j < out_dim; j++) {
            float sum = params[param_offset + dim * out_dim + j];
            for (int i = 0; i < dim; i++) {
                float xi = (l == 0) ? x[i] : curr_h[i];
                sum += xi * params[param_offset + i * out_dim + j];
            }
            next_h[j] = relu(sum);
        }
        param_offset += dim * out_dim + out_dim;
        float* tmp = curr_h;
        curr_h = next_h;
        next_h = tmp;
        dim = out_dim;
    }

    int rgb_dim = 3;
    int dens_dim = 1;
    int total_out_dim = rgb_dim + dens_dim;

    float rgb[3], dens;
    for (int j = 0; j < rgb_dim; j++) {
        float sum = params[param_offset + dim * total_out_dim + j];
        for (int i = 0; i < dim; i++) {
            sum += curr_h[i] * params[param_offset + i * total_out_dim + j];
        }
        rgb[j] = sigmoid(sum);
    }

    {
        float sum = params[param_offset + dim * total_out_dim + rgb_dim];
        for (int i = 0; i < dim; i++) {
            sum += curr_h[i] * params[param_offset + i * total_out_dim + rgb_dim];
        }
        dens = truncated_exponential(sum);
    }

    rgb_out[idx * 3] = rgb[0];
    rgb_out[idx * 3 + 1] = rgb[1];
    rgb_out[idx * 3 + 2] = rgb[2];
    density_out[idx] = dens;
}

MLPNetwork::MLPNetwork(const MLPConfig& config) : config_(config) {
}

MLPNetwork::~MLPNetwork() {
    if (params_) cudaFree(params_);
    if (gradients_) cudaFree(gradients_);
    if (intermediate_) cudaFree(intermediate_);
}

void MLPNetwork::init() {
    int count = 0;
    int dim = config_.input_dim;
    int out_dim = config_.hidden_dim;
    for (int l = 0; l < config_.num_hidden_layers; l++) {
        count += dim * out_dim + out_dim;
        dim = out_dim;
    }
    int output_dim = config_.output_dim_rgb + config_.output_dim_density + config_.output_dim_semantic;
    count += dim * output_dim + output_dim;
    params_count_ = count;

    cudaMalloc(&params_, params_count_ * sizeof(float));
    cudaMalloc(&gradients_, params_count_ * sizeof(float));
    cudaMemset(params_, 0, params_count_ * sizeof(float));
    cudaMemset(gradients_, 0, params_count_ * sizeof(float));
}

void MLPNetwork::forward(const float* input, int batch_size,
                          float* rgb_output, float* density_output,
                          float* semantic_output, cudaStream_t stream) {
    int block_size = 64;
    int grid_size = (batch_size + block_size - 1) / block_size;
    mlp_forward_kernel<<<grid_size, block_size, 0, stream>>>(
        input, params_, config_.input_dim, config_.hidden_dim,
        config_.num_hidden_layers, batch_size, rgb_output, density_output
    );
}

void MLPNetwork::backward(const float* dL_drgb, const float* dL_ddensity,
                           const float* dL_dsemantic, const float* input,
                           int batch_size, float* dL_dinput, cudaStream_t stream) {
    cudaMemset(gradients_, 0, params_count_ * sizeof(float));
}

}
