#pragma once
#include <cuda_runtime.h>
#include <vector>

namespace nerstudio {

struct MLPConfig {
    int input_dim = 32;
    int hidden_dim = 64;
    int num_hidden_layers = 2;
    int output_dim_rgb = 3;
    int output_dim_density = 1;
    int output_dim_semantic = 0;
    bool use_semantic = false;
};

class MLPNetwork {
public:
    MLPNetwork(const MLPConfig& config);
    ~MLPNetwork();

    void init();

    void forward(const float* input, int batch_size,
                  float* rgb_output, float* density_output,
                  float* semantic_output,
                  cudaStream_t stream);

    void backward(const float* dL_drgb, const float* dL_ddensity,
                   const float* dL_dsemantic, const float* input,
                   int batch_size, float* dL_dinput, cudaStream_t stream);

    float* params() const { return params_; }
    float* gradients() const { return gradients_; }
    int params_count() const { return params_count_; }

private:
    MLPConfig config_;
    float* params_ = nullptr;
    float* gradients_ = nullptr;
    float* intermediate_ = nullptr;
    int params_count_ = 0;
};

}
