#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
#include <memory>

namespace nerstudio {

struct HashGridConfig {
    int num_levels = 16;
    int level_dim = 2;
    int base_resolution = 16;
    float log2_hashmap_size = 19;
    float per_level_scale = 1.4472692012329102f;
};

struct alignas(16) struct AABB {
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;
};

class HashGridEncoding {
public:
    HashGridEncoding(const HashGridConfig& config);
    ~HashGridEncoding();

    void init(const AABB& aabb);
    void encode(const float* positions, int num_points, float* output, cudaStream_t stream);
    void backward(const float* dL_doutput, const float* positions, int num_points, float* dL_dparams, cudaStream_t stream);
    void backward_input(const float* dL_doutput, const float* positions, int num_points, float* dL_dinput, cudaStream_t stream);

    float* params() const { return params_; }
    float* gradients() const { return gradients_; }
    int params_count() const { return params_count_; }
    int output_dim() const { return output_dim_; }

private:
    HashGridConfig config_;
    AABB aabb_;
    float* params_ = nullptr;
    float* gradients_ = nullptr;
    float* offsets_ = nullptr;
    int params_count_ = 0;
    int output_dim_ = 0;
};

}
