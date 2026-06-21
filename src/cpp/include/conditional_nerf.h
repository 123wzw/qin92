#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include "hash_grid.h"
#include "mlp_network.h"

namespace nerstudio {

struct ConditionEncoding {
    static const int CONDITION_DIM = 14;
    float hour_sin;
    float hour_cos;
    float season_onehot[4];
    float weather_onehot[4];
    float leaf_density;
    float wetness;
    float fog_density;
    float cloud_opacity;
};

struct ConditionalNeRFConfig {
    int condition_dim = ConditionEncoding::CONDITION_DIM;
    int condition_mlp_hidden_dim = 32;
    int condition_mlp_layers = 2;
    bool use_season_condition = true;
    bool use_weather_condition = true;
    bool use_time_condition = true;
    float density_scale_winter = 0.3f;
    float density_scale_summer = 1.0f;
    float color_shift_autumn[3] = {0.15f, -0.1f, -0.1f};
    float snow_displacement = 0.0f;
};

class ConditionalNeRF {
public:
    ConditionalNeRF(const ConditionalNeRFConfig& config = ConditionalNeRFConfig());
    ~ConditionalNeRF();

    void init();

    void set_condition(const ConditionEncoding& cond);
    ConditionEncoding get_condition() const { return current_condition_; }

    void encode_condition(float* output, cudaStream_t stream);

    void apply_density_modification(float* density_grid, int resolution, cudaStream_t stream);
    void apply_color_modification(float* rgb_grid, int resolution, cudaStream_t stream);
    void apply_snow_displacement(float* density_grid, int resolution,
                                  const AABB& aabb, float snow_height, cudaStream_t stream);

    float* condition_params() const { return condition_params_; }
    int condition_dim() const { return ConditionalNeRFConfig::CONDITION_DIM; }

    void get_density_scale_range(float& min_scale, float& max_scale) const {
        min_scale = config_.density_scale_winter;
        max_scale = config_.density_scale_summer;
    }

private:
    ConditionalNeRFConfig config_;
    ConditionEncoding current_condition_;
    float* condition_params_ = nullptr;
    float* condition_hidden_ = nullptr;
    float* tmp_density_mod_ = nullptr;
    curandState* rand_states_ = nullptr;
};

}
