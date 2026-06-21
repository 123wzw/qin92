#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
#include <unordered_map>
#include <memory>

namespace nerstudio {

struct ShadowMapConfig {
    int resolution = 2048;
    int num_cascades = 4;
    float cascade_split_log_weight = 0.95f;
    float max_shadow_distance = 50.0f;
    float bias = 0.0005f;
    float normal_bias = 0.01f;
    int pcf_kernel_size = 3;
    bool soft_shadows = true;
    float soft_shadow_radius = 0.001f;
};

struct alignas(16) ShadowLight {
    float position[3];
    float intensity;
    float direction[3];
    float radius;
    float color[3];
    int type;
};

class ShadowMapper {
public:
    ShadowMapper(const ShadowMapConfig& config = ShadowMapConfig());
    ~ShadowMapper();

    void init(const AABB& scene_aabb);

    void mark_dirty(int object_id);
    void mark_all_dirty();
    bool is_dirty() const { return any_dirty_; }

    void render_shadow_maps(const std::vector<ShadowLight>& lights,
                             const std::vector<int>& object_ids,
                             const std::vector<float4x4>& object_transforms,
                             const float* density_grid,
                             int density_grid_res,
                             cudaStream_t stream);

    float sample_shadow(int light_idx, const float3& world_pos,
                       const float3& normal, cudaStream_t stream) const;

    float* get_depth_map(int light_idx, int cascade) const;
    float4x4 get_light_view_proj(int light_idx, int cascade) const;

    void update_object_transform(int object_id, const float4x4& transform);

    int num_shadow_maps() const { return (int)depth_maps_.size(); }

    const std::vector<int>& dirty_objects() const { return dirty_objects_; }
    void clear_dirty() { dirty_objects_.clear(); any_dirty_ = false; }

private:
    ShadowMapConfig config_;
    AABB scene_aabb_;

    std::vector<float*> depth_maps_;
    std::vector<float4x4> light_view_proj_;

    std::unordered_map<int, float4x4> object_transforms_;
    std::unordered_map<int, uint64_t> object_transform_versions_;
    std::vector<int> dirty_objects_;
    std::vector<int> dirty_cascades_;
    bool any_dirty_ = true;
    uint64_t current_version_ = 0;

    float* tmp_depths_ = nullptr;
    float* tmp_positions_ = nullptr;
};

struct alignas(16) float4x4 {
    float m[16];

    __host__ __device__ static float4x4 identity() {
        float4x4 r = {};
        r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
        return r;
    }

    __host__ __device__ float4x4 operator*(const float4x4& other) const {
        float4x4 r = {};
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                float sum = 0.0f;
                for (int k = 0; k < 4; k++) {
                    sum += m[i * 4 + k] * other.m[k * 4 + j];
                }
                r.m[i * 4 + j] = sum;
            }
        }
        return r;
    }

    __host__ __device__ float3 transform_point(const float3& p) const {
        return make_float3(
            m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
            m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
            m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]
        );
    }

    __host__ __device__ float3 transform_vector(const float3& v) const {
        return make_float3(
            m[0] * v.x + m[1] * v.y + m[2] * v.z,
            m[4] * v.x + m[5] * v.y + m[6] * v.z,
            m[8] * v.x + m[9] * v.y + m[10] * v.z
        );
    }
};

}
