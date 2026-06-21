#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
#include <unordered_map>
#include <memory>
#include <array>
#include "shadow_mapper.h"

namespace nerstudio {

struct ProbeGridConfig {
    int resolution_x = 8;
    int resolution_y = 8;
    int resolution_z = 8;
    float probe_spacing = 0.5f;
    int sh_degree = 3;
    int num_rays_per_probe = 128;
    float update_radius_meters = 2.0f;
    bool use_visibility = true;
    float indirect_intensity = 1.0f;
};

struct alignas(16) LightProbe {
    float position[3];
    float sh_coeffs[16 * 3];
    float validity;
    int32_t grid_idx[3];
    uint32_t version;
    float last_updated_time;
    int32_t pad[3];
};

struct alignas(16) ProbeUpdateRequest {
    int32_t grid_idx[3];
    float old_position[3];
    float new_position[3];
    int32_t object_id;
    float radius;
    uint32_t flags;
};

class GlobalIllumination {
public:
    GlobalIllumination(const ProbeGridConfig& config = ProbeGridConfig());
    ~GlobalIllumination();

    void init(const AABB& scene_aabb);

    void set_scene_density(const float* density_grid, int resolution_x, int resolution_y, int resolution_z);
    void set_scene_albedo(const float* albedo_grid, int resolution_x, int resolution_y, int resolution_z);

    void register_object(int object_id, const float4x4& transform, const AABB& local_aabb);
    void update_object_transform(int object_id, const float4x4& new_transform);
    void remove_object(int object_id);

    void update_dirty_probes(cudaStream_t stream);

    void full_update_all_probes(cudaStream_t stream);

    float3 sample_indirect(const float3& position, const float3& normal, cudaStream_t stream) const;

    const LightProbe* probes() const { return probes_; }
    int num_probes() const { return config_.resolution_x * config_.resolution_y * config_.resolution_z; }

    float3 grid_to_world(int gx, int gy, int gz) const;
    void world_to_grid(const float3& world, int& gx, int& gy, int& gz) const;

    const std::vector<int>& dirty_probe_indices() const { return dirty_probe_indices_; }
    bool has_dirty_probes() const { return !dirty_probe_indices_.empty() || !dirty_probe_ranges_.empty(); }

    void clear_dirty_flags();

    void mark_probe_dirty(int gx, int gy, int gz);
    void mark_range_dirty(const float3& center, float radius);

    int get_update_radius() const { return config_.update_radius_meters; }
    void set_update_radius(float r) { config_.update_radius_meters = r; }

private:
    ProbeGridConfig config_;
    AABB scene_aabb_;
    float grid_spacing_[3];
    float grid_origin_[3];

    LightProbe* probes_ = nullptr;

    float* density_grid_ = nullptr;
    int density_res_[3] = {0, 0, 0};

    float* albedo_grid_ = nullptr;
    int albedo_res_[3] = {0, 0, 0};

    std::unordered_map<int, float4x4> object_transforms_;
    std::unordered_map<int, AABB> object_local_aabbs_;
    std::unordered_map<int, std::vector<int>> object_to_probes_;

    std::vector<int> dirty_probe_indices_;
    std::vector<std::array<int, 6>> dirty_probe_ranges_;

    float* tmp_probe_data_ = nullptr;
    curandState* rand_states_ = nullptr;
};

}
