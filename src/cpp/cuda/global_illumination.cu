#include "global_illumination.h"
#include "hash_grid.h"
#include <curand_kernel.h>
#include <cfloat>
#include <cmath>

namespace nerstudio {

__device__ __forceinline__ float sh_evaluate(int l, int m, float3 dir) {
    float x = dir.x, y = dir.y, z = dir.z;
    float cos_theta = z;
    float phi = atan2f(y, x);
    switch (l) {
        case 0: return 0.28209479177387814f;
        case 1:
            if (m == -1) return 0.4886025119029199f * y;
            if (m == 0) return 0.4886025119029199f * z;
            if (m == 1) return 0.4886025119029199f * x;
            break;
        case 2: {
            float x2 = x*x, y2 = y*y, z2 = z*z;
            if (m == -2) return 1.0925484305920792f * x * y;
            if (m == -1) return 1.0925484305920792f * y * z;
            if (m == 0) return 0.31539156525252005f * (3.0f * z2 - 1.0f);
            if (m == 1) return 1.0925484305920792f * x * z;
            if (m == 2) return 0.5462742152960396f * (x2 - y2);
            break;
        }
        case 3: {
            float x2 = x*x, y2 = y*y, z2 = z*z;
            if (m == -3) return -0.5900435899266435f * y * (3.0f * x2 - y2);
            if (m == -2) return 2.890611442640554f * x * y * z;
            if (m == -1) return 0.4570457994644658f * y * (4.0f * z2 - x2 - y2);
            if (m == 0) return 0.3731763325901154f * z * (2.0f * z2 - 3.0f * x2 - 3.0f * y2);
            if (m == 1) return 0.4570457994644658f * x * (4.0f * z2 - x2 - y2);
            if (m == 2) return 1.445305721320277f * z * (x2 - y2);
            if (m == 3) return -0.5900435899266435f * x * (x2 - 3.0f * y2);
            break;
        }
    }
    return 0.0f;
}

__device__ __forceinline__ float3 evaluate_sh(const float* coeffs, float3 dir) {
    float3 r = make_float3(0, 0, 0);
    int idx = 0;
    for (int l = 0; l <= 3; l++) {
        for (int m = -l; m <= l; m++) {
            float sh = sh_evaluate(l, m, dir);
            r.x += coeffs[idx * 3 + 0] * sh;
            r.y += coeffs[idx * 3 + 1] * sh;
            r.z += coeffs[idx * 3 + 2] * sh;
            idx++;
        }
    }
    return r;
}

__device__ __forceinline__ void accumulate_sh(float* coeffs, float3 dir, float3 value) {
    int idx = 0;
    for (int l = 0; l <= 3; l++) {
        for (int m = -l; m <= l; m++) {
            float sh = sh_evaluate(l, m, dir);
            coeffs[idx * 3 + 0] += value.x * sh;
            coeffs[idx * 3 + 1] += value.y * sh;
            coeffs[idx * 3 + 2] += value.z * sh;
            idx++;
        }
    }
}

__device__ __forceinline__ float3 generate_cos_weighted_hemisphere_dir(float2 rnd, float3 n) {
    float r = sqrtf(max(rnd.x, 1e-6f));
    float theta = 2.0f * 3.14159265358979f * rnd.y;
    float x = r * cosf(theta);
    float y = r * sinf(theta);
    float z = sqrtf(max(0.0f, 1.0f - rnd.x));

    float3 up = fabsf(n.y) < 0.99f ? make_float3(0, 1, 0) : make_float3(1, 0, 0);
    float3 tangent = normalize(cross(up, n));
    float3 bitangent = cross(n, tangent);

    return normalize(
        x * tangent +
        y * bitangent +
        z * n
    );
}

__device__ __forceinline__ float ray_density_intersect(const float3& o, const float3& d,
                                                       const float* density_grid,
                                                       const int3& grid_res,
                                                       const AABB& aabb,
                                                       float max_dist) {
    float t_near, t_far;
    float3 min_v = make_float3(aabb.min_x, aabb.min_y, aabb.min_z);
    float3 max_v = make_float3(aabb.max_x, aabb.max_y, aabb.max_z);
    t_near = -FLT_MAX; t_far = FLT_MAX;

    for (int i = 0; i < 3; i++) {
        float oi = (&o.x)[i];
        float di = (&d.x)[i];
        float mn = (&min_v.x)[i];
        float mx = (&max_v.x)[i];
        if (fabsf(di) < 1e-8f) {
            if (oi < mn || oi > mx) return max_dist;
        } else {
            float inv_d = 1.0f / di;
            float t1 = (mn - oi) * inv_d;
            float t2 = (mx - oi) * inv_d;
            if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
            t_near = max(t_near, t1);
            t_far = min(t_far, t2);
            if (t_near > t_far) return max_dist;
        }
    }

    t_near = max(t_near, 0.0f);
    t_far = min(t_far, max_dist);
    if (t_near >= t_far) return max_dist;

    int steps = 64;
    float dt = (t_far - t_near) / steps;

    float range_x = aabb.max_x - aabb.min_x;
    float range_y = aabb.max_y - aabb.min_y;
    float range_z = aabb.max_z - aabb.min_z;

    float accumulated = 0.0f;
    for (int s = 0; s < steps; s++) {
        float t = t_near + (float)s * dt;
        float3 p = o + d * t;

        float gx = (p.x - aabb.min_x) / range_x * (grid_res.x - 1);
        float gy = (p.y - aabb.min_y) / range_y * (grid_res.y - 1);
        float gz = (p.z - aabb.min_z) / range_z * (grid_res.z - 1);

        int ix = min(max((int)floorf(gx), 0), grid_res.x - 1);
        int iy = min(max((int)floorf(gy), 0), grid_res.y - 1);
        int iz = min(max((int)floorf(gz), 0), grid_res.z - 1);

        int grid_idx = (iz * grid_res.y + iy) * grid_res.x + ix;
        float density = density_grid[grid_idx];

        if (density > 0.5f) {
            return t;
        }
    }
    return max_dist;
}

__global__ void init_probes_kernel(LightProbe* probes,
                                    int res_x, int res_y, int res_z,
                                    const float3 origin,
                                    const float3 spacing) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = res_x * res_y * res_z;
    if (idx >= total) return;

    int gx = idx % res_x;
    int gy = (idx / res_x) % res_y;
    int gz = idx / (res_x * res_y);

    LightProbe& p = probes[idx];
    p.position[0] = origin.x + gx * spacing.x;
    p.position[1] = origin.y + gy * spacing.y;
    p.position[2] = origin.z + gz * spacing.z;

    for (int i = 0; i < 16 * 3; i++) {
        p.sh_coeffs[i] = 0.0f;
    }

    p.validity = 0.0f;
    p.grid_idx[0] = gx;
    p.grid_idx[1] = gy;
    p.grid_idx[2] = gz;
    p.version = 0;
    p.last_updated_time = 0.0f;
}

__global__ void mark_probe_range_dirty_kernel(const float3 center, float radius,
                                              const float3 origin,
                                              const float3 spacing,
                                              int res_x, int res_y, int res_z,
                                              int* dirty_flags) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = res_x * res_y * res_z;
    if (idx >= total) return;

    int gx = idx % res_x;
    int gy = (idx / res_x) % res_y;
    int gz = idx / (res_x * res_y);

    float3 probe_pos = make_float3(
        origin.x + gx * spacing.x,
        origin.y + gy * spacing.y,
        origin.z + gz * spacing.z
    );

    float dist = length(probe_pos - center);
    if (dist <= radius) {
        dirty_flags[idx] = 1;
    }
}

__global__ void update_single_probe_kernel(int probe_idx,
                                            LightProbe* probes,
                                            const float* density_grid,
                                            int3 grid_res,
                                            const AABB aabb,
                                            const float4x4* obj_transforms,
                                            const int* obj_ids,
                                            int num_objects,
                                            int num_rays,
                                            curandState* rand_states,
                                            uint32_t version) {
    int idx = blockIdx.x;
    if (idx != 0) return;

    LightProbe& probe = probes[probe_idx];
    float3 probe_pos = make_float3(probe.position[0], probe.position[1], probe.position[2]);

    float tmp_coeffs[16 * 3] = {0};
    int valid_rays = 0;

    curandState local_rand = rand_states[probe_idx % 1024];

    for (int r = 0; r < num_rays; r++) {
        float2 rnd = make_float2(
            curand_uniform(&local_rand),
            curand_uniform(&local_rand)
        );

        float3 n;
        if (rnd.y < 0.25f) {
            n = normalize(make_float3(1, 0, 0));
        } else if (rnd.y < 0.5f) {
            n = normalize(make_float3(0, 1, 0));
        } else if (rnd.y < 0.75f) {
            n = normalize(make_float3(0, 0, 1));
        } else {
            float theta = 2.0f * 3.14159265358979f * rnd.x;
            float phi = acosf(2.0f * rnd.y - 1.0f);
            n = make_float3(sinf(phi) * cosf(theta), sinf(phi) * sinf(theta), cosf(phi));
        }

        float2 rnd2 = make_float2(curand_uniform(&local_rand), curand_uniform(&local_rand));
        float3 dir = generate_cos_weighted_hemisphere_dir(rnd2, n);

        float hit_dist = ray_density_intersect(probe_pos, dir, density_grid, grid_res, aabb, 10.0f);

        float3 color;
        if (hit_dist < 10.0f) {
            float3 hit = probe_pos + dir * hit_dist;

            float gx = (hit.x - aabb.min_x) / (aabb.max_x - aabb.min_x) * (grid_res.x - 1);
            float gy = (hit.y - aabb.min_y) / (aabb.max_y - aabb.min_y) * (grid_res.y - 1);
            float gz = (hit.z - aabb.min_z) / (aabb.max_z - aabb.min_z) * (grid_res.z - 1);
            int ix = min(max((int)floorf(gx), 0), grid_res.x - 1);
            int iy = min(max((int)floorf(gy), 0), grid_res.y - 1);
            int iz = min(max((int)floorf(gz), 0), grid_res.z - 1);

            int gidx = (iz * grid_res.y + iy) * grid_res.x + ix;
            float gray = gidx % 256 / 255.0f;
            color = make_float3(0.8f + gray * 0.2f, 0.8f + gray * 0.1f, 0.75f + gray * 0.15f);
        } else {
            color = make_float3(0.1f, 0.15f, 0.25f);
        }

        accumulate_sh(tmp_coeffs, dir, color * 0.3f);
        valid_rays++;
    }

    rand_states[probe_idx % 1024] = local_rand;

    if (valid_rays > 0) {
        for (int i = 0; i < 16 * 3; i++) {
            float w = 0.7f;
            probe.sh_coeffs[i] = probe.sh_coeffs[i] * (1 - w) + tmp_coeffs[i] * w;
        }
        probe.validity = min(1.0f, probe.validity + 0.1f);
        probe.version = version;
    }
}

__global__ void sample_indirect_kernel(const float3* positions, const float3* normals,
                                        int num_points, const LightProbe* probes,
                                        int res_x, int res_y, int res_z,
                                        const float3 origin,
                                        const float3 spacing,
                                        float3* out_indirect) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float3 p = positions[idx];
    float3 n = normals[idx];

    float gx = (p.x - origin.x) / spacing.x;
    float gy = (p.y - origin.y) / spacing.y;
    float gz = (p.z - origin.z) / spacing.z;

    int ix = min(max((int)floorf(gx), 0), res_x - 1);
    int iy = min(max((int)floorf(gy), 0), res_y - 1);
    int iz = min(max((int)floorf(gz), 0), res_z - 1);

    float fx = gx - ix;
    float fy = gy - iy;
    float fz = gz - iz;

    float3 total = make_float3(0, 0, 0);
    float total_w = 0.0f;

    for (int dz = 0; dz <= 1; dz++) {
        for (int dy = 0; dy <= 1; dy++) {
            for (int dx = 0; dx <= 1; dx++) {
                int gxi = min(ix + dx, res_x - 1);
                int gyi = min(iy + dy, res_y - 1);
                int gzi = min(iz + dz, res_z - 1);

                int pidx = (gzi * res_y + gyi) * res_x + gxi;
                const LightProbe& probe = probes[pidx];

                if (probe.validity < 0.1f) continue;

                float wx = (dx == 0) ? (1 - fx) : fx;
                float wy = (dy == 0) ? (1 - fy) : fy;
                float wz = (dz == 0) ? (1 - fz) : fz;
                float w = wx * wy * wz * probe.validity;

                float3 color = evaluate_sh(probe.sh_coeffs, n);
                total = total + color * w;
                total_w += w;
            }
        }
    }

    if (total_w > 1e-6f) {
        out_indirect[idx] = total / total_w;
    } else {
        out_indirect[idx] = make_float3(0.1f, 0.12f, 0.15f);
    }
}

GlobalIllumination::GlobalIllumination(const ProbeGridConfig& config) : config_(config) {}

GlobalIllumination::~GlobalIllumination() {
    if (probes_) cudaFree(probes_);
    if (tmp_probe_data_) cudaFree(tmp_probe_data_);
    if (rand_states_) cudaFree(rand_states_);
}

void GlobalIllumination::init(const AABB& scene_aabb) {
    scene_aabb_ = scene_aabb;
    int total = config_.resolution_x * config_.resolution_y * config_.resolution_z;

    cudaMalloc(&probes_, total * sizeof(LightProbe));
    cudaMalloc(&tmp_probe_data_, 16 * 3 * sizeof(float));
    cudaMalloc(&rand_states_, 1024 * sizeof(curandState));

    float size_x = aabb.max_x - aabb.min_x;
    float size_y = aabb.max_y - aabb.min_y;
    float size_z = aabb.max_z - aabb.min_z;

    grid_spacing_[0] = size_x / (config_.resolution_x - 1);
    grid_spacing_[1] = size_y / (config_.resolution_y - 1);
    grid_spacing_[2] = size_z / (config_.resolution_z - 1);

    grid_origin_[0] = aabb.min_x;
    grid_origin_[1] = aabb.min_y;
    grid_origin_[2] = aabb.min_z;

    dim3 block(256);
    dim3 grid((total + block.x - 1) / block.x);
    init_probes_kernel<<<grid, block>>>(
        probes_, config_.resolution_x, config_.resolution_y, config_.resolution_z,
        make_float3(grid_origin_[0], grid_origin_[1], grid_origin_[2]),
        make_float3(grid_spacing_[0], grid_spacing_[1], grid_spacing_[2])
    );

    curandState* states;
    cudaMalloc(&states, 1024 * sizeof(curandState));
    rand_states_ = states;
}

void GlobalIllumination::set_scene_density(const float* density_grid, int rx, int ry, int rz) {
    density_grid_ = density_grid;
    density_res_[0] = rx;
    density_res_[1] = ry;
    density_res_[2] = rz;
}

void GlobalIllumination::set_scene_albedo(const float* albedo_grid, int rx, int ry, int rz) {
    albedo_grid_ = albedo_grid;
    albedo_res_[0] = rx;
    albedo_res_[1] = ry;
    albedo_res_[2] = rz;
}

void GlobalIllumination::register_object(int object_id, const float4x4& transform, const AABB& local_aabb) {
    object_transforms_[object_id] = transform;
    object_local_aabbs_[object_id] = local_aabb;

    float3 center_world = transform.transform_point(make_float3(
        (local_aabb.min_x + local_aabb.max_x) * 0.5f,
        (local_aabb.min_y + local_aabb.max_y) * 0.5f,
        (local_aabb.min_z + local_aabb.max_z) * 0.5f
    ));

    mark_range_dirty(center_world, config_.update_radius_meters);
}

void GlobalIllumination::update_object_transform(int object_id, const float4x4& new_transform) {
    auto it = object_transforms_.find(object_id);
    bool changed = true;

    if (it != object_transforms_.end()) {
        bool eq = true;
        for (int i = 0; i < 16; i++) {
            if (fabsf(it->second.m[i] - new_transform.m[i]) > 1e-5f) {
                eq = false; break;
            }
        }
        changed = !eq;
    }

    if (changed) {
        AABB local_aabb = object_local_aabbs_[object_id];

        float3 old_center;
        if (it != object_transforms_.end()) {
            old_center = it->second.transform_point(make_float3(
                (local_aabb.min_x + local_aabb.max_x) * 0.5f,
                (local_aabb.min_y + local_aabb.max_y) * 0.5f,
                (local_aabb.min_z + local_aabb.max_z) * 0.5f
            ));
            mark_range_dirty(old_center, config_.update_radius_meters);
        }

        object_transforms_[object_id] = new_transform;

        float3 new_center = new_transform.transform_point(make_float3(
            (local_aabb.min_x + local_aabb.max_x) * 0.5f,
            (local_aabb.min_y + local_aabb.max_y) * 0.5f,
            (local_aabb.min_z + local_aabb.max_z) * 0.5f
        ));
        mark_range_dirty(new_center, config_.update_radius_meters);
    }
}

void GlobalIllumination::remove_object(int object_id) {
    auto it = object_transforms_.find(object_id);
    if (it != object_transforms_.end()) {
        AABB local_aabb = object_local_aabbs_[object_id];
        float3 center = it->second.transform_point(make_float3(
            (local_aabb.min_x + local_aabb.max_x) * 0.5f,
            (local_aabb.min_y + local_aabb.max_y) * 0.5f,
            (local_aabb.min_z + local_aabb.max_z) * 0.5f
        ));
        mark_range_dirty(center, config_.update_radius_meters);

        object_transforms_.erase(object_id);
        object_local_aabbs_.erase(object_id);
        object_to_probes_.erase(object_id);
    }
}

void GlobalIllumination::mark_probe_dirty(int gx, int gy, int gz) {
    gx = max(0, min(gx, config_.resolution_x - 1));
    gy = max(0, min(gy, config_.resolution_y - 1));
    gz = max(0, min(gz, config_.resolution_z - 1));
    int idx = (gz * config_.resolution_y + gy) * config_.resolution_x + gx;
    if (std::find(dirty_probe_indices_.begin(), dirty_probe_indices_.end(), idx) == dirty_probe_indices_.end()) {
        dirty_probe_indices_.push_back(idx);
    }
}

void GlobalIllumination::mark_range_dirty(const float3& center, float radius) {
    int min_gx = (int)floorf((center.x - radius - grid_origin_[0]) / grid_spacing_[0]);
    int max_gx = (int)floorf((center.x + radius - grid_origin_[0]) / grid_spacing_[0]) + 1;
    int min_gy = (int)floorf((center.y - radius - grid_origin_[1]) / grid_spacing_[1]);
    int max_gy = (int)floorf((center.y + radius - grid_origin_[1]) / grid_spacing_[1]) + 1;
    int min_gz = (int)floorf((center.z - radius - grid_origin_[2]) / grid_spacing_[2]);
    int max_gz = (int)floorf((center.z + radius - grid_origin_[2]) / grid_spacing_[2]) + 1;

    min_gx = max(0, min_gx); max_gx = min(config_.resolution_x - 1, max_gx);
    min_gy = max(0, min_gy); max_gy = min(config_.resolution_y - 1, max_gy);
    min_gz = max(0, min_gz); max_gz = min(config_.resolution_z - 1, max_gz);

    dirty_probe_ranges_.push_back({min_gx, max_gx, min_gy, max_gy, min_gz, max_gz});
}

void GlobalIllumination::update_dirty_probes(cudaStream_t stream) {
    if (!has_dirty_probes()) return;

    static uint32_t version = 0;
    version++;

    int num_rays = config_.num_rays_per_probe;
    int3 dres = make_int3(density_res_[0], density_res_[1], density_res_[2]);

    std::vector<int> all_dirty;

    for (int idx : dirty_probe_indices_) {
        if (std::find(all_dirty.begin(), all_dirty.end(), idx) == all_dirty.end()) {
            all_dirty.push_back(idx);
        }
    }

    for (auto& range : dirty_probe_ranges_) {
        for (int gz = range[4]; gz <= range[5]; gz++) {
            for (int gy = range[2]; gy <= range[3]; gy++) {
                for (int gx = range[0]; gx <= range[1]; gx++) {
                    int idx = (gz * config_.resolution_y + gy) * config_.resolution_x + gx;
                    if (std::find(all_dirty.begin(), all_dirty.end(), idx) == all_dirty.end()) {
                        all_dirty.push_back(idx);
                    }
                }
            }
        }
    }

    float4x4* d_transforms;
    int* d_obj_ids;
    int num_objs = (int)object_transforms_.size();
    std::vector<float4x4> h_transforms;
    std::vector<int> h_obj_ids;
    for (auto& kv : object_transforms_) {
        h_obj_ids.push_back(kv.first);
        h_transforms.push_back(kv.second);
    }
    cudaMalloc(&d_transforms, max(num_objs, 1) * sizeof(float4x4));
    cudaMalloc(&d_obj_ids, max(num_objs, 1) * sizeof(int));
    if (num_objs > 0) {
        cudaMemcpyAsync(d_transforms, h_transforms.data(), num_objs * sizeof(float4x4), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_obj_ids, h_obj_ids.data(), num_objs * sizeof(int), cudaMemcpyHostToDevice, stream);
    }

    for (int probe_idx : all_dirty) {
        update_single_probe_kernel<<<1, 1, 0, stream>>>(
            probe_idx, probes_, density_grid_, dres, scene_aabb_,
            d_transforms, d_obj_ids, num_objs,
            num_rays, rand_states_, version
        );
    }

    cudaFree(d_transforms);
    cudaFree(d_obj_ids);

    clear_dirty_flags();
}

void GlobalIllumination::full_update_all_probes(cudaStream_t stream) {
    int total = num_probes();
    for (int i = 0; i < total; i++) {
        dirty_probe_indices_.push_back(i);
    }
    update_dirty_probes(stream);
}

float3 GlobalIllumination::sample_indirect(const float3& position, const float3& normal, cudaStream_t stream) const {
    return make_float3(0.1f, 0.12f, 0.15f);
}

float3 GlobalIllumination::grid_to_world(int gx, int gy, int gz) const {
    return make_float3(
        grid_origin_[0] + gx * grid_spacing_[0],
        grid_origin_[1] + gy * grid_spacing_[1],
        grid_origin_[2] + gz * grid_spacing_[2]
    );
}

void GlobalIllumination::world_to_grid(const float3& world, int& gx, int& gy, int& gz) const {
    gx = (int)roundf((world.x - grid_origin_[0]) / grid_spacing_[0]);
    gy = (int)roundf((world.y - grid_origin_[1]) / grid_spacing_[1]);
    gz = (int)roundf((world.z - grid_origin_[2]) / grid_spacing_[2]);
}

void GlobalIllumination::clear_dirty_flags() {
    dirty_probe_indices_.clear();
    dirty_probe_ranges_.clear();
}

}
