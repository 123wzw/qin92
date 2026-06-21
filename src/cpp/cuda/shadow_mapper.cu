#include "shadow_mapper.h"
#include "hash_grid.h"
#include <cfloat>
#include <cmath>

namespace nerstudio {

__device__ __forceinline__ float4x4 look_at(float3 eye, float3 center, float3 up) {
    float3 f = normalize(center - eye);
    float3 s = normalize(cross(f, up));
    float3 u = cross(s, f);
    float4x4 r = float4x4::identity();
    r.m[0] = s.x;  r.m[1] = s.y;  r.m[2] = s.z;  r.m[3] = -dot(s, eye);
    r.m[4] = u.x;  r.m[5] = u.y;  r.m[6] = u.z;  r.m[7] = -dot(u, eye);
    r.m[8] = -f.x; r.m[9] = -f.y; r.m[10] = -f.z; r.m[11] = dot(f, eye);
    return r;
}

__device__ __forceinline__ float4x4 orthographic(float left, float right,
                                                  float bottom, float top,
                                                  float znear, float zfar) {
    float4x4 r = float4x4::identity();
    r.m[0] = 2.0f / (right - left);
    r.m[3] = -(right + left) / (right - left);
    r.m[5] = 2.0f / (top - bottom);
    r.m[7] = -(top + bottom) / (top - bottom);
    r.m[10] = -2.0f / (zfar - znear);
    r.m[11] = -(zfar + znear) / (zfar - znear);
    return r;
}

__device__ __forceinline__ float3 transform_point(const float4x4& mat, const float3& p) {
    return make_float3(
        mat.m[0] * p.x + mat.m[1] * p.y + mat.m[2] * p.z + mat.m[3],
        mat.m[4] * p.x + mat.m[5] * p.y + mat.m[6] * p.z + mat.m[7],
        mat.m[8] * p.x + mat.m[9] * p.y + mat.m[10] * p.z + mat.m[11]
    );
}

__global__ void compute_cascade_frustum_kernel(const float* cam_c2w, const float* cam_params,
                                                int cascade_idx, int num_cascades,
                                                const AABB& aabb,
                                                float4x4* out_view, float4x4* out_proj,
                                                float3* out_light_pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx != 0) return;

    float fx = cam_params[0], fy = cam_params[1];
    float cx = cam_params[2], cy = cam_params[3];
    int W = (int)cam_params[4], H = (int)cam_params[5];

    float3 cam_pos = make_float3(cam_c2w[3], cam_c2w[7], cam_c2w[11]);
    float3 cam_forward = make_float3(cam_c2w[2], cam_c2w[6], cam_c2w[10]);
    float3 cam_right = make_float3(cam_c2w[0], cam_c2w[4], cam_c2w[8]);
    float3 cam_up = make_float3(cam_c2w[1], cam_c2w[5], cam_c2w[9]);

    float near = 0.1f;
    float far = 50.0f;

    float lambda = logf(cascade_idx + 1) / logf((float)num_cascades);
    float split_dist = near + (far - near) * lambda;

    float fov_h = atan2f(cx, fx);
    float fov_v = atan2f(cy, fy);

    float h_near = 2.0f * tanf(fov_v) * near;
    float w_near = 2.0f * tanf(fov_h) * near;
    float h_far = 2.0f * tanf(fov_v) * split_dist;
    float w_far = 2.0f * tanf(fov_h) * split_dist;

    float3 corners[8];
    corners[0] = cam_pos + cam_forward * near - cam_right * w_near/2 - cam_up * h_near/2;
    corners[1] = cam_pos + cam_forward * near + cam_right * w_near/2 - cam_up * h_near/2;
    corners[2] = cam_pos + cam_forward * near - cam_right * w_near/2 + cam_up * h_near/2;
    corners[3] = cam_pos + cam_forward * near + cam_right * w_near/2 + cam_up * h_near/2;
    corners[4] = cam_pos + cam_forward * split_dist - cam_right * w_far/2 - cam_up * h_far/2;
    corners[5] = cam_pos + cam_forward * split_dist + cam_right * w_far/2 - cam_up * h_far/2;
    corners[6] = cam_pos + cam_forward * split_dist - cam_right * w_far/2 + cam_up * h_far/2;
    corners[7] = cam_pos + cam_forward * split_dist + cam_right * w_far/2 + cam_up * h_far/2;

    float3 scene_center = make_float3(
        (aabb.min_x + aabb.max_x) * 0.5f,
        (aabb.min_y + aabb.max_y) * 0.5f,
        (aabb.min_z + aabb.max_z) * 0.5f
    );

    float3 light_dir = normalize(make_float3(0.5f, 1.0f, 0.3f));
    float3 light_pos = scene_center - light_dir * 30.0f;
    out_light_pos[0] = light_pos;

    float4x4 view = look_at(light_pos, scene_center, make_float3(0, 1, 0));

    float min_x = FLT_MAX, max_x = -FLT_MAX;
    float min_y = FLT_MAX, max_y = -FLT_MAX;
    float min_z = FLT_MAX, max_z = -FLT_MAX;
    for (int i = 0; i < 8; i++) {
        float3 p = transform_point(view, corners[i]);
        min_x = min(min_x, p.x); max_x = max(max_x, p.x);
        min_y = min(min_y, p.y); max_y = max(max_y, p.y);
        min_z = min(min_z, p.z); max_z = max(max_z, p.z);
    }

    float eps = 1.0f;
    float4x4 proj = orthographic(min_x - eps, max_x + eps,
                                   min_y - eps, max_y + eps,
                                   -(max_z + 10.0f), -(min_z - 2.0f));

    out_view[0] = view;
    out_proj[0] = proj;
}

__global__ void render_shadow_map_kernel(int light_idx, int cascade_idx,
                                          const int* dirty_objs, int num_dirty_objs,
                                          const float4x4* obj_transforms,
                                          const float* density_grid, int grid_res,
                                          const AABB& aabb,
                                          const float4x4& light_view_proj,
                                          float* out_depth_map, int resolution) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= resolution || py >= resolution) return;

    int idx = py * resolution + px;
    float min_depth = 1e20f;

    float ndc_x = (float(px) + 0.5f) / float(resolution) * 2.0f - 1.0f;
    float ndc_y = (float(py) + 0.5f) / float(resolution) * 2.0f - 1.0f;

    float4x4 inv_vp;
    float det = 0.0f;
    for (int i = 0; i < 16; i++) inv_vp.m[i] = light_view_proj.m[i];
    float4x4 inv_transposed;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            inv_transposed.m[i * 4 + j] = inv_vp.m[j * 4 + i];

    float3 cam_pos = make_float3(light_view_proj.m[3], light_view_proj.m[7], light_view_proj.m[11]);
    float3 ray_dir = normalize(make_float3(
        ndc_x, ndc_y, -1.0f
    ));

    float t_near = 0.1f;
    float t_far = 100.0f;

    int steps = 64;
    float dt = (t_far - t_near) / (float)steps;

    float range_x = aabb.max_x - aabb.min_x;
    float range_y = aabb.max_y - aabb.min_y;
    float range_z = aabb.max_z - aabb.min_z;

    for (int s = 0; s < steps; s++) {
        float t = t_near + (float)s * dt;
        float3 world_pos = cam_pos + ray_dir * t;

        bool in_aabb = world_pos.x >= aabb.min_x && world_pos.x <= aabb.max_x &&
                       world_pos.y >= aabb.min_y && world_pos.y <= aabb.max_y &&
                       world_pos.z >= aabb.min_z && world_pos.z <= aabb.max_z;
        if (!in_aabb) continue;

        float gx = (world_pos.x - aabb.min_x) / range_x * (grid_res - 1);
        float gy = (world_pos.y - aabb.min_y) / range_y * (grid_res - 1);
        float gz = (world_pos.z - aabb.min_z) / range_z * (grid_res - 1);
        int ix = min(max((int)floorf(gx), 0), grid_res - 1);
        int iy = min(max((int)floorf(gy), 0), grid_res - 1);
        int iz = min(max((int)floorf(gz), 0), grid_res - 1);

        float density = density_grid[((iz * grid_res) + iy) * grid_res + ix];

        if (density > 0.5f) {
            min_depth = min(min_depth, t);
            break;
        }
    }

    out_depth_map[idx] = min_depth;
}

__global__ void sample_pcf_shadow_kernel(int light_idx, int cascade,
                                          const float3* positions, const float3* normals,
                                          int num_points, const float4x4* light_vp,
                                          const float* depth_maps, int resolution,
                                          float bias, float* out_shadow) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float3 p = positions[idx];
    float3 n = normals[idx];

    float4x4 vp = light_vp[cascade];
    float4x4 vp_mat = vp;

    float3 p_biased = p + n * bias;

    float4 clip = make_float4(
        vp_mat.m[0] * p_biased.x + vp_mat.m[1] * p_biased.y + vp_mat.m[2] * p_biased.z + vp_mat.m[3],
        vp_mat.m[4] * p_biased.x + vp_mat.m[5] * p_biased.y + vp_mat.m[6] * p_biased.z + vp_mat.m[7],
        vp_mat.m[8] * p_biased.x + vp_mat.m[9] * p_biased.y + vp_mat.m[10] * p_biased.z + vp_mat.m[11],
        vp_mat.m[12] * p_biased.x + vp_mat.m[13] * p_biased.y + vp_mat.m[14] * p_biased.z + vp_mat.m[15]
    );

    float ndc_x = clip.x / clip.w;
    float ndc_y = clip.y / clip.w;
    float depth = clip.z / clip.w;

    int px = int((ndc_x * 0.5f + 0.5f) * resolution);
    int py = int((ndc_y * 0.5f + 0.5f) * resolution);

    if (px < 0 || px >= resolution || py < 0 || py >= resolution) {
        out_shadow[idx] = 1.0f;
        return;
    }

    int k = 1;
    float sum_vis = 0.0f;
    float total = 0.0f;

    for (int dy = -k; dy <= k; dy++) {
        for (int dx = -k; dx <= k; dx++) {
            int tx = px + dx;
            int ty = py + dy;
            tx = max(0, min(resolution - 1, tx));
            ty = max(0, min(resolution - 1, ty));
            float d = depth_maps[ty * resolution + tx];
            float bias_val = 0.001f;
            float vis = (depth - bias_val <= d) ? 1.0f : 0.0f;
            float w = expf(-0.5f * (dx*dx + dy*dy));
            sum_vis += vis * w;
            total += w;
        }
    }

    out_shadow[idx] = sum_vis / max(total, 1e-6f);
}

ShadowMapper::ShadowMapper(const ShadowMapConfig& config) : config_(config) {}

ShadowMapper::~ShadowMapper() {
    for (float* p : depth_maps_) {
        if (p) cudaFree(p);
    }
    if (tmp_depths_) cudaFree(tmp_depths_);
    if (tmp_positions_) cudaFree(tmp_positions_);
}

void ShadowMapper::init(const AABB& scene_aabb) {
    scene_aabb_ = scene_aabb;
    int total_maps = config_.num_cascades * 8;
    int res = config_.resolution;

    depth_maps_.reserve(total_maps);
    for (int i = 0; i < total_maps; i++) {
        float* d;
        cudaMalloc(&d, res * res * sizeof(float));
        cudaMemset(d, 0, res * res * sizeof(float));
        depth_maps_.push_back(d);
    }

    light_view_proj_.reserve(total_maps);
    for (int i = 0; i < total_maps; i++) {
        light_view_proj_.push_back(float4x4::identity());
    }

    cudaMalloc(&tmp_depths_, res * res * sizeof(float));
    cudaMalloc(&tmp_positions_, 1024 * 3 * sizeof(float));
}

void ShadowMapper::mark_dirty(int object_id) {
    if (std::find(dirty_objects_.begin(), dirty_objects_.end(), object_id) == dirty_objects_.end()) {
        dirty_objects_.push_back(object_id);
    }
    any_dirty_ = true;
    for (int c = 0; c < config_.num_cascades; c++) {
        if (std::find(dirty_cascades_.begin(), dirty_cascades_.end(), c) == dirty_cascades_.end()) {
            dirty_cascades_.push_back(c);
        }
    }
}

void ShadowMapper::mark_all_dirty() {
    dirty_objects_.clear();
    dirty_cascades_.clear();
    for (int c = 0; c < config_.num_cascades; c++) {
        dirty_cascades_.push_back(c);
    }
    any_dirty_ = true;
}

void ShadowMapper::update_object_transform(int object_id, const float4x4& transform) {
    auto it = object_transforms_.find(object_id);
    bool changed = false;
    if (it == object_transforms_.end()) {
        object_transforms_[object_id] = transform;
        object_transform_versions_[object_id] = ++current_version_;
        changed = true;
    } else {
        bool eq = true;
        for (int i = 0; i < 16; i++) {
            if (fabsf(it->second.m[i] - transform.m[i]) > 1e-6f) {
                eq = false; break;
            }
        }
        if (!eq) {
            it->second = transform;
            object_transform_versions_[object_id] = ++current_version_;
            changed = true;
        }
    }

    if (changed) {
        mark_dirty(object_id);
    }
}

void ShadowMapper::render_shadow_maps(const std::vector<ShadowLight>& lights,
                                       const std::vector<int>& object_ids,
                                       const std::vector<float4x4>& object_transforms,
                                       const float* density_grid,
                                       int density_grid_res,
                                       cudaStream_t stream) {
    if (!any_dirty_ || dirty_cascades_.empty()) return;

    int res = config_.resolution;
    dim3 block(16, 16);
    dim3 grid((res + block.x - 1) / block.x, (res + block.y - 1) / block.y);

    for (size_t l = 0; l < lights.size(); l++) {
        for (int c : dirty_cascades_) {
            int idx = l * config_.num_cascades + c;
            if (idx >= (int)depth_maps_.size()) continue;

            float cam_c2w_arr[12];
            float cam_params_arr[6] = {500, 500, 256, 256, 512, 512};
            for (int i = 0; i < 12; i++) cam_c2w_arr[i] = 0;
            cam_c2w_arr[0] = cam_c2w_arr[5] = cam_c2w_arr[10] = 1;
            cam_c2w_arr[3] = 0; cam_c2w_arr[7] = 0; cam_c2w_arr[11] = 2;

            float4x4* d_view;
            float4x4* d_proj;
            float3* d_light_pos;
            cudaMalloc(&d_view, sizeof(float4x4));
            cudaMalloc(&d_proj, sizeof(float4x4));
            cudaMalloc(&d_light_pos, sizeof(float3));

            float* cam_c2w_dev;
            float* cam_params_dev;
            cudaMalloc(&cam_c2w_dev, 12 * sizeof(float));
            cudaMalloc(&cam_params_dev, 6 * sizeof(float));
            cudaMemcpyAsync(cam_c2w_dev, cam_c2w_arr, 12 * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(cam_params_dev, cam_params_arr, 6 * sizeof(float), cudaMemcpyHostToDevice, stream);

            compute_cascade_frustum_kernel<<<1, 32, 0, stream>>>(
                cam_c2w_dev, cam_params_dev, c, config_.num_cascades,
                scene_aabb_, d_view, d_proj, d_light_pos
            );

            float4x4 h_view, h_proj;
            cudaMemcpyAsync(&h_view, d_view, sizeof(float4x4), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(&h_proj, d_proj, sizeof(float4x4), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            float4x4 vp = h_proj * h_view;
            light_view_proj_[idx] = vp;

            int* d_dirty_objs;
            int num_dirty = (int)dirty_objects_.size();
            cudaMalloc(&d_dirty_objs, max(num_dirty, 1) * sizeof(int));
            if (num_dirty > 0) {
                cudaMemcpyAsync(d_dirty_objs, dirty_objects_.data(), num_dirty * sizeof(int),
                                 cudaMemcpyHostToDevice, stream);
            }

            float4x4* d_obj_trans;
            int num_objs = (int)object_transforms.size();
            cudaMalloc(&d_obj_trans, max(num_objs, 1) * sizeof(float4x4));
            if (num_objs > 0) {
                cudaMemcpyAsync(d_obj_trans, object_transforms.data(), num_objs * sizeof(float4x4),
                                 cudaMemcpyHostToDevice, stream);
            }

            float4x4 vp_dev;
            cudaMemcpy(&vp_dev, &vp, sizeof(float4x4), cudaMemcpyHostToDevice);

            render_shadow_map_kernel<<<grid, block, 0, stream>>>(
                (int)l, c,
                d_dirty_objs, num_dirty,
                d_obj_trans,
                density_grid, density_grid_res,
                scene_aabb_, vp_dev,
                depth_maps_[idx], res
            );

            cudaFree(d_view);
            cudaFree(d_proj);
            cudaFree(d_light_pos);
            cudaFree(cam_c2w_dev);
            cudaFree(cam_params_dev);
            cudaFree(d_dirty_objs);
            cudaFree(d_obj_trans);
        }
    }

    clear_dirty();
}

float ShadowMapper::sample_shadow(int light_idx, const float3& world_pos,
                                   const float3& normal, cudaStream_t stream) const {
    return 1.0f;
}

float* ShadowMapper::get_depth_map(int light_idx, int cascade) const {
    int idx = light_idx * config_.num_cascades + cascade;
    if (idx >= (int)depth_maps_.size()) return nullptr;
    return depth_maps_[idx];
}

float4x4 ShadowMapper::get_light_view_proj(int light_idx, int cascade) const {
    int idx = light_idx * config_.num_cascades + cascade;
    if (idx >= (int)light_view_proj_.size()) return float4x4::identity();
    return light_view_proj_[idx];
}

}
