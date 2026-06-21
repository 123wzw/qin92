#include "object_manipulator.h"
#include "shadow_mapper.h"
#include <cmath>
#include <cstring>

namespace nerstudio {

__device__ __forceinline__ float sample_density_3d(const float* density_grid,
                                                   int rx, int ry, int rz,
                                                   const AABB& aabb,
                                                   const float3& pos) {
    if (pos.x < aabb.min_x || pos.x > aabb.max_x ||
        pos.y < aabb.min_y || pos.y > aabb.max_y ||
        pos.z < aabb.min_z || pos.z > aabb.max_z) {
        return 0.0f;
    }

    float range_x = aabb.max_x - aabb.min_x;
    float range_y = aabb.max_y - aabb.min_y;
    float range_z = aabb.max_z - aabb.min_z;

    float gx = (pos.x - aabb.min_x) / range_x * (rx - 1);
    float gy = (pos.y - aabb.min_y) / range_y * (ry - 1);
    float gz = (pos.z - aabb.min_z) / range_z * (rz - 1);

    int ix0 = (int)floorf(gx), iy0 = (int)floorf(gy), iz0 = (int)floorf(gz);
    int ix1 = ix0 + 1, iy1 = iy0 + 1, iz1 = iz0 + 1;
    float fx = gx - ix0, fy = gy - iy0, fz = gz - iz0;

    ix0 = max(0, min(ix0, rx - 1));
    iy0 = max(0, min(iy0, ry - 1));
    iz0 = max(0, min(iz0, rz - 1));
    ix1 = max(0, min(ix1, rx - 1));
    iy1 = max(0, min(iy1, ry - 1));
    iz1 = max(0, min(iz1, rz - 1));

    auto idx = [&](int x, int y, int z) {
        return ((z * ry) + y) * rx + x;
    };

    float c000 = density_grid[idx(ix0, iy0, iz0)];
    float c100 = density_grid[idx(ix1, iy0, iz0)];
    float c010 = density_grid[idx(ix0, iy1, iz0)];
    float c110 = density_grid[idx(ix1, iy1, iz0)];
    float c001 = density_grid[idx(ix0, iy0, iz1)];
    float c101 = density_grid[idx(ix1, iy0, iz1)];
    float c011 = density_grid[idx(ix0, iy1, iz1)];
    float c111 = density_grid[idx(ix1, iy1, iz1)];

    float c00 = c000 * (1 - fx) + c100 * fx;
    float c01 = c001 * (1 - fx) + c101 * fx;
    float c10 = c010 * (1 - fx) + c110 * fx;
    float c11 = c011 * (1 - fx) + c111 * fx;

    float c0 = c00 * (1 - fy) + c10 * fy;
    float c1 = c01 * (1 - fy) + c11 * fy;

    return c0 * (1 - fz) + c1 * fz;
}

__device__ __forceinline__ float raycast_density(const float3& origin, const float3& dir,
                                                 const float* density_grid,
                                                 int rx, int ry, int rz,
                                                 const AABB& aabb,
                                                 float density_threshold,
                                                 int max_steps, float max_dist,
                                                 float& hit_depth) {
    float t_near, t_far;
    float3 min_v = make_float3(aabb.min_x, aabb.min_y, aabb.min_z);
    float3 max_v = make_float3(aabb.max_x, aabb.max_y, aabb.max_z);
    t_near = -FLT_MAX; t_far = FLT_MAX;

    for (int i = 0; i < 3; i++) {
        float oi = (&origin.x)[i];
        float di = (&dir.x)[i];
        float mn = (&min_v.x)[i];
        float mx = (&max_v.x)[i];
        if (fabsf(di) < 1e-8f) {
            if (oi < mn || oi > mx) return 0.0f;
        } else {
            float inv_d = 1.0f / di;
            float t1 = (mn - oi) * inv_d;
            float t2 = (mx - oi) * inv_d;
            if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
            t_near = max(t_near, t1);
            t_far = min(t_far, t2);
            if (t_near > t_far) return 0.0f;
        }
    }

    t_near = max(t_near, 0.1f);
    t_far = min(t_far, max_dist);
    if (t_near >= t_far) return 0.0f;

    float dt = (t_far - t_near) / max_steps;
    float max_density = 0.0f;
    hit_depth = t_far;
    float accumulated = 0.0f;
    float transmittance = 1.0f;

    for (int s = 0; s < max_steps; s++) {
        float t = t_near + (float)s * dt;
        float3 p = origin + dir * t;
        float density = sample_density_3d(density_grid, rx, ry, rz, aabb, p);

        max_density = max(max_density, density);

        if (density > density_threshold && hit_depth > t) {
            hit_depth = t;
        }

        float alpha = 1.0f - expf(-max(density, 0.0f) * dt);
        accumulated += transmittance * alpha * density;
        transmittance *= (1.0f - alpha);

        if (transmittance < 1e-4f) break;
    }

    return max_density;
}

__global__ void project_density_to_image_kernel(const float* density_grid,
                                                 int rx, int ry, int rz,
                                                 const AABB aabb,
                                                 const Camera cam,
                                                 int W, int H,
                                                 float* out_density_proj,
                                                 float* out_depth_proj) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= W || py >= H) return;

    int idx = py * W + px;

    float ndc_x = ((float)px + 0.5f - cam.cx) / cam.fx;
    float ndc_y = ((float)py + 0.5f - cam.cy) / cam.fy;
    float3 ndc = make_float3(ndc_x, ndc_y, 1.0f);

    float3 R[3];
    R[0] = make_float3(cam.c2w[0], cam.c2w[4], cam.c2w[8]);
    R[1] = make_float3(cam.c2w[1], cam.c2w[5], cam.c2w[9]);
    R[2] = make_float3(cam.c2w[2], cam.c2w[6], cam.c2w[10]);
    float3 origin = make_float3(cam.c2w[3], cam.c2w[7], cam.c2w[11]);
    float3 dir = normalize(R[0] * ndc.x + R[1] * ndc.y + R[2] * ndc.z);

    float hit_depth;
    float max_density = raycast_density(origin, dir, density_grid, rx, ry, rz, aabb,
                                         0.05f, 128, 50.0f, hit_depth);

    out_density_proj[idx] = max_density;
    out_depth_proj[idx] = hit_depth;
}

__global__ void refine_sam_mask_kernel(const uint8_t* sam_mask,
                                         const float* density_proj,
                                         const float* depth_proj,
                                         int W, int H,
                                         float density_threshold,
                                         float edge_density_threshold,
                                         uint8_t* out_refined_mask,
                                         float* out_uncertainty,
                                         float* out_density_mask) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= W || py >= H) return;

    int idx = py * W + px;

    uint8_t sam_val = sam_mask[idx];
    float density = density_proj[idx];
    float depth = depth_proj[idx];

    bool is_edge = false;
    for (int dy = -2; dy <= 2 && !is_edge; dy++) {
        for (int dx = -2; dx <= 2 && !is_edge; dx++) {
            if (dx == 0 && dy == 0) continue;
            int nx = px + dx, ny = py + dy;
            if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                int nidx = ny * W + nx;
                if (sam_mask[nidx] != sam_val) {
                    is_edge = true;
                }
            }
        }
    }

    float threshold = is_edge ? edge_density_threshold : density_threshold;

    uint8_t refined = 0;
    float uncertainty = 0.0f;
    float density_mask_val = density;

    if (sam_val > 0) {
        if (density >= threshold) {
            refined = 255;
            uncertainty = 0.1f * (1.0f - density / 100.0f);
        } else if (is_edge && density >= edge_density_threshold * 0.5f) {
            float w = density / threshold;
            refined = (uint8_t)(255.0f * min(1.0f, w * 1.2f));
            uncertainty = 1.0f - w;
        } else {
            refined = 0;
            uncertainty = 1.0f;
        }
    } else {
        refined = 0;
        uncertainty = 0.0f;
        if (is_edge && density >= edge_density_threshold * 0.3f) {
            uncertainty = 0.5f;
        }
    }

    out_refined_mask[idx] = refined;
    out_uncertainty[idx] = uncertainty;
    out_density_mask[idx] = density_mask_val;
}

__global__ void morphological_erode_kernel(const uint8_t* input, uint8_t* output,
                                            int W, int H, int radius) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= W || py >= H) return;
    int idx = py * W + px;

    uint8_t min_val = 255;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            int nx = px + dx, ny = py + dy;
            if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                min_val = min(min_val, input[ny * W + nx]);
            } else {
                min_val = 0;
            }
        }
    }
    output[idx] = min_val;
}

__global__ void morphological_dilate_kernel(const uint8_t* input, uint8_t* output,
                                             int W, int H, int radius) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= W || py >= H) return;
    int idx = py * W + px;

    uint8_t max_val = 0;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            int nx = px + dx, ny = py + dy;
            if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                max_val = max(max_val, input[ny * W + nx]);
            }
        }
    }
    output[idx] = max_val;
}

__global__ void compute_object_center_kernel(const uint8_t* mask,
                                              const float* depth_proj,
                                              const Camera cam,
                                              int W, int H,
                                              float3* out_center,
                                              float* out_avg_density,
                                              int* out_count) {
    __shared__ float3 sum_pos[256];
    __shared__ float sum_density[256];
    __shared__ int sum_count[256];

    int tid = threadIdx.x;
    sum_pos[tid] = make_float3(0, 0, 0);
    sum_density[tid] = 0.0f;
    sum_count[tid] = 0;
    __syncthreads();

    int total_pix = W * H;
    float3 R[3];
    R[0] = make_float3(cam.c2w[0], cam.c2w[4], cam.c2w[8]);
    R[1] = make_float3(cam.c2w[1], cam.c2w[5], cam.c2w[9]);
    R[2] = make_float3(cam.c2w[2], cam.c2w[6], cam.c2w[10]);
    float3 origin = make_float3(cam.c2w[3], cam.c2w[7], cam.c2w[11]);

    for (int idx = tid; idx < total_pix; idx += 256) {
        if (mask[idx] > 128) {
            int px = idx % W;
            int py = idx / W;
            float depth = depth_proj[idx];

            float ndc_x = ((float)px + 0.5f - cam.cx) / cam.fx;
            float ndc_y = ((float)py + 0.5f - cam.cy) / cam.fy;
            float3 ndc = make_float3(ndc_x, ndc_y, 1.0f);
            float3 dir = normalize(R[0] * ndc.x + R[1] * ndc.y + R[2] * ndc.z);
            float3 pos = origin + dir * depth;

            sum_pos[tid] = sum_pos[tid] + pos;
            sum_density[tid] += depth;
            sum_count[tid] += 1;
        }
    }
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sum_pos[tid] = sum_pos[tid] + sum_pos[tid + s];
            sum_density[tid] += sum_density[tid + s];
            sum_count[tid] += sum_count[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int count = sum_count[0];
        if (count > 0) {
            *out_center = sum_pos[0] / (float)count;
            *out_avg_density = sum_density[0] / (float)count;
        } else {
            *out_center = make_float3(0, 0, 0);
            *out_avg_density = 0.0f;
        }
        *out_count = count;
    }
}

__global__ void compute_iou_kernel(const uint8_t* sam_mask, const uint8_t* refined_mask,
                                    int W, int H, float* out_iou) {
    __shared__ int sum_inter[256];
    __shared__ int sum_union[256];

    int tid = threadIdx.x;
    sum_inter[tid] = 0;
    sum_union[tid] = 0;
    __syncthreads();

    int total = W * H;
    for (int idx = tid; idx < total; idx += 256) {
        bool sam = sam_mask[idx] > 128;
        bool ref = refined_mask[idx] > 128;
        if (sam && ref) sum_inter[tid]++;
        if (sam || ref) sum_union[tid]++;
    }
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sum_inter[tid] += sum_inter[tid + s];
            sum_union[tid] += sum_union[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (sum_union[0] > 0) {
            *out_iou = (float)sum_inter[0] / (float)sum_union[0];
        } else {
            *out_iou = 0.0f;
        }
    }
}

ObjectManipulator::ObjectManipulator(const SegmentorConfig& config) : config_(config) {}

ObjectManipulator::~ObjectManipulator() {
    if (tmp_density_) cudaFree(tmp_density_);
    if (tmp_positions_) cudaFree(tmp_positions_);
    if (tmp_mask_) cudaFree(tmp_mask_);
}

void ObjectManipulator::set_scene_data(const float* density_grid,
                                         int rx, int ry, int rz,
                                         const AABB& scene_aabb) {
    density_grid_ = density_grid;
    density_res_[0] = rx;
    density_res_[1] = ry;
    density_res_[2] = rz;
    scene_aabb_ = scene_aabb;
}

void ObjectManipulator::set_nerf_network(HashGridEncoding* hash_enc, MLPNetwork* mlp) {
    hash_enc_ = hash_enc;
    mlp_ = mlp;
}

float3 ObjectManipulator::unproject_pixel(int px, int py, float depth, const Camera& camera) const {
    float ndc_x = ((float)px + 0.5f - camera.cx) / camera.fx;
    float ndc_y = ((float)py + 0.5f - camera.cy) / camera.fy;
    float3 ndc = make_float3(ndc_x, ndc_y, 1.0f);
    float3 R[3];
    R[0] = make_float3(camera.c2w[0], camera.c2w[4], camera.c2w[8]);
    R[1] = make_float3(camera.c2w[1], camera.c2w[5], camera.c2w[9]);
    R[2] = make_float3(camera.c2w[2], camera.c2w[6], camera.c2w[10]);
    float3 origin = make_float3(camera.c2w[3], camera.c2w[7], camera.c2w[11]);
    float3 dir = normalize(R[0] * ndc.x + R[1] * ndc.y + R[2] * ndc.z);
    return origin + dir * depth;
}

float ObjectManipulator::get_density_at_point(const float3& world_pos, cudaStream_t stream) const {
    if (!density_grid_) return 0.0f;
    float result = 0.0f;
    float* d_result;
    cudaMalloc(&d_result, sizeof(float));

    // simple host-side version for testing
    float range_x = scene_aabb_.max_x - scene_aabb_.min_x;
    float range_y = scene_aabb_.max_y - scene_aabb_.min_y;
    float range_z = scene_aabb_.max_z - scene_aabb_.min_z;

    float gx = (world_pos.x - scene_aabb_.min_x) / range_x * (density_res_[0] - 1);
    float gy = (world_pos.y - scene_aabb_.min_y) / range_y * (density_res_[1] - 1);
    float gz = (world_pos.z - scene_aabb_.min_z) / range_z * (density_res_[2] - 1);

    int ix = max(0, min((int)floorf(gx), density_res_[0] - 1));
    int iy = max(0, min((int)floorf(gy), density_res_[1] - 1));
    int iz = max(0, min((int)floorf(gz), density_res_[2] - 1));

    int gidx = (iz * density_res_[1] + iy) * density_res_[0] + ix;
    float h_density;
    cudaMemcpyAsync(&h_density, density_grid_ + gidx, sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_result);
    return h_density;
}

void ObjectManipulator::compute_density_projection(const Camera& camera,
                                                   int width, int height,
                                                   float* out_density_proj,
                                                   float* out_depth_proj,
                                                   cudaStream_t stream) {
    if (!density_grid_) {
        cudaMemsetAsync(out_density_proj, 0, width * height * sizeof(float), stream);
        cudaMemsetAsync(out_depth_proj, 0, width * height * sizeof(float), stream);
        return;
    }

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    project_density_to_image_kernel<<<grid, block, 0, stream>>>(
        density_grid_, density_res_[0], density_res_[1], density_res_[2],
        scene_aabb_, camera, width, height, out_density_proj, out_depth_proj
    );
}

SegmentationResult ObjectManipulator::refine_segmentation(const uint8_t* sam_mask,
                                                          int width, int height,
                                                          const Camera& view_camera,
                                                          const SegmentationQuery& query,
                                                          cudaStream_t stream) {
    SegmentationResult result;
    result.width = width;
    result.height = height;

    uint8_t* d_sam_mask;
    float* d_density_proj;
    float* d_depth_proj;
    uint8_t* d_refined_mask;
    float* d_uncertainty;
    float* d_density_mask;
    uint8_t* d_tmp_buffer;
    float* d_iou;
    float3* d_center;
    float* d_avg_density;
    int* d_count;

    size_t pix = width * height;
    cudaMalloc(&d_sam_mask, pix * sizeof(uint8_t));
    cudaMalloc(&d_density_proj, pix * sizeof(float));
    cudaMalloc(&d_depth_proj, pix * sizeof(float));
    cudaMalloc(&d_refined_mask, pix * sizeof(uint8_t));
    cudaMalloc(&d_uncertainty, pix * sizeof(float));
    cudaMalloc(&d_density_mask, pix * sizeof(float));
    cudaMalloc(&d_tmp_buffer, pix * sizeof(uint8_t));
    cudaMalloc(&d_iou, sizeof(float));
    cudaMalloc(&d_center, sizeof(float3));
    cudaMalloc(&d_avg_density, sizeof(float));
    cudaMalloc(&d_count, sizeof(int));

    cudaMemcpyAsync(d_sam_mask, sam_mask, pix * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);

    compute_density_projection(view_camera, width, height, d_density_proj, d_depth_proj, stream);

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    refine_sam_mask_kernel<<<grid, block, 0, stream>>>(
        d_sam_mask, d_density_proj, d_depth_proj,
        width, height,
        config_.density_threshold,
        config_.edge_density_threshold,
        d_refined_mask, d_uncertainty, d_density_mask
    );

    uint8_t* current = d_refined_mask;
    uint8_t* tmp = d_tmp_buffer;
    for (int i = 0; i < config_.erosion_iterations; i++) {
        morphological_erode_kernel<<<grid, block, 0, stream>>>(
            current, tmp, width, height, 1
        );
        uint8_t* swp = current; current = tmp; tmp = swp;
    }

    for (int i = 0; i < config_.dilation_iterations; i++) {
        morphological_dilate_kernel<<<grid, block, 0, stream>>>(
            current, tmp, width, height, 1
        );
        uint8_t* swp = current; current = tmp; tmp = swp;
    }

    if (current != d_refined_mask) {
        cudaMemcpyAsync(d_refined_mask, current, pix * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream);
    }

    compute_iou_kernel<<<1, 256, 0, stream>>>(
        d_sam_mask, d_refined_mask, width, height, d_iou
    );

    compute_object_center_kernel<<<1, 256, 0, stream>>>(
        d_refined_mask, d_depth_proj, view_camera, width, height,
        d_center, d_avg_density, d_count
    );

    result.refined_mask = new uint8_t[pix];
    result.uncertainty_map = new float[pix];
    result.density_mask = new float[pix];
    result.edge_mask = new uint8_t[pix];
    result.object_center = new float3;

    cudaMemcpyAsync(result.refined_mask, d_refined_mask, pix * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(result.uncertainty_map, d_uncertainty, pix * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(result.density_mask, d_density_mask, pix * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(result.edge_mask, d_sam_mask, pix * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream);

    float h_iou;
    float3 h_center;
    float h_avg_density;
    int h_count;
    cudaMemcpyAsync(&h_iou, d_iou, sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&h_center, d_center, sizeof(float3), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&h_avg_density, d_avg_density, sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(&h_count, d_count, sizeof(int), cudaMemcpyDeviceToHost, stream);

    cudaStreamSynchronize(stream);

    result.mask_iou = h_iou;
    result.num_foreground_pixels = h_count;
    result.average_density = h_avg_density;
    *result.object_center = h_center;

    int edge_count = 0;
    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {
            int idx = y * width + x;
            uint8_t v = result.refined_mask[idx];
            bool is_edge = false;
            for (int dy = -1; dy <= 1 && !is_edge; dy++) {
                for (int dx = -1; dx <= 1 && !is_edge; dx++) {
                    if (dx == 0 && dy == 0) continue;
                    if (result.refined_mask[(y + dy) * width + (x + dx)] != v) {
                        is_edge = true;
                    }
                }
            }
            result.edge_mask[idx] = is_edge ? 255 : 0;
            if (is_edge) edge_count++;
        }
    }

    cudaFree(d_sam_mask);
    cudaFree(d_density_proj);
    cudaFree(d_depth_proj);
    cudaFree(d_refined_mask);
    cudaFree(d_uncertainty);
    cudaFree(d_density_mask);
    cudaFree(d_tmp_buffer);
    cudaFree(d_iou);
    cudaFree(d_center);
    cudaFree(d_avg_density);
    cudaFree(d_count);

    return result;
}

int ObjectManipulator::select_object(int screen_x, int screen_y,
                                      const Camera& view_camera,
                                      cudaStream_t stream) {
    if (!density_grid_) return -1;

    float hit_depth;
    float ndc_x = ((float)screen_x + 0.5f - view_camera.cx) / view_camera.fx;
    float ndc_y = ((float)screen_y + 0.5f - view_camera.cy) / view_camera.fy;
    float3 ndc = make_float3(ndc_x, ndc_y, 1.0f);
    float3 R[3];
    R[0] = make_float3(view_camera.c2w[0], view_camera.c2w[4], view_camera.c2w[8]);
    R[1] = make_float3(view_camera.c2w[1], view_camera.c2w[5], view_camera.c2w[9]);
    R[2] = make_float3(view_camera.c2w[2], view_camera.c2w[6], view_camera.c2w[10]);
    float3 origin = make_float3(view_camera.c2w[3], view_camera.c2w[7], view_camera.c2w[11]);
    float3 dir = normalize(R[0] * ndc.x + R[1] * ndc.y + R[2] * ndc.z);

    float max_density = raycast_density(origin, dir, density_grid_,
                                         density_res_[0], density_res_[1], density_res_[2],
                                         scene_aabb_, config_.density_threshold,
                                         config_.num_ray_samples, 50.0f, hit_depth);

    return max_density > config_.density_threshold ? 0 : -1;
}

void ObjectManipulator::compute_object_bounding_box(const uint8_t* refined_mask,
                                                    int width, int height,
                                                    const Camera& view_camera,
                                                    AABB& out_aabb,
                                                    float3& out_center,
                                                    cudaStream_t stream) {
    if (!density_grid_) {
        out_aabb = { -0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f };
        out_center = make_float3(0, 0, 0);
        return;
    }

    float* d_depth_proj;
    float3* d_center;
    int* d_count;
    cudaMalloc(&d_depth_proj, width * height * sizeof(float));
    cudaMalloc(&d_center, sizeof(float3));
    cudaMalloc(&d_count, sizeof(int));

    float* d_density_proj;
    cudaMalloc(&d_density_proj, width * height * sizeof(float));
    compute_density_projection(view_camera, width, height, d_density_proj, d_depth_proj, stream);

    uint8_t* d_mask;
    cudaMalloc(&d_mask, width * height * sizeof(uint8_t));
    cudaMemcpyAsync(d_mask, refined_mask, width * height * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);

    float* d_avg_density;
    cudaMalloc(&d_avg_density, sizeof(float));

    compute_object_center_kernel<<<1, 256, 0, stream>>>(
        d_mask, d_depth_proj, view_camera, width, height,
        d_center, d_avg_density, d_count
    );

    float3 h_center;
    cudaMemcpyAsync(&h_center, d_center, sizeof(float3), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    float3 R[3];
    R[0] = make_float3(view_camera.c2w[0], view_camera.c2w[4], view_camera.c2w[8]);
    R[1] = make_float3(view_camera.c2w[1], view_camera.c2w[5], view_camera.c2w[9]);
    R[2] = make_float3(view_camera.c2w[2], view_camera.c2w[6], view_camera.c2w[10]);
    float3 origin = make_float3(view_camera.c2w[3], view_camera.c2w[7], view_camera.c2w[11]);

    int min_x = width, max_x = -1;
    int min_y = height, max_y = -1;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (refined_mask[y * width + x] > 128) {
                min_x = min(min_x, x);
                max_x = max(max_x, x);
                min_y = min(min_y, y);
                max_y = max(max_y, y);
            }
        }
    }

    float radius = 0.3f;
    if (min_x < max_x && min_y < max_y) {
        int cx = (min_x + max_x) / 2;
        int cy = (min_y + max_y) / 2;
        float depth;
        cudaMemcpyAsync(&depth, d_depth_proj + cy * width + cx, sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        float ndc_x = ((float)cx + 0.5f - view_camera.cx) / view_camera.fx;
        float ndc_y = ((float)cy + 0.5f - view_camera.cy) / view_camera.fy;
        float3 ndc = make_float3(ndc_x, ndc_y, 1.0f);
        float3 dir = normalize(R[0] * ndc.x + R[1] * ndc.y + R[2] * ndc.z);
        h_center = origin + dir * depth;

        float size = max(max_x - min_x, max_y - min_y) / (float)width * depth * 0.5f;
        radius = max(0.1f, size);
    }

    out_aabb.min_x = h_center.x - radius;
    out_aabb.min_y = h_center.y - radius;
    out_aabb.min_z = h_center.z - radius;
    out_aabb.max_x = h_center.x + radius;
    out_aabb.max_y = h_center.y + radius;
    out_aabb.max_z = h_center.z + radius;
    out_center = h_center;

    cudaFree(d_depth_proj);
    cudaFree(d_density_proj);
    cudaFree(d_mask);
    cudaFree(d_center);
    cudaFree(d_count);
    cudaFree(d_avg_density);
}

void ObjectManipulator::free_result(SegmentationResult& result) {
    if (result.refined_mask) { delete[] result.refined_mask; result.refined_mask = nullptr; }
    if (result.uncertainty_map) { delete[] result.uncertainty_map; result.uncertainty_map = nullptr; }
    if (result.density_mask) { delete[] result.density_mask; result.density_mask = nullptr; }
    if (result.edge_mask) { delete[] result.edge_mask; result.edge_mask = nullptr; }
    if (result.object_center) { delete result.object_center; result.object_center = nullptr; }
}

}
