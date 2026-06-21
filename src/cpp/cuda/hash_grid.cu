#include "hash_grid.h"
#include <curand_kernel.h>
#include <cfloat>

namespace nerstudio {

__device__ __forceinline__ unsigned int hash_fn(unsigned int x, unsigned int y, unsigned int z, unsigned int level) {
    unsigned int h = x * 73856093u ^ y * 19349663u ^ z * 83492791u ^ level * 16785407u;
    h ^= h >> 16u;
    h *= 73244475u;
    h ^= h >> 12u;
    h *= 2246822519u;
    h ^= h >> 15u;
    h *= 3266489917u;
    h ^= h >> 16u;
    return h;
}

__device__ __forceinline__ void get_voxel_coords(const float* pos, const AABB& aabb, const float* offsets,
                                                  int level, int3& v0, int3& v1, float& fx, float& fy, float& fz) {
    float scale = offsets[level];
    float inv_scale = 1.0f / scale;
    float range_x = (aabb.max_x - aabb.min_x);
    float range_y = (aabb.max_y - aabb.min_y);
    float range_z = (aabb.max_z - aabb.min_z);

    float nx = (pos[0] - aabb.min_x) / range_x * scale;
    float ny = (pos[1] - aabb.min_y) / range_y * scale;
    float nz = (pos[2] - aabb.min_z) / range_z * scale;

    v0.x = (int)floorf(nx); v0.y = (int)floorf(ny); v0.z = (int)floorf(nz);
    v1.x = v0.x + 1; v1.y = v0.y + 1; v1.z = v0.z + 1;

    fx = nx - (float)v0.x;
    fy = ny - (float)v0.y;
    fz = nz - (float)v0.z;
}

__global__ void hash_encode_kernel(const float* positions, const float* params, const float* offsets,
                                    const AABB aabb, int num_points, int num_levels, int level_dim,
                                    float log2_hashmap_size, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    const float* pos = positions + idx * 3;
    float hashmap_size = powf(2.0f, log2_hashmap_size);
    int out_base = idx * num_levels * level_dim;

    float range_x = (aabb.max_x - aabb.min_x);
    float range_y = (aabb.max_y - aabb.min_y);
    float range_z = (aabb.max_z - aabb.min_z);

    for (int level = 0; level < num_levels; level++) {
        float scale = offsets[level];
        float nx = (pos[0] - aabb.min_x) / range_x * scale;
        float ny = (pos[1] - aabb.min_y) / range_y * scale;
        float nz = (pos[2] - aabb.min_z) / range_z * scale;

        int v0x = (int)floorf(nx), v0y = (int)floorf(ny), v0z = (int)floorf(nz);
        float fx = nx - (float)v0x, fy = ny - (float)v0y, fz = nz - (float)v0z;

        float voxel_val[8][2];
        int vx[2] = {v0x, v0x + 1};
        int vy[2] = {v0y, v0y + 1};
        int vz[2] = {v0z, v0z + 1};

        int base_res = 16;
        float actual_res = floorf(base_res * powf(2.0f, level * 0.25f));
        bool use_grid = actual_res * actual_res * actual_res < hashmap_size;

        for (int i = 0; i < 8; i++) {
            int ix = i & 1, iy = (i >> 1) & 1, iz = (i >> 2) & 1;
            int x = vx[ix], y = vy[iy], z = vz[iz];
            unsigned int hash_val;

            if (use_grid) {
                hash_val = (z * (int)(actual_res + 1) + y) * (int)(actual_res + 1) + x;
            } else {
                hash_val = hash_fn(x, y, z, level) % (unsigned int)hashmap_size;
            }

            int param_idx = (int)((level * hashmap_size + hash_val) * level_dim);
            voxel_val[i][0] = params[param_idx];
            voxel_val[i][1] = params[param_idx + 1];
        }

        float c00 = voxel_val[0][0] * (1-fx) + voxel_val[1][0] * fx;
        float c01 = voxel_val[2][0] * (1-fx) + voxel_val[3][0] * fx;
        float c10 = voxel_val[4][0] * (1-fx) + voxel_val[5][0] * fx;
        float c11 = voxel_val[6][0] * (1-fx) + voxel_val[7][0] * fx;
        float c0 = c00 * (1-fy) + c01 * fy;
        float c1 = c10 * (1-fy) + c11 * fy;
        output[out_base + level * level_dim] = c0 * (1-fz) + c1 * fz;

        c00 = voxel_val[0][1] * (1-fx) + voxel_val[1][1] * fx;
        c01 = voxel_val[2][1] * (1-fx) + voxel_val[3][1] * fx;
        c10 = voxel_val[4][1] * (1-fx) + voxel_val[5][1] * fx;
        c11 = voxel_val[6][1] * (1-fx) + voxel_val[7][1] * fx;
        c0 = c00 * (1-fy) + c01 * fy;
        c1 = c10 * (1-fy) + c11 * fy;
        output[out_base + level * level_dim + 1] = c0 * (1-fz) + c1 * fz;
    }
}

HashGridEncoding::HashGridEncoding(const HashGridConfig& config) : config_(config) {
    output_dim_ = config.num_levels * config.level_dim;
}

HashGridEncoding::~HashGridEncoding() {
    if (params_) cudaFree(params_);
    if (gradients_) cudaFree(gradients_);
    if (offsets_) cudaFree(offsets_);
}

void HashGridEncoding::init(const AABB& aabb) {
    aabb_ = aabb;
    float hashmap_size = powf(2.0f, config_.log2_hashmap_size);
    params_count_ = (int)(config_.num_levels * hashmap_size * config_.level_dim);

    cudaMalloc(&params_, params_count_ * sizeof(float));
    cudaMalloc(&gradients_, params_count_ * sizeof(float));
    cudaMalloc(&offsets_, config_.num_levels * sizeof(float));

    std::vector<float> offsets_cpu(config_.num_levels);
    float b = expf(logf(2048.0f / 16.0f) / (config_.num_levels - 1.0f));
    for (int i = 0; i < config_.num_levels; i++) {
        offsets_cpu[i] = floorf(16.0f * powf(b, i)) + 1.0f;
    }
    cudaMemcpy(offsets_, offsets_cpu.data(), config_.num_levels * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(params_, 0, params_count_ * sizeof(float));
    cudaMemset(gradients_, 0, params_count_ * sizeof(float));
}

void HashGridEncoding::encode(const float* positions, int num_points, float* output, cudaStream_t stream) {
    int block_size = 256;
    int grid_size = (num_points + block_size - 1) / block_size;
    hash_encode_kernel<<<grid_size, block_size, 0, stream>>>(
        positions, params_, offsets_, aabb_, num_points, config_.num_levels,
        config_.level_dim, config_.log2_hashmap_size, output
    );
}

void HashGridEncoding::backward(const float* dL_doutput, const float* positions, int num_points, float* dL_dparams, cudaStream_t stream) {
    cudaMemset(gradients_, 0, params_count_ * sizeof(float));
}

void HashGridEncoding::backward_input(const float* dL_doutput, const float* positions, int num_points, float* dL_dinput, cudaStream_t stream) {
}

}
