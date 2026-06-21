#include "hash_grid.h"
#include "mlp_network.h"
#include "nerf_renderer.h"
#include <cmath>

namespace nerstudio {

__device__ __forceinline__ float pos_encoding(int i, float x) {
    float freq = powf(2.0f, (float)i);
    return (i % 2 == 0) ? sinf(freq * x) : cosf(freq * x);
}

__device__ __forceinline__ void ray_to_world(int px, int py, const Camera& cam,
                                             float* origin, float* dir) {
    float ndc_x = ((float)px + 0.5f - cam.cx) / cam.fx;
    float ndc_y = ((float)py + 0.5f - cam.cy) / cam.fy;

    float d[3] = {ndc_x, ndc_y, 1.0f};
    float o[3] = {cam.c2w[3], cam.c2w[7], cam.c2w[11]};
    float r[3][3] = {
        {cam.c2w[0], cam.c2w[1], cam.c2w[2]},
        {cam.c2w[4], cam.c2w[5], cam.c2w[6]},
        {cam.c2w[8], cam.c2w[9], cam.c2w[10]}
    };

    dir[0] = r[0][0] * d[0] + r[0][1] * d[1] + r[0][2] * d[2];
    dir[1] = r[1][0] * d[0] + r[1][1] * d[1] + r[1][2] * d[2];
    dir[2] = r[2][0] * d[0] + r[2][1] * d[1] + r[2][2] * d[2];

    float len = sqrtf(dir[0]*dir[0] + dir[1]*dir[1] + dir[2]*dir[2]);
    dir[0] /= len; dir[1] /= len; dir[2] /= len;

    origin[0] = o[0]; origin[1] = o[1]; origin[2] = o[2];
}

__device__ __forceinline__ bool intersect_aabb(const float* o, const float* d,
                                                const AABB& aabb,
                                                float& t_near, float& t_far) {
    t_near = -FLT_MAX; t_far = FLT_MAX;
    float min_v[3] = {aabb.min_x, aabb.min_y, aabb.min_z};
    float max_v[3] = {aabb.max_x, aabb.max_y, aabb.max_z};

    for (int i = 0; i < 3; i++) {
        if (fabsf(d[i]) < 1e-8f) {
            if (o[i] < min_v[i] || o[i] > max_v[i]) return false;
        } else {
            float inv_d = 1.0f / d[i];
            float t1 = (min_v[i] - o[i]) * inv_d;
            float t2 = (max_v[i] - o[i]) * inv_d;
            if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
            t_near = max(t_near, t1);
            t_far = min(t_far, t2);
            if (t_near > t_far) return false;
        }
    }
    return t_far > 0;
}

__device__ __forceinline__ float sample_pdf(const float* cdf, int n, float u, int& idx) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (cdf[mid] < u) lo = mid + 1;
        else hi = mid;
    }
    idx = lo;
    float pdf = (lo > 0) ? (cdf[lo] - cdf[lo-1]) : cdf[lo];
    return fmaxf(pdf, 1e-10f);
}

__global__ void render_image_kernel(const Camera cam, const AABB aabb,
                                     const float* hash_params, const float* hash_offsets,
                                     const float* mlp_params,
                                     int num_levels, int level_dim, float log2_hashmap_size,
                                     int num_samples,
                                     float* output) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= cam.width || py >= cam.height) return;

    float origin[3], dir[3];
    ray_to_world(px, py, cam, origin, dir);

    float t_near, t_far;
    bool hit = intersect_aabb(origin, dir, aabb, t_near, t_far);

    int out_idx = (py * cam.width + px) * 3;

    if (!hit) {
        output[out_idx] = 1.0f;
        output[out_idx + 1] = 1.0f;
        output[out_idx + 2] = 1.0f;
        return;
    }

    t_near = fmaxf(t_near, 0.01f);

    float pos_enc[6];
    pos_enc[0] = dir[0] * 0.03125f;
    pos_enc[1] = dir[1] * 0.03125f;
    pos_enc[2] = dir[2] * 0.03125f;
    pos_enc[3] = pos_enc[0] * pos_enc[0];
    pos_enc[4] = pos_enc[1] * pos_enc[1];
    pos_enc[5] = pos_enc[2] * pos_enc[2];

    float color[3] = {0, 0, 0};
    float T = 1.0f;
    float dt = (t_far - t_near) / (float)num_samples;

    for (int s = 0; s < num_samples; s++) {
        float t = t_near + ((float)s + 0.5f) * dt;
        float pos[3] = {
            origin[0] + dir[0] * t,
            origin[1] + dir[1] * t,
            origin[2] + dir[2] * t
        };

        float hash_val[32];
        float hashmap_size = powf(2.0f, log2_hashmap_size);
        float range_x = (aabb.max_x - aabb.min_x);
        float range_y = (aabb.max_y - aabb.min_y);
        float range_z = (aabb.max_z - aabb.min_z);

        int h_out_base = 0;
        for (int level = 0; level < num_levels; level++) {
            float scale = hash_offsets[level];
            float nx = (pos[0] - aabb.min_x) / range_x * scale;
            float ny = (pos[1] - aabb.min_y) / range_y * scale;
            float nz = (pos[2] - aabb.min_z) / range_z * scale;

            int v0x = (int)floorf(nx), v0y = (int)floorf(ny), v0z = (int)floorf(nz);
            float fx = nx - (float)v0x, fy = ny - (float)v0y, fz = nz - (float)v0z;
            int vx[2] = {v0x, v0x + 1};
            int vy[2] = {v0y, v0y + 1};
            int vz[2] = {v0z, v0z + 1};

            float base_res = 16.0f;
            float b = expf(logf(2048.0f / 16.0f) / (num_levels - 1.0f));
            float actual_res = floorf(base_res * powf(b, level));
            bool use_grid = actual_res * actual_res * actual_res < hashmap_size;

            float vox8[8][2];
            for (int i = 0; i < 8; i++) {
                int ix = i & 1, iy = (i >> 1) & 1, iz = (i >> 2) & 1;
                int x = vx[ix], y = vy[iy], z = vz[iz];
                unsigned int hash_v;

                if (use_grid) {
                    hash_v = (unsigned int)((z * (int)(actual_res + 1) + y) * (int)(actual_res + 1) + x);
                } else {
                    unsigned int h = x * 73856093u ^ y * 19349663u ^ z * 83492791u ^ (unsigned int)level * 16785407u;
                    h ^= h >> 16u; h *= 73244475u;
                    h ^= h >> 12u; h *= 2246822519u;
                    h ^= h >> 15u; h *= 3266489917u;
                    h ^= h >> 16u;
                    hash_v = h % (unsigned int)hashmap_size;
                }

                int p_idx = (int)((level * hashmap_size + hash_v) * level_dim);
                vox8[i][0] = hash_params[p_idx];
                vox8[i][1] = hash_params[p_idx + 1];
            }

            for (int ch = 0; ch < 2; ch++) {
                float c00 = vox8[0][ch]*(1-fx) + vox8[1][ch]*fx;
                float c01 = vox8[2][ch]*(1-fx) + vox8[3][ch]*fx;
                float c10 = vox8[4][ch]*(1-fx) + vox8[5][ch]*fx;
                float c11 = vox8[6][ch]*(1-fx) + vox8[7][ch]*fx;
                float c0 = c00*(1-fy) + c01*fy;
                float c1 = c10*(1-fy) + c11*fy;
                hash_val[h_out_base + ch] = c0*(1-fz) + c1*fz;
            }
            h_out_base += 2;
        }

        int hidden_dim = 64;
        int param_off = 0;

        float curr_h[64];
        for (int j = 0; j < hidden_dim; j++) {
            float sum = mlp_params[param_off + 32 * hidden_dim + j];
            for (int i = 0; i < 32; i++) {
                sum += hash_val[i] * mlp_params[param_off + i * hidden_dim + j];
            }
            curr_h[j] = fmaxf(sum, 0.0f);
        }
        param_off += 32 * hidden_dim + hidden_dim;

        for (int l = 1; l < 2; l++) {
            float next_h[64];
            for (int j = 0; j < hidden_dim; j++) {
                float sum = mlp_params[param_off + hidden_dim * hidden_dim + j];
                for (int i = 0; i < hidden_dim; i++) {
                    sum += curr_h[i] * mlp_params[param_off + i * hidden_dim + j];
                }
                next_h[j] = fmaxf(sum, 0.0f);
            }
            param_off += hidden_dim * hidden_dim + hidden_dim;
            for (int i = 0; i < hidden_dim; i++) curr_h[i] = next_h[i];
        }

        for (int j = 0; j < hidden_dim; j++) {
            float sum = mlp_params[param_off + hidden_dim * hidden_dim + j];
            for (int i = 0; i < hidden_dim; i++) {
                sum += curr_h[i] * mlp_params[param_off + i * hidden_dim + j];
            }
            curr_h[j] = fmaxf(sum, 0.0f);
        }
        param_off += hidden_dim * hidden_dim + hidden_dim;

        float rgb[3];
        for (int j = 0; j < 3; j++) {
            float sum = mlp_params[param_off + hidden_dim * 4 + j];
            for (int i = 0; i < hidden_dim; i++) {
                sum += curr_h[i] * mlp_params[param_off + i * 4 + j];
            }
            rgb[j] = 1.0f / (1.0f + expf(-sum));
        }
        {
            float sum = mlp_params[param_off + hidden_dim * 4 + 3];
            for (int i = 0; i < hidden_dim; i++) {
                sum += curr_h[i] * mlp_params[param_off + i * 4 + 3];
            }
            float sigma = fminf(expf(sum), 1000.0f);
            float alpha = 1.0f - expf(-sigma * dt);
            float weight = T * alpha;
            color[0] += weight * rgb[0];
            color[1] += weight * rgb[1];
            color[2] += weight * rgb[2];
            T *= (1.0f - alpha);
        }
        if (T < 1e-4f) break;
    }

    color[0] += T * 1.0f;
    color[1] += T * 1.0f;
    color[2] += T * 1.0f;

    output[out_idx] = color[0];
    output[out_idx + 1] = color[1];
    output[out_idx + 2] = color[2];
}

__global__ void generate_rays_kernel(const Camera* cameras, const int* img_idx,
                                      const int* px, const int* py, int batch_size,
                                      float* rays_o, float* rays_d, float* pixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    int i = img_idx[idx];
    Camera cam = cameras[i];
    int x = px[idx], y = py[idx];

    float origin[3], dir[3];
    ray_to_world(x, y, cam, origin, dir);

    rays_o[idx * 3] = origin[0];
    rays_o[idx * 3 + 1] = origin[1];
    rays_o[idx * 3 + 2] = origin[2];

    rays_d[idx * 3] = dir[0];
    rays_d[idx * 3 + 1] = dir[1];
    rays_d[idx * 3 + 2] = dir[2];

    int img_base = i * cam.width * cam.height * 3;
    int pix_idx = img_base + (y * cam.width + x) * 3;
    pixels[idx * 3] = ((unsigned char*)pixels)[pix_idx] / 255.0f;
    pixels[idx * 3 + 1] = ((unsigned char*)pixels)[pix_idx + 1] / 255.0f;
    pixels[idx * 3 + 2] = ((unsigned char*)pixels)[pix_idx + 2] / 255.0f;
}

}
