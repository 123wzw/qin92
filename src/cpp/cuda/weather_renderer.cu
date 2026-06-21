#include "weather_renderer.h"
#include <curand_kernel.h>
#include <cmath>

namespace nerstudio {

__global__ void init_rand_states_kernel(curandState* states, int count, unsigned long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    curand_init(seed + idx, 0, 0, &states[idx]);
}

__global__ void update_rain_kernel(WeatherParticle* particles, int max_count,
                                    int* count, float dt, float3 origin,
                                    float spread, float speed, float ground_y,
                                    curandState* rand_states) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_count) return;

    if (idx < *count) {
        WeatherParticle& p = particles[idx];
        p.position[1] += p.velocity[1] * dt;
        p.position[0] += p.velocity[0] * dt;
        p.position[2] += p.velocity[2] * dt;
        p.life -= dt;

        if (p.position[1] < ground_y || p.life <= 0) {
            curandState local = rand_states[idx % 1024];
            p.position[0] = origin.x + (curand_uniform(&local) - 0.5f) * spread;
            p.position[1] = origin.y + curand_uniform(&local) * spread * 0.5f;
            p.position[2] = origin.z + (curand_uniform(&local) - 0.5f) * spread;
            p.velocity[0] = (curand_uniform(&local) - 0.5f) * 0.5f;
            p.velocity[1] = -speed - curand_uniform(&local) * 2.0f;
            p.velocity[2] = (curand_uniform(&local) - 0.5f) * 0.5f;
            p.life = curand_uniform(&local) * 3.0f + 1.0f;
            p.size = 0.01f + curand_uniform(&local) * 0.02f;
            rand_states[idx % 1024] = local;
        }
    }
}

__global__ void update_snow_kernel(WeatherParticle* particles, int max_count,
                                    int* count, float dt, float3 origin,
                                    float spread, float speed, float ground_y,
                                    curandState* rand_states) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_count) return;

    if (idx < *count) {
        WeatherParticle& p = particles[idx];
        float t = p.life;
        p.position[0] += p.velocity[0] * dt + sinf(t * 2.0f) * 0.01f;
        p.position[1] += p.velocity[1] * dt;
        p.position[2] += p.velocity[2] * dt + cosf(t * 1.5f) * 0.01f;
        p.life -= dt;

        if (p.position[1] < ground_y || p.life <= 0) {
            curandState local = rand_states[idx % 1024];
            p.position[0] = origin.x + (curand_uniform(&local) - 0.5f) * spread;
            p.position[1] = origin.y + curand_uniform(&local) * spread * 0.5f;
            p.position[2] = origin.z + (curand_uniform(&local) - 0.5f) * spread;
            p.velocity[0] = (curand_uniform(&local) - 0.5f) * 1.0f;
            p.velocity[1] = -speed - curand_uniform(&local) * 0.5f;
            p.velocity[2] = (curand_uniform(&local) - 0.5f) * 1.0f;
            p.life = curand_uniform(&local) * 5.0f + 2.0f;
            p.size = 0.02f + curand_uniform(&local) * 0.05f;
            rand_states[idx % 1024] = local;
        }
    }
}

__global__ void render_rain_kernel(const WeatherParticle* particles, int count,
                                    float* output, int W, int H,
                                    const Camera cam) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    const WeatherParticle& p = particles[idx];

    float3 pos = make_float3(p.position[0], p.position[1], p.position[2]);

    float3 R[3];
    R[0] = make_float3(cam.c2w[0], cam.c2w[4], cam.c2w[8]);
    R[1] = make_float3(cam.c2w[1], cam.c2w[5], cam.c2w[9]);
    R[2] = make_float3(cam.c2w[2], cam.c2w[6], cam.c2w[10]);
    float3 origin = make_float3(cam.c2w[3], cam.c2w[7], cam.c2w[11]);

    float3 to_p = pos - origin;
    float3 cam_z = R[2];
    float depth = dot(to_p, cam_z);
    if (depth < 0.1f) return;

    float3 ndc3 = make_float3(
        dot(to_p, R[0]) / depth,
        dot(to_p, R[1]) / depth,
        1.0f
    );

    int px = (int)((ndc3.x * cam.fx + cam.cx + 0.5f));
    int py = (int)((ndc3.y * cam.fy + cam.cy + 0.5f));

    if (px < 0 || px >= W || py < 0 || py >= H) return;

    float alpha = min(1.0f, 0.5f / (depth * 0.1f + 1.0f));

    int pidx = (py * W + px) * 3;
    atomicAdd(&output[pidx + 0], 0.6f * alpha);
    atomicAdd(&output[pidx + 1], 0.7f * alpha);
    atomicAdd(&output[pidx + 2], 0.9f * alpha);

    if (py + 1 < H) {
        int pidx2 = ((py + 1) * W + px) * 3;
        atomicAdd(&output[pidx2 + 0], 0.5f * alpha);
        atomicAdd(&output[pidx2 + 1], 0.6f * alpha);
        atomicAdd(&output[pidx2 + 2], 0.85f * alpha);
    }
}

__global__ void render_snow_kernel(const WeatherParticle* particles, int count,
                                    float* output, int W, int H,
                                    const Camera cam) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    const WeatherParticle& p = particles[idx];

    float3 pos = make_float3(p.position[0], p.position[1], p.position[2]);

    float3 R[3];
    R[0] = make_float3(cam.c2w[0], cam.c2w[4], cam.c2w[8]);
    R[1] = make_float3(cam.c2w[1], cam.c2w[5], cam.c2w[9]);
    R[2] = make_float3(cam.c2w[2], cam.c2w[6], cam.c2w[10]);
    float3 origin = make_float3(cam.c2w[3], cam.c2w[7], cam.c2w[11]);

    float3 to_p = pos - origin;
    float3 cam_z = R[2];
    float depth = dot(to_p, cam_z);
    if (depth < 0.1f) return;

    float3 ndc3 = make_float3(
        dot(to_p, R[0]) / depth,
        dot(to_p, R[1]) / depth,
        1.0f
    );

    int px = (int)((ndc3.x * cam.fx + cam.cx + 0.5f));
    int py = (int)((ndc3.y * cam.fy + cam.cy + 0.5f));

    if (px < 0 || px >= W || py < 0 || py >= H) return;

    float alpha = min(1.0f, 0.8f / (depth * 0.05f + 1.0f));

    int pidx = (py * W + px) * 3;
    atomicAdd(&output[pidx + 0], 0.95f * alpha);
    atomicAdd(&output[pidx + 1], 0.97f * alpha);
    atomicAdd(&output[pidx + 2], 1.0f * alpha);
}

__global__ void apply_wetness_kernel(float* roughness_grid, int W, int H,
                                      float wetness, float roughness_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= W * H) return;

    float rough = roughness_grid[idx];
    rough = max(0.01f, rough + roughness_factor * wetness);
    roughness_grid[idx] = rough;
}

WeatherRenderer::WeatherRenderer(const WeatherEffectConfig& config) : config_(config) {}

WeatherRenderer::~WeatherRenderer() {
    if (rain_particles_) cudaFree(rain_particles_);
    if (snow_particles_) cudaFree(snow_particles_);
    if (rand_states_) cudaFree(rand_states_);
}

void WeatherRenderer::init(const AABB& scene_aabb) {
    scene_aabb_ = scene_aabb;

    cudaMalloc(&rain_particles_, config_.max_rain_particles * sizeof(WeatherParticle));
    cudaMalloc(&snow_particles_, config_.max_snow_particles * sizeof(WeatherParticle));
    cudaMalloc(&rand_states_, 1024 * sizeof(curandState));

    cudaMemset(rain_particles_, 0, config_.max_rain_particles * sizeof(WeatherParticle));
    cudaMemset(snow_particles_, 0, config_.max_snow_particles * sizeof(WeatherParticle));

    init_rand_states_kernel<<<1, 1024>>>(rand_states_, 1024, 42);
}

void WeatherRenderer::set_weather(float rain_intensity, float snow_intensity, float wetness) {
    rain_intensity_ = rain_intensity;
    snow_intensity_ = snow_intensity;
    wetness_ = wetness;

    rain_count_ = (int)(config_.max_rain_particles * rain_intensity);
    snow_count_ = (int)(config_.max_snow_particles * snow_intensity);
}

void WeatherRenderer::update_particles(float dt, cudaStream_t stream) {
    float3 center = make_float3(
        (scene_aabb_.min_x + scene_aabb_.max_x) * 0.5f,
        scene_aabb_.max_y + 2.0f,
        (scene_aabb_.min_z + scene_aabb_.max_z) * 0.5f
    );

    if (rain_count_ > 0) {
        int* d_rain_count;
        cudaMalloc(&d_rain_count, sizeof(int));
        cudaMemcpyAsync(d_rain_count, &rain_count_, sizeof(int), cudaMemcpyHostToDevice, stream);

        dim3 block(256);
        dim3 grid((config_.max_rain_particles + block.x - 1) / block.x);
        update_rain_kernel<<<grid, block, 0, stream>>>(
            rain_particles_, config_.max_rain_particles, d_rain_count,
            dt, center, config_.rain_spread, config_.rain_speed,
            scene_aabb_.min_y, rand_states_
        );
        cudaFree(d_rain_count);
    }

    if (snow_count_ > 0) {
        int* d_snow_count;
        cudaMalloc(&d_snow_count, sizeof(int));
        cudaMemcpyAsync(d_snow_count, &snow_count_, sizeof(int), cudaMemcpyHostToDevice, stream);

        dim3 block(256);
        dim3 grid((config_.max_snow_particles + block.x - 1) / block.x);
        update_snow_kernel<<<grid, block, 0, stream>>>(
            snow_particles_, config_.max_snow_particles, d_snow_count,
            dt, center, config_.snow_spread, config_.snow_speed,
            scene_aabb_.min_y, rand_states_
        );
        cudaFree(d_snow_count);
    }
}

void WeatherRenderer::render_particles(float* output_image, int width, int height,
                                         const Camera& camera, cudaStream_t stream) {
    if (rain_count_ > 0) {
        dim3 block(256);
        dim3 grid((rain_count_ + block.x - 1) / block.x);
        render_rain_kernel<<<grid, block, 0, stream>>>(
            rain_particles_, rain_count_, output_image, width, height, camera
        );
    }

    if (snow_count_ > 0) {
        dim3 block(256);
        dim3 grid((snow_count_ + block.x - 1) / block.x);
        render_snow_kernel<<<grid, block, 0, stream>>>(
            snow_particles_, snow_count_, output_image, width, height, camera
        );
    }
}

void WeatherRenderer::apply_ground_wetness(float* roughness_grid, int width, int height,
                                             float wetness, cudaStream_t stream) {
    if (wetness < 0.01f) return;
    int total = width * height;
    dim3 block(256);
    dim3 grid((total + block.x - 1) / block.x);
    apply_wetness_kernel<<<grid, block, 0, stream>>>(
        roughness_grid, width, height, wetness, config_.wetness_roughness_factor
    );
}

void WeatherRenderer::apply_snow_cover(float* density_grid, int resolution,
                                         const AABB& aabb, float snow_height,
                                         cudaStream_t stream) {
    if (snow_height <= 0.001f) return;
    int total = resolution * resolution * resolution;
    dim3 block(256);
    dim3 grid((total + block.x - 1) / block.x);

    for (int idx = 0; idx < total; idx++) {
        int iz = idx / (resolution * resolution);
        int iy = (idx / resolution) % resolution;
        float range_y = aabb.max_y - aabb.min_y;
        float gy = (float)iy / (resolution - 1);
        float world_y = aabb.min_y + gy * range_y;
        if (world_y <= aabb.min_y + snow_height) {
            float val;
            cudaMemcpyAsync(&val, density_grid + idx, sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            if (val < 0.8f) {
                float new_val = 0.8f;
                cudaMemcpyAsync(density_grid + idx, &new_val, sizeof(float), cudaMemcpyHostToDevice, stream);
            }
        }
    }
}

}
