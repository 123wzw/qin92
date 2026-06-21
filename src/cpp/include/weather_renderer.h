#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include "shadow_mapper.h"

namespace nerstudio {

struct WeatherParticle {
    float position[3];
    float velocity[3];
    float life;
    float size;
    int type;
};

struct WeatherEffectConfig {
    int max_rain_particles = 50000;
    int max_snow_particles = 30000;
    float rain_speed = 15.0f;
    float snow_speed = 2.0f;
    float rain_particle_size = 0.02f;
    float snow_particle_size = 0.04f;
    float rain_spread = 10.0f;
    float snow_spread = 10.0f;
    float wetness_roughness_factor = -0.3f;
    float snow_displacement_height = 0.15f;
    float puddle_depth = 0.02f;
    bool enable_splash = true;
    bool enable_snow_accumulation = true;
};

class WeatherRenderer {
public:
    WeatherRenderer(const WeatherEffectConfig& config = WeatherEffectConfig());
    ~WeatherRenderer();

    void init(const AABB& scene_aabb);

    void set_weather(float rain_intensity, float snow_intensity, float wetness);
    void set_camera(const Camera& cam) { camera_ = cam; }

    void update_particles(float dt, cudaStream_t stream);
    void render_particles(float* output_image, int width, int height,
                           const Camera& camera, cudaStream_t stream);

    void apply_ground_wetness(float* roughness_grid, int width, int height,
                               float wetness, cudaStream_t stream);
    void apply_snow_cover(float* density_grid, int resolution,
                           const AABB& aabb, float snow_height, cudaStream_t stream);

    int rain_particle_count() const { return rain_count_; }
    int snow_particle_count() const { return snow_count_; }

private:
    WeatherEffectConfig config_;
    AABB scene_aabb_;
    Camera camera_;

    WeatherParticle* rain_particles_ = nullptr;
    WeatherParticle* snow_particles_ = nullptr;
    int rain_count_ = 0;
    int snow_count_ = 0;

    float rain_intensity_ = 0.0f;
    float snow_intensity_ = 0.0f;
    float wetness_ = 0.0f;

    curandState* rand_states_ = nullptr;
};

}
