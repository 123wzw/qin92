#pragma once
#include "hash_grid.h"
#include "mlp_network.h"
#include "shadow_mapper.h"
#include "global_illumination.h"
#include "object_manipulator.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <memory>

namespace nerstudio {

struct Camera {
    float fx, fy, cx, cy;
    int width, height;
    float c2w[12];
};

struct RenderConfig {
    int num_samples_per_ray = 128;
    int num_levels = 4;
    float near = 0.01f;
    float far = 10.0f;
    float aabb_scale = 1.0f;
    bool use_density_grid = true;
    int density_grid_res = 128;
};

struct EditTransform {
    float translation[3];
    float rotation[4];
    float scale[3];
};

struct MaterialOverride {
    bool enabled = false;
    float base_color[3] = {1.0f, 1.0f, 1.0f};
    float roughness = 0.5f;
    float metallic = 0.0f;
    float specular = 0.5f;
};

class NeRFRenderer {
public:
    NeRFRenderer(const HashGridConfig& hash_config = HashGridConfig(),
                    const MLPConfig& mlp_config = MLPConfig());

    ~NeRFRenderer();

    void init();
    void set_aabb(const AABB& aabb);
    void set_camera(const Camera& cam);
    void set_render_config(const RenderConfig& cfg);

    void render_image(float* output_image, cudaStream_t stream);
    void render_rays(const float* origins, const float* dirs, int num_rays,
                      float* output_colors, cudaStream_t stream);

    void update_density_grid(cudaStream_t stream);

    void set_object_transform(int object_id, const EditTransform& transform);
    void set_object_material(int object_id, const MaterialOverride& material);
    void remove_object(int object_id);
    int select_object(int screen_x, int screen_y, cudaStream_t stream);

    void register_object(int object_id, const AABB& local_aabb);
    void update_object_transform_matrix(int object_id, const float4x4& matrix);

    void set_shadow_light(const ShadowLight& light);
    void update_shadow_maps(cudaStream_t stream);
    void update_illumination_probes(cudaStream_t stream);

    float* density_grid() const { return density_grid_; }
    int density_grid_resolution() const { return render_cfg_.density_grid_res; }

    float* hash_params() const { return hash_ ? hash_->params(); }
    float* mlp_params() const { return mlp_ ? mlp_->params(); }
    float* hash_gradients() const { return hash_ ? hash_->gradients() : nullptr; }
    float* mlp_gradients() const { return mlp_ ? mlp_->gradients() : nullptr; }

    ShadowMapper* shadow_mapper() { return shadow_mapper_.get(); }
    GlobalIllumination* global_illumination() { return gi_.get(); }
    ObjectManipulator* object_manipulator() { return manipulator_.get(); }

    std::unique_ptr<HashGridEncoding> hash_;
    std::unique_ptr<MLPNetwork> mlp_;
    std::unique_ptr<ShadowMapper> shadow_mapper_;
    std::unique_ptr<GlobalIllumination> gi_;
    std::unique_ptr<ObjectManipulator> manipulator_;

private:
    Camera camera_;
    RenderConfig render_cfg_;
    AABB aabb_;
    float* density_grid_ = nullptr;
    uint8_t* bitfield_ = nullptr;
};

}
