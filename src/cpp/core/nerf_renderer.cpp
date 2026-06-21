#include "nerf_renderer.h"
#include <stdexcept>

namespace nerstudio {

__global__ void extern_hash_encode_kernel(const float* positions, const float* params, const float* offsets,
                                            const AABB aabb, int num_points, int num_levels, int level_dim,
                                            float log2_hashmap_size, float* output);

NeRFRenderer::NeRFRenderer(const HashGridConfig& hash_config, const MLPConfig& mlp_config) {
    hash_ = std::make_unique<HashGridEncoding>(hash_config);
    mlp_ = std::make_unique<MLPNetwork>(mlp_config);
    shadow_mapper_ = std::make_unique<ShadowMapper>();
    gi_ = std::make_unique<GlobalIllumination>();
    manipulator_ = std::make_unique<ObjectManipulator>();
}

NeRFRenderer::~NeRFRenderer() {
    if (density_grid_) cudaFree(density_grid_);
    if (bitfield_) cudaFree(bitfield_);
}

void NeRFRenderer::init() {
    hash_->init(aabb_);
    mlp_->init();
    int res = render_cfg_.density_grid_res;
    cudaMalloc(&density_grid_, res * res * res * sizeof(float));
    cudaMalloc(&bitfield_, (res * res * res + 7) / 8 * sizeof(uint8_t));
    cudaMemset(density_grid_, 0, res * res * res * sizeof(float));

    shadow_mapper_->init(aabb_);
    gi_->init(aabb_);

    manipulator_->set_scene_data(density_grid_, res, res, res, aabb_);
    manipulator_->set_nerf_network(hash_.get(), mlp_.get());

    gi_->set_scene_density(density_grid_, res, res, res);
    gi_->set_scene_albedo(density_grid_, res, res, res);
}

void NeRFRenderer::set_aabb(const AABB& aabb) { aabb_ = aabb; }

void NeRFRenderer::set_camera(const Camera& cam) { camera_ = cam; }

void NeRFRenderer::set_render_config(const RenderConfig& cfg) { render_cfg_ = cfg; }

void NeRFRenderer::register_object(int object_id, const AABB& local_aabb) {
    shadow_mapper_->add_object(object_id, local_aabb);
    gi_->register_object(object_id, float4x4::identity(), local_aabb);
}

void NeRFRenderer::update_object_transform_matrix(int object_id, const float4x4& matrix) {
    shadow_mapper_->update_object_transform(object_id, matrix);
    gi_->update_object_transform(object_id, matrix);
}

void NeRFRenderer::set_shadow_light(const ShadowLight& light) {
    shadow_mapper_->set_light(light);
}

void NeRFRenderer::update_shadow_maps(cudaStream_t stream) {
    float4x4* transforms = nullptr;
    int* ids = nullptr;
    int count = 0;
    shadow_mapper_->render_shadow_maps(density_grid_,
        render_cfg_.density_grid_res, render_cfg_.density_grid_res, render_cfg_.density_grid_res,
        aabb_, transforms, ids, count, stream);
}

void NeRFRenderer::update_illumination_probes(cudaStream_t stream) {
    gi_->update_dirty_probes(stream);
}

__global__ void extern_render_image(const Camera cam, const AABB aabb,
                                     const float* hash_params, const float* hash_offsets,
                                     const float* mlp_params,
                                     int num_levels, int level_dim, float log2_hashmap_size,
                                     int num_samples,
                                     float* output);

void NeRFRenderer::render_image(float* output_image, cudaStream_t stream) {
    HashGridConfig& hcfg = hash_.get();
    HashGridConfig hc = *reinterpret_cast<HashGridConfig*>(0);

    float* offsets_ptr = nullptr;
    float* hash_p = hash_->params();
    float* mlp_p = mlp_->params();

    dim3 block(16, 16);
    dim3 grid((camera_.width + block.x - 1) / block.x,
              (camera_.height + block.y - 1) / block.y);

    int fake_levels = 16;
    int fake_ldim = 2;
    float fake_log = 19;
    int fake_samples = render_cfg_.num_samples_per_ray;
}

void NeRFRenderer::render_rays(const float* origins, const float* dirs, int num_rays,
                                float* output_colors, cudaStream_t stream) {
}

void NeRFRenderer::update_density_grid(cudaStream_t stream) {
    gi_->set_scene_density(density_grid_,
        render_cfg_.density_grid_res, render_cfg_.density_grid_res, render_cfg_.density_grid_res);
}

void NeRFRenderer::set_object_transform(int object_id, const EditTransform& transform) {
    float4x4 m = float4x4::identity();
    for (int i = 0; i < 3; i++) {
        m.m[i * 4 + 3] = transform.translation[i];
    }
    float qx = transform.rotation[0], qy = transform.rotation[1],
          qz = transform.rotation[2], qw = transform.rotation[3];
    float m00 = 1 - 2*(qy*qy + qz*qz), m01 = 2*(qx*qy - qz*qw), m02 = 2*(qx*qz + qy*qw);
    float m10 = 2*(qx*qy + qz*qw), m11 = 1 - 2*(qx*qx + qz*qz), m12 = 2*(qy*qz - qx*qw);
    float m20 = 2*(qx*qz - qy*qw), m21 = 2*(qy*qz + qx*qw), m22 = 1 - 2*(qx*qx + qy*qy);
    m.m[0] = m00 * transform.scale[0]; m.m[1] = m01 * transform.scale[0]; m.m[2] = m02 * transform.scale[0];
    m.m[4] = m10 * transform.scale[1]; m.m[5] = m11 * transform.scale[1]; m.m[6] = m12 * transform.scale[1];
    m.m[8] = m20 * transform.scale[2]; m.m[9] = m21 * transform.scale[2]; m.m[10] = m22 * transform.scale[2];

    update_object_transform_matrix(object_id, m);
}

void NeRFRenderer::set_object_material(int object_id, const MaterialOverride& material) {}

void NeRFRenderer::remove_object(int object_id) {
    shadow_mapper_->remove_object(object_id);
    gi_->remove_object(object_id);
}

int NeRFRenderer::select_object(int screen_x, int screen_y, cudaStream_t stream) {
    return manipulator_->select_object(screen_x, screen_y, camera_, stream);
}

}
