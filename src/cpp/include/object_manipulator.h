#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
#include <memory>
#include "hash_grid.h"
#include "nerf_renderer.h"

namespace nerstudio {

struct SegmentorConfig {
    float density_threshold = 0.3f;
    float edge_density_threshold = 0.15f;
    float foreground_sampling_ratio = 0.8f;
    int num_ray_samples = 64;
    int erosion_iterations = 2;
    int dilation_iterations = 1;
    bool use_density_filtering = true;
    bool use_uncertainty_aware = true;
    float uncertainty_threshold = 0.7f;
    int min_foreground_pixels = 50;
};

struct SegmentationResult {
    uint8_t* refined_mask = nullptr;
    float* uncertainty_map = nullptr;
    float* density_mask = nullptr;
    int width = 0;
    int height = 0;
    int num_foreground_pixels = 0;
    float average_density = 0.0f;
    float mask_iou = 0.0f;
    uint8_t* edge_mask = nullptr;
    float3* object_center = nullptr;
};

struct SegmentationQuery {
    int screen_x = 0;
    int screen_y = 0;
    int view_idx = 0;
    int patch_size = 3;
    float click_confidence = 1.0f;
};

class ObjectManipulator {
public:
    ObjectManipulator(const SegmentorConfig& config = SegmentorConfig());
    ~ObjectManipulator();

    void set_scene_data(const float* density_grid, int density_res_x, int density_res_y, int density_res_z,
                        const AABB& scene_aabb);

    void set_nerf_network(HashGridEncoding* hash_enc, MLPNetwork* mlp);

    SegmentationResult refine_segmentation(const uint8_t* sam_mask,
                                            int width, int height,
                                            const Camera& view_camera,
                                            const SegmentationQuery& query,
                                            cudaStream_t stream);

    int select_object(int screen_x, int screen_y,
                       const Camera& view_camera,
                       cudaStream_t stream);

    void compute_object_bounding_box(const uint8_t* refined_mask,
                                     int width, int height,
                                     const Camera& view_camera,
                                     AABB& out_aabb,
                                     float3& out_center,
                                     cudaStream_t stream);

    void free_result(SegmentationResult& result);

    float3 unproject_pixel(int px, int py, float depth, const Camera& camera) const;

    void set_config(const SegmentorConfig& config) { config_ = config; }
    const SegmentorConfig& config() const { return config_; }

    float get_density_at_point(const float3& world_pos, cudaStream_t stream) const;

private:
    SegmentorConfig config_;

    float* density_grid_ = nullptr;
    int density_res_[3] = {0, 0, 0};
    AABB scene_aabb_;

    HashGridEncoding* hash_enc_ = nullptr;
    MLPNetwork* mlp_ = nullptr;

    float* tmp_density_ = nullptr;
    float* tmp_positions_ = nullptr;
    uint8_t* tmp_mask_ = nullptr;

    void compute_density_projection(const Camera& camera, int width, int height,
                                    float* out_density_proj, cudaStream_t stream);
};

}
