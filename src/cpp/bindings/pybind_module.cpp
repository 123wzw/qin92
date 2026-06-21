#include "pybind_common.h"
#include "nerf_renderer.h"
#include "nerf_trainer.h"
#include "shadow_mapper.h"
#include "global_illumination.h"
#include "object_manipulator.h"
#include "conditional_nerf.h"
#include "weather_renderer.h"

using namespace nerstudio;

PYBIND11_MODULE(nerstudio_cuda, m) {
    m.doc() = "NeRStudio CUDA Accelerated NeRF Rendering";

    py::class_<HashGridConfig>(m, "HashGridConfig")
        .def(py::init<>())
        .def_readwrite("num_levels", &HashGridConfig::num_levels)
        .def_readwrite("level_dim", &HashGridConfig::level_dim)
        .def_readwrite("base_resolution", &HashGridConfig::base_resolution)
        .def_readwrite("log2_hashmap_size", &HashGridConfig::log2_hashmap_size)
        .def_readwrite("per_level_scale", &HashGridConfig::per_level_scale);

    py::class_<AABB>(m, "AABB")
        .def(py::init<>())
        .def_readwrite("min_x", &AABB::min_x)
        .def_readwrite("min_y", &AABB::min_y)
        .def_readwrite("min_z", &AABB::min_z)
        .def_readwrite("max_x", &AABB::max_x)
        .def_readwrite("max_y", &AABB::max_y)
        .def_readwrite("max_z", &AABB::max_z);

    py::class_<float4x4>(m, "float4x4")
        .def(py::init<>())
        .def_static("identity", &float4x4::identity)
        .def_readwrite("m", &float4x4::m)
        .def("transform_point", [](const float4x4& m, py::array_t<float> p) {
            auto r = p.unchecked<1>();
            float3 pt = make_float3(r(0), r(1), r(2));
            float3 res = m.transform_point(pt);
            return py::array_t<float>(3, &res.x);
        })
        .def("transform_vector", [](const float4x4& m, py::array_t<float> v) {
            auto r = v.unchecked<1>();
            float3 vt = make_float3(r(0), r(1), r(2));
            float3 res = m.transform_vector(vt);
            return py::array_t<float>(3, &res.x);
        });

    py::class_<ShadowMapConfig>(m, "ShadowMapConfig")
        .def(py::init<>())
        .def_readwrite("resolution", &ShadowMapConfig::resolution)
        .def_readwrite("num_cascades", &ShadowMapConfig::num_cascades)
        .def_readwrite("cascade_split_lambda", &ShadowMapConfig::cascade_split_lambda)
        .def_readwrite("bias", &ShadowMapConfig::bias)
        .def_readwrite("soft_shadow_kernel_size", &ShadowMapConfig::soft_shadow_kernel_size)
        .def_readwrite("pcf_radius", &ShadowMapConfig::pcf_radius)
        .def_readwrite("enable_soft_shadows", &ShadowMapConfig::enable_soft_shadows);

    py::class_<ShadowLight>(m, "ShadowLight")
        .def(py::init<>())
        .def_readwrite("direction", &ShadowLight::direction)
        .def_readwrite("intensity", &ShadowLight::intensity)
        .def_readwrite("color", &ShadowLight::color)
        .def_readwrite("near_plane", &ShadowLight::near_plane)
        .def_readwrite("far_plane", &ShadowLight::far_plane);

    py::class_<ShadowMapper>(m, "ShadowMapper")
        .def(py::init<>())
        .def("init", &ShadowMapper::init)
        .def("set_light", &ShadowMapper::set_light)
        .def("set_config", &ShadowMapper::set_config)
        .def("add_object", &ShadowMapper::add_object)
        .def("remove_object", &ShadowMapper::remove_object)
        .def("update_object_transform", &ShadowMapper::update_object_transform)
        .def("mark_dirty", &ShadowMapper::mark_dirty)
        .def("mark_all_dirty", &ShadowMapper::mark_all_dirty)
        .def("clear_dirty", &ShadowMapper::clear_dirty)
        .def("is_dirty", &ShadowMapper::is_dirty)
        .def("get_dirty_cascades", [](const ShadowMapper& sm) {
            auto& cascades = sm.get_dirty_cascades();
            return py::list(cascades.begin(), cascades.end());
        })
        .def("get_dirty_objects", [](const ShadowMapper& sm) {
            auto& objs = sm.get_dirty_objects();
            return py::list(objs.begin(), objs.end());
        });

    py::class_<ProbeGridConfig>(m, "ProbeGridConfig")
        .def(py::init<>())
        .def_readwrite("resolution_x", &ProbeGridConfig::resolution_x)
        .def_readwrite("resolution_y", &ProbeGridConfig::resolution_y)
        .def_readwrite("resolution_z", &ProbeGridConfig::resolution_z)
        .def_readwrite("probe_spacing", &ProbeGridConfig::probe_spacing)
        .def_readwrite("sh_degree", &ProbeGridConfig::sh_degree)
        .def_readwrite("num_rays_per_probe", &ProbeGridConfig::num_rays_per_probe)
        .def_readwrite("update_radius_meters", &ProbeGridConfig::update_radius_meters)
        .def_readwrite("use_visibility", &ProbeGridConfig::use_visibility)
        .def_readwrite("indirect_intensity", &ProbeGridConfig::indirect_intensity);

    py::class_<GlobalIllumination>(m, "GlobalIllumination")
        .def(py::init<const ProbeGridConfig&>(), py::arg("config") = ProbeGridConfig())
        .def("init", &GlobalIllumination::init)
        .def("set_scene_density", &GlobalIllumination::set_scene_density)
        .def("set_scene_albedo", &GlobalIllumination::set_scene_albedo)
        .def("register_object", &GlobalIllumination::register_object)
        .def("update_object_transform", &GlobalIllumination::update_object_transform)
        .def("remove_object", &GlobalIllumination::remove_object)
        .def("update_dirty_probes", &GlobalIllumination::update_dirty_probes)
        .def("full_update_all_probes", &GlobalIllumination::full_update_all_probes)
        .def("mark_probe_dirty", &GlobalIllumination::mark_probe_dirty)
        .def("mark_range_dirty", [](GlobalIllumination& gi, py::array_t<float> c, float r) {
            auto cr = c.unchecked<1>();
            gi.mark_range_dirty(make_float3(cr(0), cr(1), cr(2)), r);
        })
        .def("has_dirty_probes", &GlobalIllumination::has_dirty_probes)
        .def("clear_dirty_flags", &GlobalIllumination::clear_dirty_flags)
        .def("get_update_radius", &GlobalIllumination::get_update_radius)
        .def("set_update_radius", &GlobalIllumination::set_update_radius)
        .def("num_probes", &GlobalIllumination::num_probes)
        .def("grid_to_world", [](const GlobalIllumination& gi, int gx, int gy, int gz) {
            float3 w = gi.grid_to_world(gx, gy, gz);
            return py::array_t<float>(3, &w.x);
        });

    py::class_<SegmentorConfig>(m, "SegmentorConfig")
        .def(py::init<>())
        .def_readwrite("density_threshold", &SegmentorConfig::density_threshold)
        .def_readwrite("edge_density_threshold", &SegmentorConfig::edge_density_threshold)
        .def_readwrite("foreground_sampling_ratio", &SegmentorConfig::foreground_sampling_ratio)
        .def_readwrite("num_ray_samples", &SegmentorConfig::num_ray_samples)
        .def_readwrite("erosion_iterations", &SegmentorConfig::erosion_iterations)
        .def_readwrite("dilation_iterations", &SegmentorConfig::dilation_iterations)
        .def_readwrite("use_density_filtering", &SegmentorConfig::use_density_filtering)
        .def_readwrite("use_uncertainty_aware", &SegmentorConfig::use_uncertainty_aware)
        .def_readwrite("uncertainty_threshold", &SegmentorConfig::uncertainty_threshold)
        .def_readwrite("min_foreground_pixels", &SegmentorConfig::min_foreground_pixels);

    py::class_<SegmentationResult>(m, "SegmentationResult")
        .def(py::init<>())
        .def_readonly("width", &SegmentationResult::width)
        .def_readonly("height", &SegmentationResult::height)
        .def_readonly("num_foreground_pixels", &SegmentationResult::num_foreground_pixels)
        .def_readonly("average_density", &SegmentationResult::average_density)
        .def_readonly("mask_iou", &SegmentationResult::mask_iou)
        .def_property_readonly("refined_mask", [](const SegmentationResult& r) {
            py::array_t<uint8_t> arr({r.height, r.width});
            auto a = arr.mutable_unchecked<2>();
            for (int y = 0; y < r.height; y++)
                for (int x = 0; x < r.width; x++)
                    a(y, x) = r.refined_mask[y * r.width + x];
            return arr;
        })
        .def_property_readonly("uncertainty_map", [](const SegmentationResult& r) {
            py::array_t<float> arr({r.height, r.width});
            auto a = arr.mutable_unchecked<2>();
            for (int y = 0; y < r.height; y++)
                for (int x = 0; x < r.width; x++)
                    a(y, x) = r.uncertainty_map[y * r.width + x];
            return arr;
        })
        .def_property_readonly("density_mask", [](const SegmentationResult& r) {
            py::array_t<float> arr({r.height, r.width});
            auto a = arr.mutable_unchecked<2>();
            for (int y = 0; y < r.height; y++)
                for (int x = 0; x < r.width; x++)
                    a(y, x) = r.density_mask[y * r.width + x];
            return arr;
        });

    py::class_<SegmentationQuery>(m, "SegmentationQuery")
        .def(py::init<>())
        .def_readwrite("screen_x", &SegmentationQuery::screen_x)
        .def_readwrite("screen_y", &SegmentationQuery::screen_y)
        .def_readwrite("view_idx", &SegmentationQuery::view_idx)
        .def_readwrite("patch_size", &SegmentationQuery::patch_size)
        .def_readwrite("click_confidence", &SegmentationQuery::click_confidence);

    py::class_<ObjectManipulator>(m, "ObjectManipulator")
        .def(py::init<const SegmentorConfig&>(), py::arg("config") = SegmentorConfig())
        .def("set_scene_data", &ObjectManipulator::set_scene_data)
        .def("select_object", &ObjectManipulator::select_object)
        .def("refine_segmentation", [](ObjectManipulator& om, py::array_t<uint8_t> sam_mask,
                                        int w, int h, const Camera& cam,
                                        const SegmentationQuery& q,
                                        unsigned long stream) {
            auto r = sam_mask.unchecked<1>();
            return om.refine_segmentation(r.data(0), w, h, cam, q, (cudaStream_t)stream);
        })
        .def("free_result", &ObjectManipulator::free_result)
        .def("get_density_at_point", [](ObjectManipulator& om, py::array_t<float> p, unsigned long stream) {
            auto pr = p.unchecked<1>();
            return om.get_density_at_point(make_float3(pr(0), pr(1), pr(2)), (cudaStream_t)stream);
        })
        .def("set_config", &ObjectManipulator::set_config)
        .def("config", &ObjectManipulator::config);

    py::class_<MLPConfig>(m, "MLPConfig")
        .def(py::init<>())
        .def_readwrite("input_dim", &MLPConfig::input_dim)
        .def_readwrite("hidden_dim", &MLPConfig::hidden_dim)
        .def_readwrite("num_hidden_layers", &MLPConfig::num_hidden_layers)
        .def_readwrite("output_dim_rgb", &MLPConfig::output_dim_rgb)
        .def_readwrite("output_dim_density", &MLPConfig::output_dim_density)
        .def_readwrite("output_dim_semantic", &MLPConfig::output_dim_semantic)
        .def_readwrite("use_semantic", &MLPConfig::use_semantic);

    py::class_<Camera>(m, "Camera")
        .def(py::init<>())
        .def_readwrite("fx", &Camera::fx)
        .def_readwrite("fy", &Camera::fy)
        .def_readwrite("cx", &Camera::cx)
        .def_readwrite("cy", &Camera::cy)
        .def_readwrite("width", &Camera::width)
        .def_readwrite("height", &Camera::height)
        .def_property("c2w",
            [](const Camera& c) {
                py::array_t<float> arr({3, 4});
                auto r = arr.mutable_unchecked<2>();
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 4; j++)
                        r(i, j) = c.c2w[i * 4 + j];
                return arr;
            },
            [](Camera& c, py::array_t<float> arr) {
                auto r = arr.unchecked<2>();
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 4; j++)
                        c.c2w[i * 4 + j] = r(i, j);
            }
        );

    py::class_<RenderConfig>(m, "RenderConfig")
        .def(py::init<>())
        .def_readwrite("num_samples_per_ray", &RenderConfig::num_samples_per_ray)
        .def_readwrite("num_levels", &RenderConfig::num_levels)
        .def_readwrite("near", &RenderConfig::near)
        .def_readwrite("far", &RenderConfig::far)
        .def_readwrite("aabb_scale", &RenderConfig::aabb_scale)
        .def_readwrite("use_density_grid", &RenderConfig::use_density_grid)
        .def_readwrite("density_grid_res", &RenderConfig::density_grid_res);

    py::class_<EditTransform>(m, "EditTransform")
        .def(py::init<>())
        .def_property("translation",
            [](const EditTransform& t) {
                py::array_t<float> arr(3);
                auto r = arr.mutable_unchecked<1>();
                for (int i = 0; i < 3; i++) r(i) = t.translation[i];
                return arr;
            },
            [](EditTransform& t, py::array_t<float> a) {
                auto r = a.unchecked<1>();
                for (int i = 0; i < 3; i++) t.translation[i] = r(i);
            }
        )
        .def_property("rotation",
            [](const EditTransform& t) {
                py::array_t<float> arr(4);
                auto r = arr.mutable_unchecked<1>();
                for (int i = 0; i < 4; i++) r(i) = t.rotation[i];
                return arr;
            },
            [](EditTransform& t, py::array_t<float> a) {
                auto r = a.unchecked<1>();
                for (int i = 0; i < 4; i++) t.rotation[i] = r(i);
            }
        )
        .def_property("scale",
            [](const EditTransform& t) {
                py::array_t<float> arr(3);
                auto r = arr.mutable_unchecked<1>();
                for (int i = 0; i < 3; i++) r(i) = t.scale[i];
                return arr;
            },
            [](EditTransform& t, py::array_t<float> a) {
                auto r = a.unchecked<1>();
                for (int i = 0; i < 3; i++) t.scale[i] = r(i);
            }
        );

    py::class_<MaterialOverride>(m, "MaterialOverride")
        .def(py::init<>())
        .def_readwrite("enabled", &MaterialOverride::enabled)
        .def_property("base_color",
            [](const MaterialOverride& m) {
                py::array_t<float> arr(3);
                auto r = arr.mutable_unchecked<1>();
                for (int i = 0; i < 3; i++) r(i) = m.base_color[i];
                return arr;
            },
            [](MaterialOverride& m, py::array_t<float> a) {
                auto r = a.unchecked<1>();
                for (int i = 0; i < 3; i++) m.base_color[i] = r(i);
            }
        )
        .def_readwrite("roughness", &MaterialOverride::roughness)
        .def_readwrite("metallic", &MaterialOverride::metallic)
        .def_readwrite("specular", &MaterialOverride::specular);

    py::class_<NeRFRenderer>(m, "NeRFRenderer")
        .def(py::init<const HashGridConfig&, const MLPConfig&>(),
             py::arg("hash_config") = HashGridConfig(),
             py::arg("mlp_config") = MLPConfig())
        .def("init", &NeRFRenderer::init)
        .def("set_aabb", &NeRFRenderer::set_aabb)
        .def("set_camera", &NeRFRenderer::set_camera)
        .def("set_render_config", &NeRFRenderer::set_render_config)
        .def("set_object_transform", &NeRFRenderer::set_object_transform)
        .def("set_object_material", &NeRFRenderer::set_object_material)
        .def("remove_object", &NeRFRenderer::remove_object)
        .def("select_object", &NeRFRenderer::select_object)
        .def("register_object", &NeRFRenderer::register_object)
        .def("update_object_transform_matrix", &NeRFRenderer::update_object_transform_matrix)
        .def("set_shadow_light", &NeRFRenderer::set_shadow_light)
        .def("update_shadow_maps", &NeRFRenderer::update_shadow_maps)
        .def("update_illumination_probes", &NeRFRenderer::update_illumination_probes)
        .def("density_grid_resolution", &NeRFRenderer::density_grid_resolution)
        .def("shadow_mapper", &NeRFRenderer::shadow_mapper, py::return_value_policy::reference)
        .def("global_illumination", &NeRFRenderer::global_illumination, py::return_value_policy::reference)
        .def("object_manipulator", &NeRFRenderer::object_manipulator, py::return_value_policy::reference);

    py::class_<TrainingConfig>(m, "TrainingConfig")
        .def(py::init<>())
        .def_readwrite("batch_size", &TrainingConfig::batch_size)
        .def_readwrite("learning_rate", &TrainingConfig::learning_rate)
        .def_readwrite("lr_decay_rate", &TrainingConfig::lr_decay_rate)
        .def_readwrite("lr_decay_steps", &TrainingConfig::lr_decay_steps)
        .def_readwrite("max_steps", &TrainingConfig::max_steps)
        .def_readwrite("preview_every", &TrainingConfig::preview_every)
        .def_readwrite("save_every", &TrainingConfig::save_every)
        .def_readwrite("lambda_sparsity", &TrainingConfig::lambda_sparsity)
        .def_readwrite("lambda_distortion", &TrainingConfig::lambda_distortion);

    py::class_<TrainingMetrics>(m, "TrainingMetrics")
        .def(py::init<>())
        .def_readwrite("step", &TrainingMetrics::step)
        .def_readwrite("loss", &TrainingMetrics::loss)
        .def_readwrite("psnr", &TrainingMetrics::psnr)
        .def_readwrite("psnr_ema", &TrainingMetrics::psnr_ema)
        .def_readwrite("lr", &TrainingMetrics::lr)
        .def_readwrite("it_per_sec", &TrainingMetrics::it_per_sec);

    py::class_<NeRFTrainer>(m, "NeRFTrainer")
        .def(py::init<NeRFRenderer*>())
        .def("set_config", &NeRFTrainer::set_config)
        .def("set_preview_callback", &NeRFTrainer::set_preview_callback)
        .def("step", &NeRFTrainer::step)
        .def("train", &NeRFTrainer::train, py::arg("max_steps") = -1)
        .def("stop", &NeRFTrainer::stop)
        .def("save_checkpoint", &NeRFTrainer::save_checkpoint)
        .def("load_checkpoint", &NeRFTrainer::load_checkpoint);

    py::class_<ConditionEncoding>(m, "ConditionEncoding")
        .def(py::init<>())
        .def("set_data", [](ConditionEncoding& ce, py::array_t<float> arr) {
            auto r = arr.unchecked<1>();
            for (int i = 0; i < 14 && i < (int)r.shape(0); i++)
                ce.data[i] = r(i);
        })
        .def("get_data", [](const ConditionEncoding& ce) {
            py::array_t<float> arr(14);
            auto r = arr.mutable_unchecked<1>();
            for (int i = 0; i < 14; i++) r(i) = ce.data[i];
            return arr;
        });

    py::class_<ConditionalNeRFConfig>(m, "ConditionalNeRFConfig")
        .def(py::init<>())
        .def_readwrite("condition_dim", &ConditionalNeRFConfig::condition_dim)
        .def_readwrite("density_scale_winter", &ConditionalNeRFConfig::density_scale_winter)
        .def_readwrite("density_scale_summer", &ConditionalNeRFConfig::density_scale_summer)
        .def_readwrite("snow_displacement", &ConditionalNeRFConfig::snow_displacement);

    py::class_<ConditionalNeRF>(m, "ConditionalNeRF")
        .def(py::init<const ConditionalNeRFConfig&>(), py::arg("config") = ConditionalNeRFConfig())
        .def("set_condition", [](ConditionalNeRF& cn, py::array_t<float> enc, unsigned long stream) {
            auto r = enc.unchecked<1>();
            ConditionEncoding ce;
            for (int i = 0; i < 14 && i < (int)r.shape(0); i++) ce.data[i] = r(i);
            cn.set_condition(ce, (cudaStream_t)stream);
        })
        .def("apply_density_modification", [](ConditionalNeRF& cn, py::array_t<float> density,
                                               int res, unsigned long stream) {
            auto r = density.mutable_unchecked<1>();
            cn.apply_density_modification(r.mutable_data(0), res, (cudaStream_t)stream);
        })
        .def("apply_color_modification", [](ConditionalNeRF& cn, py::array_t<float> rgb,
                                             int num_voxels, unsigned long stream) {
            auto r = rgb.mutable_unchecked<2>();
            cn.apply_color_modification(r.mutable_data(0, 0), num_voxels, (cudaStream_t)stream);
        })
        .def("apply_snow_displacement", [](ConditionalNeRF& cn, py::array_t<float> density,
                                            int res, float snow_height, unsigned long stream) {
            auto r = density.mutable_unchecked<1>();
            cn.apply_snow_displacement(r.mutable_data(0), res, snow_height, (cudaStream_t)stream);
        });

    py::class_<WeatherEffectConfig>(m, "WeatherEffectConfig")
        .def(py::init<>())
        .def_readwrite("max_rain_particles", &WeatherEffectConfig::max_rain_particles)
        .def_readwrite("max_snow_particles", &WeatherEffectConfig::max_snow_particles)
        .def_readwrite("rain_fall_speed", &WeatherEffectConfig::rain_fall_speed)
        .def_readwrite("snow_fall_speed", &WeatherEffectConfig::snow_fall_speed)
        .def_readwrite("wetness_roughness_factor", &WeatherEffectConfig::wetness_roughness_factor)
        .def_readwrite("snow_displacement_height", &WeatherEffectConfig::snow_displacement_height);

    py::class_<WeatherRenderer>(m, "WeatherRenderer")
        .def(py::init<const WeatherEffectConfig&>(), py::arg("config") = WeatherEffectConfig())
        .def("init", &WeatherRenderer::init)
        .def("set_weather", &WeatherRenderer::set_weather)
        .def("update_particles", &WeatherRenderer::update_particles)
        .def("render_particles", &WeatherRenderer::render_particles)
        .def("apply_ground_wetness", [](WeatherRenderer& wr, py::array_t<float> roughness,
                                         int num_pixels, unsigned long stream) {
            auto r = roughness.mutable_unchecked<1>();
            wr.apply_ground_wetness(r.mutable_data(0), num_pixels, (cudaStream_t)stream);
        })
        .def("apply_snow_cover", [](WeatherRenderer& wr, py::array_t<float> density,
                                     int res, unsigned long stream) {
            auto r = density.mutable_unchecked<1>();
            wr.apply_snow_cover(r.mutable_data(0), res, (cudaStream_t)stream);
        });
}
