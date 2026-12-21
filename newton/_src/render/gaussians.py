# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warp as wp

from ..geometry import Gaussian
from ..geometry.bvh import compute_ellipsoid_bounds
from ..geometry.raycast import map_ray_to_local
from ..geometry.types import SH_C0
from ..math import safe_div
from ..utils.color import ColorSpace, linear_to_srgb_wp
from .types import GaussianRenderMode, RenderConfig, RenderState

NO_SPLAT_KEY = wp.constant(wp.int64(0x7FFFFFFFFFFFFFFF))


@wp.func
def compute_gaussian_bounds(gaussians_data: Gaussian.Data, tid: wp.int32) -> tuple[wp.vec3f, wp.vec3f]:
    transform = gaussians_data.transforms[tid]
    scale = gaussians_data.scales[tid]

    mod = gaussians_data.min_response / wp.max(gaussians_data.opacities[tid], wp.float32(1e-6))
    min_response = wp.clamp(mod, wp.float32(1e-6), wp.float32(0.97))
    ks = wp.sqrt(wp.log(min_response) / wp.float32(-0.5))
    scale = wp.vec3f(scale[0] * ks, scale[1] * ks, scale[2] * ks)

    return compute_ellipsoid_bounds(transform, scale)


@wp.kernel
def compute_gaussian_bvh_bounds(
    gaussians_data: Gaussian.Data,
    lowers: wp.array[wp.vec3f],
    uppers: wp.array[wp.vec3f],
):
    tid = wp.tid()
    lower, upper = compute_gaussian_bounds(gaussians_data, tid)
    lowers[tid] = lower
    uppers[tid] = upper


@wp.func
def sorting_mode_ray_hit_distance(ray_origin: wp.vec3f, ray_direction: wp.vec3f) -> wp.float32:
    numerator = -wp.dot(ray_origin, ray_direction)
    return safe_div(numerator, wp.dot(ray_direction, ray_direction))


@wp.func
def sorting_mode_camera_distance(
    gaussian_center: wp.vec3f,
    ray_origin: wp.vec3f,
    ray_direction: wp.vec3f,
) -> wp.float32:
    """Parametric *t* where the Gaussian center projects onto the ray."""
    to_center = gaussian_center - ray_origin
    return safe_div(wp.dot(to_center, ray_direction), wp.dot(ray_direction, ray_direction))


@wp.func
def sorting_mode_z_depth(
    gaussian_center_world: wp.vec3f,
    camera_forward: wp.vec3f,
    ray_origin_world: wp.vec3f,
    ray_direction_world: wp.vec3f,
) -> wp.float32:
    """Parametric *t* at which the ray reaches the Gaussian center's depth plane."""
    return safe_div(
        wp.dot(camera_forward, gaussian_center_world - ray_origin_world),
        wp.dot(camera_forward, ray_direction_world),
    )


@wp.func
def canonical_ray_min_squared_distance(ray_origin: wp.vec3f, ray_direction: wp.vec3f) -> wp.float32:
    gcrod = wp.cross(ray_direction, ray_origin)
    return wp.dot(gcrod, gcrod)


@wp.func
def canonical_ray_max_kernel_response(ray_origin: wp.vec3f, ray_direction: wp.vec3f) -> wp.float32:
    return wp.exp(-0.5 * canonical_ray_min_squared_distance(ray_origin, ray_direction))


@wp.func
def ray_gsplat_hit_response(
    transform: wp.transformf,
    scale: wp.vec3f,
    opacity: wp.float32,
    min_response: wp.float32,
    sorting_mode: wp.int32,
    ray_origin_world: wp.vec3f,
    ray_direction_world: wp.vec3f,
    camera_forward: wp.vec3f,
    max_distance: wp.float32,
) -> tuple[wp.float32, wp.float32]:
    ray_origin_local, ray_direction_local = map_ray_to_local(transform, ray_origin_world, ray_direction_world, scale)

    hit_distance = 0.0
    if sorting_mode == wp.static(Gaussian.SortingMode.CAMERA_DISTANCE):
        gaussian_center = wp.transform_get_translation(transform)
        hit_distance = sorting_mode_camera_distance(gaussian_center, ray_origin_world, ray_direction_world)
    elif sorting_mode == wp.static(Gaussian.SortingMode.Z_DEPTH):
        gaussian_center = wp.transform_get_translation(transform)
        hit_distance = sorting_mode_z_depth(gaussian_center, camera_forward, ray_origin_world, ray_direction_world)
    else:
        hit_distance = sorting_mode_ray_hit_distance(ray_origin_local, ray_direction_local)

    if hit_distance > 0.0 and hit_distance <= max_distance:
        max_response = canonical_ray_max_kernel_response(ray_origin_local, wp.normalize(ray_direction_local))

        alpha = wp.min(wp.float32(1.0), max_response * opacity)
        if max_response > min_response and alpha > wp.static(1.0 / 255.0):
            return alpha, hit_distance
    return 0.0, -1.0


def create_shade_function(config: RenderConfig, state: RenderState) -> wp.Function:
    @wp.func
    def shade(
        shapes: wp.types.vector(length=state.num_gaussian_shapes, dtype=wp.uint32),
        shape_count: wp.int32,
        shape_transforms: wp.array[wp.transformf],
        shape_sizes: wp.array[wp.vec3f],
        shape_source_ptr: wp.array[wp.handle],
        gaussians_data: wp.array[Gaussian.Data],
        ray_origin: wp.vec3f,
        ray_direction: wp.vec3f,
        camera_forward: wp.vec3f,
        max_distance: wp.float32,
    ) -> tuple[wp.vec3f, wp.float32, wp.float32, wp.uint32]:
        result_color = wp.vec3f(0.0)
        surface_distance = wp.float32(-1.0)
        surface_shape = wp.uint32(0xFFFFFFFF)
        min_distance = wp.float32(0.0)
        min_key = wp.int64(-1)
        ray_transmittance = wp.float32(1.0)

        hit_distances = wp.vector(max_distance, length=wp.static(config.gaussians_max_num_hits), dtype=wp.float32)
        hit_keys = wp.vector(NO_SPLAT_KEY, length=wp.static(config.gaussians_max_num_hits), dtype=wp.int64)
        hit_alphas = wp.vector(0.0, length=wp.static(config.gaussians_max_num_hits), dtype=wp.float32)

        while ray_transmittance > wp.static(config.gaussians_min_transmittance):
            num_hits = wp.int32(0)

            for i in range(wp.static(config.gaussians_max_num_hits)):
                hit_distances[i] = max_distance
                hit_keys[i] = NO_SPLAT_KEY

            for slot in range(shape_count):
                si = shapes[slot]
                gaussian_data = gaussians_data[int(shape_source_ptr[si])]
                origin, direction = map_ray_to_local(shape_transforms[si], ray_origin, ray_direction, shape_sizes[si])
                rotation = wp.transform_get_rotation(shape_transforms[si])
                forward = wp.cw_mul(wp.quat_rotate_inv(rotation, camera_forward), shape_sizes[si])
                query = wp.bvh_query_ray(gaussian_data.bvh_id, origin + direction * min_distance, direction)
                hit_index = wp.int32(0)

                # The query ray starts at min_distance, while hit distances count from the ray origin.
                while wp.bvh_query_next(query, hit_index, hit_distances[-1] - min_distance):
                    hit_alpha, hit_distance = ray_gsplat_hit_response(
                        gaussian_data.transforms[hit_index],
                        gaussian_data.scales[hit_index],
                        gaussian_data.opacities[hit_index],
                        gaussian_data.min_response,
                        gaussian_data.sorting_mode,
                        origin,
                        direction,
                        forward,
                        hit_distances[-1],
                    )
                    hit_key = (wp.int64(slot) << wp.int64(32)) | wp.int64(hit_index)

                    # Break distance ties by key so passes neither repeat nor skip splats.
                    if hit_distance > min_distance or (hit_distance == min_distance and hit_key > min_key):
                        if num_hits < wp.static(config.gaussians_max_num_hits):
                            num_hits += 1

                        for h in range(num_hits):
                            if hit_distance < hit_distances[h] or (
                                hit_distance == hit_distances[h] and hit_key < hit_keys[h]
                            ):
                                for hh in range(num_hits - 1, h, -1):
                                    hit_distances[hh] = hit_distances[hh - 1]
                                    hit_keys[hh] = hit_keys[hh - 1]
                                    hit_alphas[hh] = hit_alphas[hh - 1]
                                hit_distances[h] = hit_distance
                                hit_keys[h] = hit_key
                                hit_alphas[h] = hit_alpha
                                break

            if num_hits == 0:
                break

            for hit in range(num_hits):
                si = shapes[int(hit_keys[hit] >> wp.int64(32))]
                hit_index = int(hit_keys[hit] & wp.int64(0xFFFFFFFF))
                gaussian_data = gaussians_data[int(shape_source_ptr[si])]

                color = SH_C0 * wp.vec3f(
                    gaussian_data.sh_coeffs[hit_index][0],
                    gaussian_data.sh_coeffs[hit_index][1],
                    gaussian_data.sh_coeffs[hit_index][2],
                ) + wp.vec3f(0.5)
                # Blend in the asset's authored color space (as 3DGS is trained).
                color = wp.max(color, wp.vec3f(0.0))
                if wp.static(state.has_srgb_gaussians) and gaussian_data.sh_color_space != ColorSpace.SRGB:
                    color = linear_to_srgb_wp(color)

                opacity = hit_alphas[hit]
                result_color += color * opacity * ray_transmittance
                ray_transmittance *= 1.0 - opacity
                if ray_transmittance <= wp.static(config.gaussians_min_transmittance):
                    ray_transmittance = wp.float32(0.0)

                if surface_distance < 0.0 and ray_transmittance < 0.5:
                    surface_distance = hit_distances[hit]
                    surface_shape = si
                if ray_transmittance == 0.0:
                    break

            min_distance = hit_distances[-1]
            min_key = hit_keys[-1]

            if wp.static(config.gaussians_mode) == GaussianRenderMode.FAST:
                break

        return result_color, ray_transmittance, surface_distance, surface_shape

    return shade
