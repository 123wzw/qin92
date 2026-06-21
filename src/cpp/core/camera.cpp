#include "nerf_renderer.h"
#include <cmath>
#include <cstring>

namespace nerstudio {

void camera_set_look_at(Camera& cam, float eye_x, float eye_y, float eye_z,
                         float center_x, float center_y, float center_z,
                         float up_x, float up_y, float up_z) {
    float f[3] = {center_x - eye_x, center_y - eye_y, center_z - eye_z};
    float fl = sqrtf(f[0]*f[0] + f[1]*f[1] + f[2]*f[2]);
    f[0] /= fl; f[1] /= fl; f[2] /= fl;

    float s[3] = {f[1]*up_z - f[2]*up_y, f[2]*up_x - f[0]*up_z, f[0]*up_y - f[1]*up_x};
    float sl = sqrtf(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]);
    s[0] /= sl; s[1] /= sl; s[2] /= sl;

    float u[3] = {s[1]*f[2] - s[2]*f[1], s[2]*f[0] - s[0]*f[2], s[0]*f[1] - s[1]*f[0]};

    float c2w[12] = {
        s[0], u[0], -f[0], eye_x,
        s[1], u[1], -f[1], eye_y,
        s[2], u[2], -f[2], eye_z
    };
    memcpy(cam.c2w, c2w, sizeof(float) * 12);
}

}
