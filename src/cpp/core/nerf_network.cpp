#include "nerf_renderer.h"
#include <cstring>

namespace nerstudio {

class NeRFNetworkImpl {
public:
    void load_weights(const float* data, size_t size) {}
    void save_weights(float* data, size_t* size) {}
    int total_params() { return 0; }
};

}
