#include "thrust/random/uniform_real_distribution.h"
#include <cstddef>
#include <iostream>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/random.h>
#include <thrust/transform.h>

struct random_generator {
    __host__ __device__ double operator()(size_t index) const {
        thrust::default_random_engine rng;
        thrust::uniform_real_distribution<double> dist(-100.0, 100.0);

        rng.discard(index);
        return dist(rng);
    }
};

int main() {
    const int SIZE = 16;
    const int N = 10;
}