#include "thrust/detail/for_each.inl"
#include "thrust/detail/raw_pointer_cast.h"
#include "thrust/functional.h"
#include "thrust/iterator/transform_iterator.h"
#include "thrust/random/uniform_int_distribution.h"
#include "thrust/random/uniform_real_distribution.h"
#include <__clang_cuda_runtime_wrapper.h>
#include <cstddef>
#include <cstdlib>
#include <cuda/iterator>
#include <iostream>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/random.h>
#include <thrust/sequence.h>
#include <thrust/shuffle.h>
#include <thrust/transform.h>

namespace params {
    constexpr int POPULATION_SIZE = 16;
    constexpr int GEN_SIZE = 10;
    constexpr double MIN_GEN_VALUE = -100.0;
    constexpr double MAX_GEN_VALUE = 100.0;
    constexpr double P_SELECT = 0.5;
    constexpr double P_WIN = 0.75;
    constexpr double P_CROSS = 0.5;
    constexpr double P_MUTATE = 0.1;
    constexpr double MUTATION_VALUE = 0.1;
    constexpr unsigned int SEED = 23;
    constexpr size_t T_MAX = 100;
}; // namespace params

template <typename T>
using device_v = thrust::device_vector<T>;

template <typename T>
using host_v = thrust::host_vector<T>;

struct random_generator {
    double min_gen_value;
    double max_gen_value;
    unsigned int seed;

    __device__ double operator()(size_t index) const {
        thrust::default_random_engine rng(seed);
        thrust::uniform_real_distribution<double> dist(min_gen_value, max_gen_value);

        rng.discard(index);
        return dist(rng);
    }
};

struct get_key {
    size_t gen_size;

    __device__ size_t operator()(size_t index) const {
        return index / gen_size;
    }
};

struct square {
    __device__ double operator()(double x) const {
        return x * x;
    }
};

struct tournament_selection {
    double* population;
    double* fitness;
    const size_t* indices;
    size_t gen_size;
    double p_select;
    double p_win;
    unsigned int seed;

    __device__ void operator()(size_t i) const {
        size_t a = indices[2 * i];
        size_t b = indices[2 * i + 1];

        thrust::default_random_engine rng(seed);
        thrust::uniform_real_distribution dist(0.0, 1.0);

        rng.discard(2 * i);

        if (dist(rng) >= p_select)
            return;

        size_t best, worst, winner, loser;

        if (fitness[a] <= fitness[b]) {
            best = a;
            worst = b;
        } else {
            best = b;
            worst = a;
        }

        if (dist(rng) < p_win) {
            winner = best;
            loser = worst;
        } else {
            winner = worst;
            loser = best;
        }

        for (size_t j = 0; j < gen_size; ++j)
            population[loser * gen_size + j] = population[winner * gen_size + j];

        fitness[loser] = fitness[winner];
    }
};

struct point_crossover {
    double* population;
    const size_t* indices;
    size_t gen_size;
    double p_cross;
    unsigned int seed;

    __device__ void operator()(size_t i) const {
        size_t a = indices[2 * i];
        size_t b = indices[2 * i + 1];

        thrust::default_random_engine rng(seed);

        thrust::uniform_real_distribution prob(0.0, 1.0);
        thrust::uniform_int_distribution<size_t> point(1, gen_size - 1);

        rng.discard(2 * i);

        if (prob(rng) >= p_cross)
            return;

        for (size_t j = point(rng); j < gen_size; ++j)
            thrust::swap(population[a * gen_size + j], population[b * gen_size + j]);
    }
};

struct mutate_gen {
    double p_mutation;
    double mutation_value;
    double min_gen_value;
    double max_gen_value;
    unsigned int seed;

    __device__ double operator()(double gen, size_t index) const {
        thrust::default_random_engine rng(seed);
        thrust::uniform_real_distribution r_mutate(0.0, 1.0);

        rng.discard(2 * index);

        if (r_mutate(rng) >= p_mutation)
            return gen;

        gen += mutation_value * (2.0 * r_mutate(rng) - 1.0);

        if (gen < min_gen_value) {
            gen = min_gen_value;
        } else if (gen > max_gen_value) {
            gen = max_gen_value;
        }

        return gen;
    }
};

void print_matrix(const host_v<double>& matrix) {
    for (int i = 0; i < params::POPULATION_SIZE; ++i) {
        for (int j = 0; j < params::GEN_SIZE; ++j) {
            std::cout << matrix[i * params::GEN_SIZE + j] << " ";
        }
        std::cout << "\n";
    }
}

void generate_population(device_v<double>& population, unsigned int seed) {
    auto start = thrust::make_counting_iterator<size_t>(0);

    thrust::transform(start, start + population.size(), population.begin(),
                      random_generator{params::MIN_GEN_VALUE, params::MAX_GEN_VALUE, seed});
}

void calculate_fitness(const device_v<double>& population, device_v<double>& fitness) {
    auto key_it = thrust::make_counting_iterator<size_t>(0);
    auto keys = thrust::make_transform_iterator(key_it, get_key{params::GEN_SIZE});

    auto squares = thrust::make_transform_iterator(population.begin(), square());

    thrust::reduce_by_key(keys, keys + population.size(), squares, cuda::make_discard_iterator(), fitness.begin());
}

void shuffle_population(device_v<size_t>& indices, thrust::default_random_engine& rng) {
    thrust::sequence(indices.begin(), indices.end());
    thrust::shuffle(indices.begin(), indices.end(), rng);
}

void tournament(device_v<double>& population, device_v<double>& fitness, const device_v<size_t>& indices,
                unsigned int seed) {
    auto start = thrust::make_counting_iterator<size_t>(0);

    thrust::for_each(thrust::device, start, start + indices.size() / 2,
                     tournament_selection{thrust::raw_pointer_cast(population.data()),
                                          thrust::raw_pointer_cast(fitness.data()),
                                          thrust::raw_pointer_cast(indices.data()), params::GEN_SIZE, params::P_SELECT,
                                          params::P_WIN, seed});
}

void crossover(device_v<double>& population, const device_v<size_t>& indices, unsigned int seed) {
    auto start = thrust::make_counting_iterator<size_t>(0);

    thrust::for_each(thrust::device, start, start + indices.size() / 2,
                     point_crossover{thrust::raw_pointer_cast(population.data()),
                                     thrust::raw_pointer_cast(indices.data()), params::GEN_SIZE, params::P_CROSS,
                                     seed});
}

void mutation(device_v<double>& population, unsigned int seed) {
    auto start = thrust::make_counting_iterator<size_t>(0);

    thrust::transform(
        population.begin(), population.end(), start, population.begin(),
        mutate_gen{params::P_MUTATE, params::MUTATION_VALUE, params::MIN_GEN_VALUE, params::MAX_GEN_VALUE, seed});
}

int main() {
    device_v<double> population(params::POPULATION_SIZE * params::GEN_SIZE);
    device_v<size_t> indices(params::POPULATION_SIZE);
    device_v<double> fitness(params::POPULATION_SIZE);
    // device_v<double> best(params::T_MAX);
    // device_v<double> average(params::T_MAX);

    thrust::default_random_engine rng(params::SEED);

    generate_population(population, rng());
    calculate_fitness(population, fitness);

    for (size_t t = 0; t < params::T_MAX; ++t) {
        shuffle_population(indices, rng);
        tournament(population, fitness, indices, rng());

        shuffle_population(indices, rng);
        crossover(population, indices, rng());

        mutation(population, rng());

        calculate_fitness(population, fitness);
    }
}