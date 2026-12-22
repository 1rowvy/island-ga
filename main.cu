#include "thrust/detail/for_each.inl"
#include "thrust/detail/raw_pointer_cast.h"
#include "thrust/detail/reduce.inl"
#include "thrust/iterator/transform_iterator.h"
#include "thrust/random/uniform_int_distribution.h"
#include "thrust/random/uniform_real_distribution.h"
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cuda/iterator>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iostream>
#include <string>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/extrema.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/random.h>
#include <thrust/sequence.h>
#include <thrust/shuffle.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

namespace params {
    constexpr int POPULATION_SIZE = 4096;
    constexpr int GEN_SIZE = 1000;
    constexpr double MIN_GEN_VALUE = -100.0;
    constexpr double MAX_GEN_VALUE = 100.0;
    constexpr double P_SELECT = 1.0;
    constexpr double P_WIN = 1.0;
    constexpr double P_CROSS = 0.5;
    constexpr double P_MUTATE = 0.075;
    constexpr double MUTATION_VALUE = 22.5;
    constexpr unsigned int SEED = 23;
    constexpr size_t T_MAX = 10000;
    constexpr size_t ISLAND_COUNT = 4;
    constexpr size_t ISLAND_SIZE = POPULATION_SIZE / ISLAND_COUNT;
    constexpr size_t DT = 100;
    constexpr size_t FRACTION = 4;
    constexpr size_t MIGRANTS_PER_ISLAND = ISLAND_SIZE / FRACTION;
    constexpr size_t MIGRANTS_COUNT = MIGRANTS_PER_ISLAND * ISLAND_COUNT;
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

struct fitness_comparator {
    const double* fitness;

    __device__ bool operator()(size_t a, size_t b) const {
        return fitness[a] < fitness[b];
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
    const double* fitness;
    size_t gen_size;
    double inverse_initial_fitness;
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

        const double k = sqrt(fitness[index / gen_size] * inverse_initial_fitness);

        gen += mutation_value * k * (2.0 * r_mutate(rng) - 1.0);

        if (gen < min_gen_value) {
            gen = min_gen_value;
        } else if (gen > max_gen_value) {
            gen = max_gen_value;
        }

        return gen;
    }
};

struct copy_migrants {
    double* population;
    const size_t* migrants;
    const size_t* victims;
    size_t gen_size;

    __device__ void operator()(size_t i) const {
        size_t migrant = i / gen_size;
        size_t gen = i % gen_size;

        size_t origin = migrants[migrant];
        size_t target = victims[migrant];

        population[target * gen_size + gen] = population[origin * gen_size + gen];
    }
};

struct select_migrants {
    const size_t* ranked_indices;
    size_t* migrants;
    size_t* victims;
    size_t island_size;
    size_t migrants_per_island;

    __device__ void operator()(size_t i) const {
        size_t island = i / migrants_per_island;
        size_t offset = i % migrants_per_island;

        size_t start = island * island_size;
        size_t end = start + island_size;

        migrants[i] = ranked_indices[start + offset];
        victims[i] = ranked_indices[end - migrants_per_island + offset];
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

void mutation(device_v<double>& population, const device_v<double>& fitness, double inverse_initial_fitness,
              unsigned int seed) {
    auto start = thrust::make_counting_iterator<size_t>(0);

    thrust::transform(population.begin(), population.end(), start, population.begin(),
                      mutate_gen{thrust::raw_pointer_cast(fitness.data()), params::GEN_SIZE, inverse_initial_fitness,
                                 params::P_MUTATE, params::MUTATION_VALUE, params::MIN_GEN_VALUE, params::MAX_GEN_VALUE,
                                 seed});
}

void print_statistics(const host_v<double>& best, const host_v<double>& average, size_t step) {
    printf("Population: %d | Gen Size: %d | Generations: %zu\n\n", params::POPULATION_SIZE, params::GEN_SIZE,
           params::T_MAX);

    const char* line = "+------------+------------------+------------------+\n";

    printf("%s", line);
    printf("%10s | %16s | %16s \n", "Generation", "Best", "Average");
    printf("%s", line);

    for (size_t t = 0; t < best.size(); ++t) {
        if (t == 0 || (t + 1) % step == 0 || t + 1 == best.size()) {
            printf("%10zu | %16.8e | %16.8e \n", t + 1, best[t], average[t]);
        }
    }

    printf("%s", line);
}

void shuffle_island(device_v<size_t>& indices, thrust::default_random_engine& rng) {
    for (size_t i = 0; i < params::ISLAND_COUNT; ++i) {
        size_t start = i * params::ISLAND_SIZE;
        size_t end = start + params::ISLAND_SIZE;

        thrust::shuffle(indices.begin() + start, indices.begin() + end, rng);
    }
}

void rank_islands(device_v<size_t>& ranked_indeces, const device_v<double>& fitness) {
    thrust::sequence(ranked_indeces.begin(), ranked_indeces.end());

    for (size_t i = 0; i < params::ISLAND_COUNT; ++i) {
        size_t start = i * params::ISLAND_SIZE;
        size_t end = start + params::ISLAND_SIZE;

        thrust::sort(ranked_indeces.begin() + start, ranked_indeces.begin() + end,
                     fitness_comparator{thrust::raw_pointer_cast(fitness.data())});
    }
}

void migration(device_v<double>& population, device_v<double>& fitness, device_v<size_t>& ranked_indices,
               device_v<size_t>& migrants, device_v<size_t>& victims, thrust::default_random_engine& rng) {
    rank_islands(ranked_indices, fitness);

    auto start = thrust::make_counting_iterator(0);
    thrust::for_each(
        thrust::device, start, start + params::MIGRANTS_COUNT,
        select_migrants{thrust::raw_pointer_cast(ranked_indices.data()), thrust::raw_pointer_cast(migrants.data()),
                        thrust::raw_pointer_cast(victims.data()), params::ISLAND_SIZE, params::MIGRANTS_PER_ISLAND});

    thrust::shuffle(migrants.begin(), migrants.end(), rng);

    thrust::for_each(thrust::device, start, start + params::MIGRANTS_COUNT * params::GEN_SIZE,
                     copy_migrants{thrust::raw_pointer_cast(population.data()),
                                   thrust::raw_pointer_cast(migrants.data()), thrust::raw_pointer_cast(victims.data()),
                                   params::GEN_SIZE});

    calculate_fitness(population, fitness);
}

void save_statistics(const host_v<double>& best, const host_v<double>& average) {
    std::filesystem::create_directories("results");

    std::string filename = "results/pop" + std::to_string(params::POPULATION_SIZE) + "_gen" +
                           std::to_string(params::GEN_SIZE) + "_dt" + std::to_string(params::DT) + "_frac" +
                           std::to_string(params::FRACTION) + "_seed" + std::to_string(params::SEED) + ".csv";

    std::ofstream file(filename);

    file.precision(17);
    file << std::scientific;
    file << "generation,best,average\n";

    for (size_t t = 0; t < best.size(); ++t) {
        file << t + 1 << ',' << best[t] << ',' << average[t] << '\n';
    }
}

void save_experiment(double elapsed, double best, double average) {
    const std::string filename = "results/experiments.csv";

    bool write_header = !std::filesystem::exists(filename) || std::filesystem::file_size(filename) == 0;

    std::ofstream file(filename, std::ios::app);

    if (write_header) {
        file << "population_size,gen_size,t_max,island_count,dt,fraction,"
                "p_select,p_win,p_cross,p_mutate,mutation_value,"
                "seed,time,best,average\n";
    }

    file.precision(17);

    file << params::POPULATION_SIZE << ',' << params::GEN_SIZE << ',' << params::T_MAX << ',' << params::ISLAND_COUNT
         << ',' << params::DT << ',' << params::FRACTION << ',' << params::P_SELECT << ',' << params::P_WIN << ','
         << params::P_CROSS << ',' << params::P_MUTATE << ',' << params::MUTATION_VALUE << ',' << params::SEED << ','
         << elapsed << ',' << best << ',' << average << '\n';
}

int main() {
    device_v<double> population(params::POPULATION_SIZE * params::GEN_SIZE);
    device_v<size_t> indices(params::POPULATION_SIZE);
    device_v<double> fitness(params::POPULATION_SIZE);
    device_v<size_t> ranked_indices(params::POPULATION_SIZE);

    device_v<size_t> migrants(params::MIGRANTS_COUNT);
    device_v<size_t> victims(params::MIGRANTS_COUNT);

    host_v<double> best(params::T_MAX);
    host_v<double> average(params::T_MAX);

    thrust::default_random_engine rng(params::SEED);

    generate_population(population, rng());
    calculate_fitness(population, fitness);

    const double initial_max_fitness = *thrust::max_element(fitness.begin(), fitness.end());

    const double inverse_initial_fitness = initial_max_fitness > 0.0 ? 1.0 / initial_max_fitness : 0.0;

    thrust::sequence(indices.begin(), indices.end());

    cudaDeviceSynchronize();

    auto start = std::chrono::steady_clock::now();

    for (size_t t = 0; t < params::T_MAX; ++t) {
        shuffle_island(indices, rng);
        tournament(population, fitness, indices, rng());

        shuffle_island(indices, rng);
        crossover(population, indices, rng());

        mutation(population, fitness, inverse_initial_fitness, rng());

        calculate_fitness(population, fitness);

        if ((t + 1) % params::DT == 0)
            migration(population, fitness, ranked_indices, migrants, victims, rng);

        best[t] = *thrust::min_element(fitness.begin(), fitness.end());
        average[t] = thrust::reduce(fitness.begin(), fitness.end(), 0.0) / fitness.size();
    }

    cudaDeviceSynchronize();

    auto end = std::chrono::steady_clock::now();

    double elapsed = std::chrono::duration<double>(end - start).count();

    printf("Execution time: %.6f sec\n", elapsed);

    print_statistics(best, average, 100);

    save_statistics(best, average);
    save_experiment(elapsed, best.back(), average.back());

    return 0;
}