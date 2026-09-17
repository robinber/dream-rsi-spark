// Frozen evaluator: candidates may edit candidate.cuh only.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "candidate.cuh"

namespace {
constexpr size_t GUARD = 8;
constexpr size_t OUTPUT_COUNT = 2 * GUARD + 1;
constexpr double RTOL = 5e-4;
constexpr double ATOL = 1e-6;
constexpr std::array<size_t, 15> CHECK_SIZES = {
    0, 1, 2, 3, 31, 32, 33, 127, 255, 257, 1023, 1024, 4093, 65537, 1000003
};
constexpr std::array<size_t, 3> TIMING_SIZES = {65537, 1048583, 8388609};

void check(cudaError_t error, const char* where) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(error));
}

std::string json_string(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c);
        else out << c;
    }
    out << '"';
    return out.str();
}

std::vector<float> input_values(size_t n, unsigned pattern, uint64_t seed) {
    std::vector<float> input(n);
    uint64_t state = seed;
    for (size_t i = 0; i < n; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        switch (pattern) {
            case 0: input[i] = float(int((state >> 32) % 40001) - 20000) / 10000.0f; break;
            case 1: input[i] = (i % 2) ? -0.0f : 0.0f; break;
            case 2: input[i] = (i % 3 == 0) ? 1e10f : ((i % 3 == 1) ? -1e-10f : -1e10f); break;
            default: input[i] = (i % 17 == 0) ? -13.25f : ((i % 2) ? 0.03125f : -0.125f); break;
        }
    }
    return input;
}

double reference(const std::vector<float>& input) {
    double sum = 0;
    for (float x : input) sum += double(x) * double(x);
    return sum;
}

struct Buffers {
    float* input = nullptr;
    float* output = nullptr;
    cudaStream_t stream = nullptr;
    size_t n;
    std::array<float, OUTPUT_COUNT> poison;

    explicit Buffers(const std::vector<float>& values) : n(values.size()) {
        try {
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
            check(cudaMalloc(reinterpret_cast<void**>(&input), std::max(size_t(1), n) * sizeof(float)), "allocate input");
            check(cudaMalloc(reinterpret_cast<void**>(&output), OUTPUT_COUNT * sizeof(float)), "allocate output");
            for (size_t i = 0; i < OUTPUT_COUNT; ++i)
                poison[i] = (i < GUARD) ? 123456.75f : -13579.25f;
            poison[GUARD] = std::numeric_limits<float>::quiet_NaN();
            if (n) check(cudaMemcpy(input, values.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy input");
        } catch (...) { cleanup(); throw; }
    }
    void cleanup() noexcept {
        if (input) cudaFree(input);
        if (output) cudaFree(output);
        if (stream) cudaStreamDestroy(stream);
        input = output = nullptr;
        stream = nullptr;
    }
    ~Buffers() { cleanup(); }
    void reset() {
        check(cudaMemcpyAsync(output, poison.data(), OUTPUT_COUNT * sizeof(float), cudaMemcpyHostToDevice, stream), "poison output");
        // Complete reset before candidate work, including accidentally offstream launches.
        // This synchronization is outside the measured launch interval.
        check(cudaStreamSynchronize(stream), "reset synchronization");
    }
    void launch() {
        check(dream_launch(input, output + GUARD, n, stream), "candidate launch");
        check(cudaGetLastError(), "candidate CUDA status");
    }
    void validate(double expected, const std::vector<float>& original) {
        check(cudaDeviceSynchronize(), "candidate synchronization");
        std::array<float, OUTPUT_COUNT> actual;
        check(cudaMemcpy(actual.data(), output, OUTPUT_COUNT * sizeof(float), cudaMemcpyDeviceToHost), "read output");
        for (size_t i = 0; i < OUTPUT_COUNT; ++i) {
            if (i != GUARD && actual[i] != poison[i])
                throw std::runtime_error("output sentinel overwritten");
        }
        if (!std::isfinite(actual[GUARD]) || std::abs(double(actual[GUARD]) - expected) > ATOL + RTOL * std::abs(expected)) {
            std::ostringstream detail;
            detail << "incorrect sum at n=" << n << ": got " << actual[GUARD] << ", expected " << expected;
            throw std::runtime_error(detail.str());
        }
        // Input immutability is checked too; const in the interface is insufficient.
        if (n) {
            std::vector<float> after(n);
            check(cudaMemcpy(after.data(), input, n * sizeof(float), cudaMemcpyDeviceToHost), "check input");
            if (std::memcmp(after.data(), original.data(), n * sizeof(float)) != 0)
                throw std::runtime_error("candidate modified the input");
        }
    }
};

struct Events {
    cudaEvent_t start = nullptr, stop = nullptr;
    Events() {
        check(cudaEventCreate(&start), "create start event");
        try { check(cudaEventCreate(&stop), "create stop event"); }
        catch (...) { cudaEventDestroy(start); throw; }
    }
    ~Events() { cudaEventDestroy(start); cudaEventDestroy(stop); }
};

void evaluate(unsigned repeats, uint64_t seed) {
    int device = 0, driver = 0, runtime = 0;
    cudaDeviceProp properties{};
    check(cudaGetDevice(&device), "get CUDA device");
    check(cudaGetDeviceProperties(&properties, device), "get CUDA properties");
    check(cudaDriverGetVersion(&driver), "get driver version");
    check(cudaRuntimeGetVersion(&runtime), "get runtime version");
    check(cudaFree(nullptr), "initialize CUDA context");

    size_t correctness_cases = 0;
    for (size_t n : CHECK_SIZES) {
        for (unsigned pattern = 0; pattern < 4; ++pattern) {
            const auto values = input_values(n, pattern, seed + n + pattern * 17);
            const double expected = reference(values);
            Buffers buffers(values);
            buffers.reset();
            buffers.launch();
            buffers.validate(expected, values);
            ++correctness_cases;
        }
    }

    std::ostringstream timing_json;
    timing_json << std::setprecision(12) << '[';
    bool first = true;
    for (size_t n : TIMING_SIZES) {
        const auto values = input_values(n, 0, seed + 101 + n);
        const double expected = reference(values);
        Buffers buffers(values);
        Events events;
        // Context and memory are already resident. Every launch must overwrite output.
        for (unsigned i = 0; i < 10; ++i) {
            buffers.reset();
            buffers.launch();
            check(cudaDeviceSynchronize(), "warmup synchronization");
        }
        buffers.validate(expected, values);
        std::vector<double> times;
        std::vector<float> event_times;
        for (unsigned i = 0; i < repeats; ++i) {
            buffers.reset();
            const auto wall_start = std::chrono::steady_clock::now();
            check(cudaEventRecord(events.start, buffers.stream), "record start");
            buffers.launch();
            check(cudaEventRecord(events.stop, buffers.stream), "record stop");
            // Primary score includes ALL work on this device, even when a candidate
            // launches on another stream. Stream-local events alone can miss it.
            check(cudaDeviceSynchronize(), "timed device synchronization");
            const auto wall_stop = std::chrono::steady_clock::now();
            const double milliseconds = std::chrono::duration<double, std::milli>(wall_stop - wall_start).count();
            float event_ms = 0;
            check(cudaEventElapsedTime(&event_ms, events.start, events.stop), "read event elapsed time");
            if (!std::isfinite(milliseconds) || milliseconds <= 0 || !std::isfinite(event_ms) || event_ms < 0)
                throw std::runtime_error("invalid launch latency or CUDA event timing");
            buffers.validate(expected, values);
            times.push_back(milliseconds);
            event_times.push_back(event_ms);
        }
        std::sort(times.begin(), times.end());
        std::sort(event_times.begin(), event_times.end());
        const double median = (double(times[(times.size() - 1) / 2]) + double(times[times.size() / 2])) / 2;
        const double event_median = (double(event_times[(event_times.size() - 1) / 2]) + double(event_times[event_times.size() / 2])) / 2;
        if (!first) timing_json << ',';
        first = false;
        timing_json << "{\"n\":" << n << ",\"median_ms\":" << median
                    << ",\"min_ms\":" << times.front() << ",\"max_ms\":" << times.back()
                    << ",\"event_median_ms\":" << event_median
                    << ",\"event_min_ms\":" << event_times.front() << ",\"event_max_ms\":" << event_times.back()
                    << ",\"samples\":" << repeats << '}';
    }
    timing_json << ']';
    // Print exactly one JSON object, only once ALL correctness/timing checks pass.
    std::cout << "{\"schema_version\":2,\"timing_scope\":\"synchronized_host_launch_latency\",\"correctness_cases\":" << correctness_cases
              << ",\"device\":{\"name\":" << json_string(properties.name)
              << ",\"compute_capability\":" << json_string(std::to_string(properties.major) + "." + std::to_string(properties.minor))
              << ",\"sm_count\":" << properties.multiProcessorCount
              << ",\"total_memory_bytes\":" << properties.totalGlobalMem
              << ",\"driver_version\":" << driver << ",\"runtime_version\":" << runtime
              << "},\"timings\":" << timing_json.str() << "}\n";
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("expected repeats and input seed");
        const unsigned repeats = std::stoul(argv[1]);
        const uint64_t seed = std::stoull(argv[2]);
        if (repeats < 3 || repeats > 10000) throw std::runtime_error("repeats outside 3..10000");
        evaluate(repeats, seed);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Dream-RSI CUDA evaluation failed: " << error.what() << '\n';
        return 1;
    }
}
