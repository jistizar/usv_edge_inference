#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>
#include <fstream>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <limits>
#include <cstring>

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::cout << "[TRT] " << msg << std::endl;
    }
} gLogger;

// Normalización ImageNet y conversión a CHW (Preprocesamiento)
void preprocessImageNet(const cv::Mat& input_image, float* host_buffer, int width, int height) {
    cv::Mat resized_img, float_img;
    cv::resize(input_image, resized_img, cv::Size(width, height), 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(resized_img, float_img, cv::COLOR_BGR2RGB);
    float_img.convertTo(float_img, CV_32FC3, 1.0f / 255.0f);

    std::vector<cv::Mat> chw_channels(3);
    cv::split(float_img, chw_channels);

    float mean[3] = {0.485f, 0.456f, 0.406f};
    float std[3] = {0.229f, 0.224f, 0.225f};
    int channel_size = width * height;

    for (int c = 0; c < 3; ++c) {
        float* channel_ptr = host_buffer + (c * channel_size);
        float* mat_ptr = (float*)chw_channels[c].data;
        for (int i = 0; i < channel_size; ++i) {
            channel_ptr[i] = (mat_ptr[i] - mean[c]) / std[c];
        }
    }
}

// Argmax (Posprocesamiento) restaurado de tu código original
void postprocessImage(const float* output_buffer, cv::Mat& output_mask, int width, int height, int num_classes) {
    output_mask.create(height, width, CV_8UC1);
    int channel_size = height * width;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int max_class = 0;
            float max_val = -std::numeric_limits<float>::infinity();
            int pixel_index = y * width + x;

            for (int c = 0; c < num_classes; ++c) {
                float val = output_buffer[c * channel_size + pixel_index];
                if (val > max_val) {
                    max_val = val;
                    max_class = c;
                }
            }
            output_mask.at<uchar>(y, x) = static_cast<uchar>(max_class);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Uso: " << argv[0] << " <ruta_engine_wasrt> <ruta_video>" << std::endl;
        return -1;
    }

    std::string engine_path = argv[1];
    std::string input_path = argv[2];

    std::ifstream file(engine_path, std::ios::binary);
    if(!file.good()) return -1;
    file.seekg(0, file.end);
    size_t size = file.tellg();
    file.seekg(0, file.beg);
    std::vector<char> trtModelStream(size);
    file.read(trtModelStream.data(), size);
    file.close();

    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(gLogger);
    nvinfer1::ICudaEngine* engine = runtime->deserializeCudaEngine(trtModelStream.data(), size);
    nvinfer1::IExecutionContext* context = engine->createExecutionContext();

    const int inputW = 512, inputH = 512, numClasses = 3, T = 2;
    const int targetSize = 3 * inputW * inputH * sizeof(float);
    const int contextSize = T * 3 * inputW * inputH * sizeof(float);
    const int outputSize = numClasses * inputW * inputH * sizeof(float);

    float* host_target = new float[3 * inputW * inputH];
    float* host_context = new float[T * 3 * inputW * inputH];
    float* host_output = new float[numClasses * inputW * inputH];
    std::memset(host_context, 0, contextSize);

    void *device_target, *device_context, *device_output;
    cudaMalloc(&device_target, targetSize);
    cudaMalloc(&device_context, contextSize);
    cudaMalloc(&device_output, outputSize);

    context->setTensorAddress("input_target", device_target);
    context->setTensorAddress("input_context", device_context);
    context->setTensorAddress("output_logits", device_output);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    cv::VideoCapture cap(input_path);
    cv::Mat frame, output_mask;
    
    // Vectores para estadísticas
    std::vector<double> t_pre, t_inf, t_post, t_total;
    int frame_count = 0;

    std::cout << "\n==================================================" << std::endl;
    std::cout << "Inicio de Profiling en Lote - Jetson Orin Nano" << std::endl;
    std::cout << "Evaluando Modelo: " << engine_path << std::endl;
    std::cout << "==================================================\n" << std::endl;

    while (cap.read(frame) && frame_count < 500) {
        auto t0 = std::chrono::high_resolution_clock::now();

        // 1. Preprocesamiento (CPU)
        int single_frame_size = 3 * inputW * inputH;
        std::memcpy(host_context + single_frame_size, host_context, single_frame_size * sizeof(float));
        std::memcpy(host_context, host_target, single_frame_size * sizeof(float));
        
        preprocessImageNet(frame, host_target, inputW, inputH);
        auto t1 = std::chrono::high_resolution_clock::now();

        // 2. Inferencia (GPU Asíncrona)
        cudaMemcpyAsync(device_target, host_target, targetSize, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(device_context, host_context, contextSize, cudaMemcpyHostToDevice, stream);
        context->enqueueV3(stream);
        cudaMemcpyAsync(host_output, device_output, outputSize, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream); // Bloquear hasta que termine la GPU para medir tiempo real
        auto t2 = std::chrono::high_resolution_clock::now();

        // 3. Posprocesamiento (CPU)
        postprocessImage(host_output, output_mask, inputW, inputH, numClasses);
        auto t3 = std::chrono::high_resolution_clock::now();
        
        double pre_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double inf_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        double post_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        double total_ms = std::chrono::duration<double, std::milli>(t3 - t0).count();
        
        if (frame_count > 20) {
            t_pre.push_back(pre_ms);
            t_inf.push_back(inf_ms);
            t_post.push_back(post_ms);
            t_total.push_back(total_ms);
        }
        frame_count++;
    }

    auto calcStats = [](std::vector<double>& v, std::string name) {
        if(v.empty()) return;
        std::sort(v.begin(), v.end());
        double sum = 0; for (double d : v) sum += d;
        double mean = sum / v.size();
        
        double sq_sum = 0;
        for (double d : v) sq_sum += (d - mean) * (d - mean);
        double std_dev = std::sqrt(sq_sum / v.size());
        double p95 = v[std::floor(0.95 * v.size())];

        std::cout << name << " -> Media: " << mean << " ms | Std (sigma): " << std_dev << " ms | P95: " << p95 << " ms\n";
    };

    std::cout << "=== Resultados del Profiling ===" << std::endl;
    calcStats(t_pre, "T_resize   ");
    calcStats(t_inf, "T_inference");
    calcStats(t_post, "T_post     ");
    calcStats(t_total, "T_total    ");
    std::cout << "================================\n";

    cudaStreamDestroy(stream);
    cudaFree(device_target); cudaFree(device_context); cudaFree(device_output);
    delete[] host_target; delete[] host_context; delete[] host_output;
    delete context; delete engine; delete runtime;

    return 0;
}
