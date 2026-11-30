#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>
#include <fstream>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <NvInfer.h>
#include <cuda_runtime_api.h>

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::cout << "[TRT] " << msg << std::endl;
    }
} gLogger;

// ====================================================================
// KERNELS DE CUDA C++
// ====================================================================

// 1. Kernel de Preprocesamiento: Resize Bilineal + BGR a RGB + Normalización ImageNet + HWC a CHW
__global__ void preprocess_kernel(const uchar3* input, float* output, 
                                  int in_width, int in_height, 
                                  int out_width, int out_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < out_width && y < out_height) {
        float src_x = (x + 0.5f) * ((float)in_width / out_width) - 0.5f;
        float src_y = (y + 0.5f) * ((float)in_height / out_height) - 0.5f;

        int x0 = max(0, (int)floorf(src_x));
        int x1 = min(in_width - 1, x0 + 1);
        int y0 = max(0, (int)floorf(src_y));
        int y1 = min(in_height - 1, y0 + 1);

        float dx = src_x - x0;
        float dy = src_y - y0;

        uchar3 p00 = input[y0 * in_width + x0];
        uchar3 p10 = input[y0 * in_width + x1];
        uchar3 p01 = input[y1 * in_width + x0];
        uchar3 p11 = input[y1 * in_width + x1];

        // Interpolación y conversión de BGR a RGB
        float b = (1-dx)*(1-dy)*p00.x + dx*(1-dy)*p10.x + (1-dx)*dy*p01.x + dx*dy*p11.x;
        float g = (1-dx)*(1-dy)*p00.y + dx*(1-dy)*p10.y + (1-dx)*dy*p01.y + dx*dy*p11.y;
        float r = (1-dx)*(1-dy)*p00.z + dx*(1-dy)*p10.z + (1-dx)*dy*p01.z + dx*dy*p11.z;

        int channel_size = out_width * out_height;
        int out_idx = y * out_width + x;

        // Normalización ImageNet y escritura CHW
        output[0 * channel_size + out_idx] = (r / 255.0f - 0.485f) / 0.229f;
        output[1 * channel_size + out_idx] = (g / 255.0f - 0.456f) / 0.224f;
        output[2 * channel_size + out_idx] = (b / 255.0f - 0.406f) / 0.225f;
    }
}

// 2. Kernel de Posprocesamiento: Argmax directo en VRAM
__global__ void argmax_kernel(const float* input, unsigned char* output, int width, int height, int num_classes) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int pixel_idx = y * width + x;
        int channel_size = width * height;

        float max_val = -1e20f;
        unsigned char max_class = 0;

        for (int c = 0; c < num_classes; ++c) {
            float val = input[c * channel_size + pixel_idx];
            if (val > max_val) {
                max_val = val;
                max_class = c;
            }
        }
        output[pixel_idx] = max_class;
    }
}

// ====================================================================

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
    const int singleFrameSize = 3 * inputW * inputH * sizeof(float);
    const int contextSize = T * singleFrameSize;
    const int outputSize = numClasses * inputW * inputH * sizeof(float);
    const int maskSize = inputW * inputH * sizeof(unsigned char);

    // Asignación de memoria en el Device (GPU)
    uchar3* d_raw_frame;
    float *d_target, *d_context, *d_output;
    unsigned char *d_mask;
    
    cudaMalloc(&d_target, singleFrameSize);
    cudaMalloc(&d_context, contextSize);
    cudaMalloc(&d_output, outputSize);
    cudaMalloc(&d_mask, maskSize);
    cudaMemset(d_context, 0, contextSize);

    context->setTensorAddress("input_target", d_target);
    context->setTensorAddress("input_context", d_context);
    context->setTensorAddress("output_logits", d_output);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    cv::VideoCapture cap(input_path);
    cv::Mat frame;
    cv::Mat output_mask(inputH, inputW, CV_8UC1);

    std::vector<double> t_pre, t_inf, t_post, t_total;
    int frame_count = 0;
    size_t max_raw_bytes = 0;

    // Configuración de Hilos de CUDA
    dim3 block(16, 16);
    dim3 grid((inputW + block.x - 1) / block.x, (inputH + block.y - 1) / block.y);

    std::cout << "\n==================================================" << std::endl;
    std::cout << "Inicio de Profiling Acelerado por CUDA - Jetson Orin Nano" << std::endl;
    std::cout << "Evaluando Modelo: " << engine_path << std::endl;
    std::cout << "==================================================\n" << std::endl;

    while (cap.read(frame) && frame_count < 500) {
        if (!frame.isContinuous()) frame = frame.clone();
        
        size_t current_raw_bytes = frame.cols * frame.rows * 3;
        if (current_raw_bytes > max_raw_bytes) {
            if (max_raw_bytes > 0) cudaFree(d_raw_frame);
            cudaMalloc(&d_raw_frame, current_raw_bytes);
            max_raw_bytes = current_raw_bytes;
        }

        auto t0 = std::chrono::high_resolution_clock::now();

        // 1. Preprocesamiento (GPU)
        cudaMemcpyAsync(d_raw_frame, frame.data, current_raw_bytes, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_context + (singleFrameSize / sizeof(float)), d_context, singleFrameSize, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(d_context, d_target, singleFrameSize, cudaMemcpyDeviceToDevice, stream);

        preprocess_kernel<<<grid, block, 0, stream>>>(d_raw_frame, d_target, frame.cols, frame.rows, inputW, inputH);
        cudaStreamSynchronize(stream);
        auto t1 = std::chrono::high_resolution_clock::now();

        // 2. Inferencia (GPU)
        context->enqueueV3(stream);
        cudaStreamSynchronize(stream);
        auto t2 = std::chrono::high_resolution_clock::now();

        // 3. Posprocesamiento (GPU)
        argmax_kernel<<<grid, block, 0, stream>>>(d_output, d_mask, inputW, inputH, numClasses);
        cudaMemcpyAsync(output_mask.data, d_mask, maskSize, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        auto t3 = std::chrono::high_resolution_clock::now();

        if (frame_count > 20) {
            t_pre.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            t_inf.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            t_post.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
            t_total.push_back(std::chrono::duration<double, std::milli>(t3 - t0).count());
        }
        frame_count++;
    }

    auto calcStats = [](std::vector<double>& v, std::string name) {
        if(v.empty()) return;
        std::sort(v.begin(), v.end());
        double sum = 0; for (double d : v) sum += d;
        double mean = sum / v.size();
        double p95 = v[std::floor(0.95 * v.size())];
        std::cout << name << " -> Media: " << mean << " ms | P95: " << p95 << " ms\n";
    };

    std::cout << "=== Resultados del Profiling ===" << std::endl;
    calcStats(t_pre, "T_resize_gpu ");
    calcStats(t_inf, "T_inference  ");
    calcStats(t_post, "T_argmax_gpu ");
    calcStats(t_total, "T_total      ");
    std::cout << "================================\n";

    cudaStreamDestroy(stream);
    cudaFree(d_raw_frame); cudaFree(d_target); cudaFree(d_context); 
    cudaFree(d_output); cudaFree(d_mask);
    delete context; delete engine; delete runtime;

    return 0;
}
