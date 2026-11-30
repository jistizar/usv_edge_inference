#include <depthai/depthai.hpp>
#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>
#include <fstream>
#include <chrono>
#include <memory>
#include <NvInfer.h>
#include <cuda_runtime_api.h>

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::cout << "[TRT] " << msg << std::endl;
    }
} gLogger;

__global__ void normalize_kernel(const unsigned char* input, float* output, int total_pixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_pixels) {
        float b = input[idx] / 255.0f;
        float g = input[total_pixels + idx] / 255.0f;
        float r = input[2 * total_pixels + idx] / 255.0f;
        output[idx] = (r - 0.485f) / 0.229f;
        output[total_pixels + idx] = (g - 0.456f) / 0.224f;
        output[2 * total_pixels + idx] = (b - 0.406f) / 0.225f;
    }
}

__global__ void argmax_kernel_1d(const float* input, unsigned char* output, int num_pixels, int num_classes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_pixels) {
        float max_val = -1e20f;
        unsigned char max_class = 0;
        for (int c = 0; c < num_classes; ++c) {
            float val = input[c * num_pixels + idx];
            if (val > max_val) {
                max_val = val;
                max_class = c;
            }
        }
        output[idx] = max_class;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) return -1;
    std::string engine_path = argv[1];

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
    const int total_pixels = inputW * inputH;
    const int singleFrameSize = 3 * total_pixels * sizeof(float);
    const int contextSize = T * singleFrameSize;
    const int outputSize = numClasses * total_pixels * sizeof(float);
    const int maskSize = total_pixels * sizeof(unsigned char);
    const int rawFrameBytes = 3 * total_pixels * sizeof(unsigned char);

    unsigned char *d_raw_frame, *d_mask;
    float *d_target, *d_context, *d_output;
    cudaMalloc(&d_raw_frame, rawFrameBytes);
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

    dai::DeviceInfo deviceInfo("169.254.1.222");
    auto device = std::make_shared<dai::Device>(deviceInfo);
    dai::Pipeline pipeline(device);

    auto camRgb = pipeline.create<dai::node::Camera>();
    camRgb->build();
    auto cameraOutput = camRgb->requestOutput(std::make_pair(inputW, inputH), dai::ImgFrame::Type::BGR888p);
    auto qRgb = cameraOutput->createOutputQueue(4, false);
    pipeline.start();

    int threadsPerBlock = 256;
    int blocksPerGrid = (total_pixels + threadsPerBlock - 1) / threadsPerBlock;
    std::cout << "\n[INFO] Navegacion iniciada con OAK-1 + TensorRT. Presiona Ctrl+C para salir.\n";

    int frame_count = 0;
    while (true) {
        auto t0 = std::chrono::high_resolution_clock::now();
        
        auto msg = qRgb->get(); 
        auto inRgb = std::dynamic_pointer_cast<dai::ImgFrame>(msg);
        if (!inRgb) continue;

        cudaMemcpyAsync(d_raw_frame, inRgb->getData().data(), rawFrameBytes, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_context + (singleFrameSize / sizeof(float)), d_context, singleFrameSize, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(d_context, d_target, singleFrameSize, cudaMemcpyDeviceToDevice, stream);
        
        normalize_kernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(d_raw_frame, d_target, total_pixels);
        context->enqueueV3(stream);
        argmax_kernel_1d<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(d_output, d_mask, total_pixels, numClasses);
        
        cudaStreamSynchronize(stream);
        auto t_end = std::chrono::high_resolution_clock::now();

        frame_count++;
        if (frame_count % 30 == 0) {
            double ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
            std::cout << "FPS: " << 1000.0 / ms << " (Latencia: " << ms << " ms)\n";
        }
    }
    return 0;
}
