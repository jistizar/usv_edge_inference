#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>
#include <fstream>
#include <chrono>
#include <NvInfer.h>
#include <cuda_runtime_api.h>

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::cout << "[TRT] " << msg << std::endl;
    }
} gLogger;

// Kernel ajustado: Convierte de BGR entrelazado (USB) a RGB Planar (TensorRT)
__global__ void normalize_hwc_to_chw_kernel(const unsigned char* input, float* output, int total_pixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_pixels) {
        // Formato HWC de OpenCV (Píxeles contiguos: B, G, R)
        float b = input[idx * 3 + 0] / 255.0f;
        float g = input[idx * 3 + 1] / 255.0f;
        float r = input[idx * 3 + 2] / 255.0f;

        // Escribir en formato CHW normalizado
        output[idx] = (r - 0.485f) / 0.229f; // Canal R
        output[total_pixels + idx] = (g - 0.456f) / 0.224f; // Canal G
        output[2 * total_pixels + idx] = (b - 0.406f) / 0.225f; // Canal B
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
    if (argc < 2) {
        std::cerr << "Uso: " << argv[0] << " <ruta_engine_wasrt>\n";
        return -1;
    }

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
    const int rawFrameBytes = 3 * total_pixels * sizeof(unsigned char);

    unsigned char *d_raw_frame, *d_mask;
    float *d_target, *d_context, *d_output;
    cudaMalloc(&d_raw_frame, rawFrameBytes);
    cudaMalloc(&d_target, singleFrameSize);
    cudaMalloc(&d_context, contextSize);
    cudaMalloc(&d_output, outputSize);
    cudaMalloc(&d_mask, total_pixels * sizeof(unsigned char));
    cudaMemset(d_context, 0, contextSize);

    context->setTensorAddress("input_target", d_target);
    context->setTensorAddress("input_context", d_context);
    context->setTensorAddress("output_logits", d_output);
    
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Inicializar captura USB (Video4Linux2)
    cv::VideoCapture cap(0, cv::CAP_V4L2);
    if (!cap.isOpened()) {
        std::cerr << "[ERROR] No se pudo abrir la cámara USB en /dev/video0\n";
        return -1;
    }
    
    // Forzar resolución de hardware si la cámara lo soporta
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(cv::CAP_PROP_FPS, 30);

    int threadsPerBlock = 256;
    int blocksPerGrid = (total_pixels + threadsPerBlock - 1) / threadsPerBlock;
    std::cout << "\n[INFO] Inferencia iniciada con cámara USB. Presiona Ctrl+C para salir.\n";

    int frame_count = 0;
    cv::Mat frame, resized_frame;
    
    while (true) {
        auto t0 = std::chrono::high_resolution_clock::now();
        
        cap >> frame;
        if (frame.empty()) continue;

        // Redimensionar por CPU usando OpenCV (muy rápido para estas resoluciones)
        cv::resize(frame, resized_frame, cv::Size(inputW, inputH));

        // Transferir a GPU
        cudaMemcpyAsync(d_raw_frame, resized_frame.data, rawFrameBytes, cudaMemcpyHostToDevice, stream);
        
        // Desplazar contexto temporal
        cudaMemcpyAsync(d_context + (singleFrameSize / sizeof(float)), d_context, singleFrameSize, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(d_context, d_target, singleFrameSize, cudaMemcpyDeviceToDevice, stream);
        
        // Transformar de HWC a CHW y normalizar
        normalize_hwc_to_chw_kernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(d_raw_frame, d_target, total_pixels);
        
        // Ejecutar inferencia
        context->enqueueV3(stream);
        argmax_kernel_1d<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(d_output, d_mask, total_pixels, numClasses);
        
        cudaStreamSynchronize(stream);
        auto t_end = std::chrono::high_resolution_clock::now();

        frame_count++;
        if (frame_count % 30 == 0) {
            double ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
            std::cout << "FPS (USB): " << 1000.0 / ms << " (Latencia total: " << ms << " ms)\n";
        }
    }
    return 0;
}
