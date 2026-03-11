#include <iostream>
#include <fstream>
#include <vector>
#include <thread>
#include <mutex>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <NvInfer.h>
#include <cuda_runtime_api.h>

using namespace nvinfer1;

// Logger TensorRT
class Logger : public ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::cout << "[TRT] " << msg << std::endl;
    }
} gLogger;

std::mutex mtx;
cv::Mat shared_frame;
bool running = true;

// Am gasit lista asta de clase
const std::vector<std::string> CLASS_NAMES = {
    "persoana", "bicicleta", "masina", "motocicleta", "avion", "autobuz", "tren", "camion", "barca",
    "semafor", "hidrant", "semn stop", "parcometru", "banca", "pasare", "pisica", "caine", "cal",
    "oaie", "vaca", "elefant", "urs", "zebra", "girafa", "rucsac", "umbrela", "geanta", "cravata",
    "valiza", "frisbee", "schiuri", "snowboard", "minge", "zmeu", "bata baseball", "manusa baseball",
    "skateboard", "placa surf", "racheta tenis", "sticla", "pahar vin", "cana", "furculita", "cutit",
    "lingura", "bol", "banana", "mar", "sandvis", "portocala", "broccoli", "morcov", "hot dog",
    "pizza", "gogose", "tort", "scaun", "canapea", "planta", "pat", "masa", "toaleta", "tv",
    "laptop", "mouse", "telecomanda", "tastatura", "telefon", "microunde", "cuptor", "prajitor",
    "chiuveta", "frigider", "carte", "ceas", "vaza", "foarfece", "ursulet", "uscator par", "periuta dinti"
};

// Culori pentru clase
cv::Scalar getClassColor(int class_id) {
    srand(class_id + 123);
    return cv::Scalar(rand() % 255, rand() % 255, rand() % 255);
}

void captureFunc(std::string url) {
    cv::VideoCapture cap(url);
    if (!cap.isOpened()) {
        std::cerr << "Deschide camera " << url << std::endl;
        running = false; return;
    }
    while (running) {
        cv::Mat temp;
        cap >> temp;
        if (temp.empty()) continue;
        mtx.lock();
        shared_frame = temp.clone();
        mtx.unlock();
    }
}

int main() {
    // Folosesc camera telefonului
    std::string ip_url = "http://10.74.192.252:8080/video";
    std::thread capThread(captureFunc, ip_url);

    // Folosesc video .mp4
    //std::string video_path = "video_test.mp4";
    //std::thread capThread(captureFunc, video_path);

    // Load la engine
    std::ifstream file("yolov8n.engine", std::ios::binary);
    if (!file.good()) {
        std::cerr << "Can't find engine" << std::endl;
        return -1;
    }
    file.seekg(0, file.end);
    size_t size = file.tellg();
    file.seekg(0, file.beg);
    char* engineData = new char[size];
    file.read(engineData, size);

    IRuntime* runtime = createInferRuntime(gLogger);
    ICudaEngine* engine = runtime->deserializeCudaEngine(engineData, size);
    IExecutionContext* context = engine->createExecutionContext();

    // Alocam memorie gpu
    void* buffers[2];
    size_t inputSize = 1 * 3 * 640 * 640 * sizeof(float);
    size_t outputSize = 1 * 84 * 8400 * sizeof(float);
    cudaMalloc(&buffers[0], inputSize);
    cudaMalloc(&buffers[1], outputSize);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    std::cout << "Start" << std::endl;

    while (running) {
        auto start_time = std::chrono::high_resolution_clock::now();

        cv::Mat frame;
        mtx.lock();
        if (!shared_frame.empty()) shared_frame.copyTo(frame);
        mtx.unlock();

        if (frame.empty()) continue;

        // Pre procesare
        cv::Mat resized;
        cv::resize(frame, resized, cv::Size(640, 640));
        cv::Mat float_img;
        resized.convertTo(float_img, CV_32FC3, 1.0 / 255.0);

        std::vector<float> input_data(1 * 3 * 640 * 640);
        for (int c = 0; c < 3; ++c) {
            for (int i = 0; i < 640 * 640; ++i) {
                input_data[c * 640 * 640 + i] = ((float*)float_img.data)[i * 3 + c];
            }
        }

        // Lucrez pe gpu
        cudaMemcpyAsync(buffers[0], input_data.data(), inputSize, cudaMemcpyHostToDevice, stream);
        context->setTensorAddress("images", buffers[0]);
        context->setTensorAddress("output0", buffers[1]);
        context->enqueueV3(stream);

        std::vector<float> output(84 * 8400);
        cudaMemcpyAsync(output.data(), buffers[1], outputSize, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        std::vector<cv::Rect> boxes;
        std::vector<float> confidences;
        std::vector<int> class_ids;

        //colectez toate detectiile
        for (int i = 0; i < 8400; ++i) {
            float max_score = 0;
            int class_id = -1;
            for (int c = 4; c < 84; ++c) {
                float score = output[c * 8400 + i];
                if (score > max_score) {
                    max_score = score;
                    class_id = c - 4;
                }
            }

            if (max_score > 0.45) { // Prag de încredere 45
                float x_center = output[0 * 8400 + i] * (frame.cols / 640.0);
                float y_center = output[1 * 8400 + i] * (frame.rows / 640.0);
                float w = output[2 * 8400 + i] * (frame.cols / 640.0);
                float h = output[3 * 8400 + i] * (frame.rows / 640.0);

                    boxes.push_back(cv::Rect(x_center - w/2, y_center - h/2, w, h));
                    confidences.push_back(max_score);
                    class_ids.push_back(class_id);
                }
            }

            // algoritm nms
            std::vector<int> indices;
            cv::dnn::NMSBoxes(boxes, confidences, 0.45, 0.5, indices);

            // desenez cutiile filtrate
            for (int idx : indices) {
                cv::Rect box = boxes[idx];
                int class_id = class_ids[idx];
                float confidence = confidences[idx];
                cv::Scalar color = getClassColor(class_id);

                cv::rectangle(frame, box, color, 3);

                std::string label = CLASS_NAMES[class_id] + ": " + std::to_string((int)(confidence * 100)) + "%";
                int baseLine;
                cv::Size textSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &baseLine);
                cv::rectangle(frame, cv::Point(box.x, box.y - textSize.height - 10),
                              cv::Point(box.x + textSize.width, box.y), color, -1);

                cv::putText(frame, label, cv::Point(box.x, box.y - 5),
                            cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
                }

        // Afisare FPS
        auto end_time = std::chrono::high_resolution_clock::now();
        double fps = 1.0 / std::chrono::duration<double>(end_time - start_time).count();
        cv::putText(frame, "FPS: " + std::to_string((int)fps), cv::Point(30, 50),
                    cv::FONT_HERSHEY_DUPLEX, 1.2, cv::Scalar(0, 0, 255), 2);

        cv::imshow("Jetson Orin Nano - YOLOv8 Real-Time", frame);
        if (cv::waitKey(1) == 'q') running = false;
    }

    // Frees
    running = false;
    capThread.join();
    cudaStreamDestroy(stream);
    cudaFree(buffers[0]);
    cudaFree(buffers[1]);
    delete[] engineData;

    std::cout << "Sistem oprit cu succes." << std::endl;
    return 0;
}
