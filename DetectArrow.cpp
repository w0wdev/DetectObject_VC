#pragma comment(lib, "../onnxruntime/lib/onnxruntime.lib")
#pragma comment(lib, "../opencv/lib/opencv_world480.lib")

#include "DetectArrow.h"

#define TESTMODE

cv::Mat loadImage(const std::string& imagePath) {
    cv::Mat img = cv::imread(imagePath);
    if (img.empty()) {
        std::cerr << "Error reading image: " << imagePath << std::endl;
        //exit(1);
    }
    std::cout << "image size is" << img.rows << std::endl;
    return img;
}

// Function to preprocess an image for YOLO-like models (resize, normalize)
cv::Mat preprocessImage(const cv::Mat& img, int target_width, int target_height, cv::Scalar color) {

    int img_w = img.cols;
    int img_h = img.rows;

    // Scale ratio (new / old) and compute padding
    float r = min(static_cast<float>(target_width) / img_w, static_cast<float>(target_height) / img_h);

    int new_unpad_w = static_cast<int>(round(img_w * r));
    int new_unpad_h = static_cast<int>(round(img_h * r));

    cv::Mat resized;
    cv::resize(img, resized, cv::Size(new_unpad_w, new_unpad_h));

    int dw = target_width - new_unpad_w;
    int dh = target_height - new_unpad_h;

    // Divide padding into 2 sides
    int top = dh / 2;
    int bottom = dh - top;
    int left = dw / 2;
    int right = dw - left;

    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right, cv::BORDER_CONSTANT, color);

    return padded;
}

void BlobFromImage(const cv::Mat& iImg, std::vector<float>& iBlob) {
    int channels = iImg.channels();        // Should be 3
    int imgHeight = iImg.rows;
    int imgWidth = iImg.cols;

    // Ensure input is in 8UC3 format
    CV_Assert(iImg.type() == CV_8UC3);

    for (int c = 0; c < channels; ++c) {
        for (int h = 0; h < imgHeight; ++h) {
            for (int w = 0; w < imgWidth; ++w) {
                // Swap BGR to RGB if needed (YOLO expects RGB)
                int c_corrected = 2 - c;  // BGR to RGB
                float pixel = static_cast<float>(iImg.at<cv::Vec3b>(h, w)[c_corrected]) / 255.0f;

                // Store in CHW order
                iBlob[c * imgHeight * imgWidth + h * imgWidth + w] = pixel;
            }
        }
    }
}

std::unique_ptr<Ort::Session> loadModel(const wchar_t* model_path, Ort::Env& env)
{
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);

    // Optional: set optimization level
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

    // Create session
    Ort::Session* session = new Ort::Session(env, model_path, session_options);
    return std::unique_ptr<Ort::Session>(session);
}

// Function to perform post-processing (bounding boxes, confidences, and class names)
void processResults( Ort::Value& output_tensor, cv::Mat &img, float conf_threshold) {
    std::vector<Detection> detections;
    // Get shape
    auto tensor_info = output_tensor.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> shape = tensor_info.GetShape();
    std::cout << "Output tensor shape: ";
    for (auto dim : shape) std::cout << dim << " ";
    std::cout << std::endl;

    int batch_size = (int)shape[0];
    int num_attrs = (int)shape[1];  // 8
    int num_boxes = (int)shape[2];  // 8400
    int num_classes = 4;

    std::vector<int> class_ids;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;
    cv::Mat rawData;

    // Get raw data
    float* output = output_tensor.GetTensorMutableData<float>();
    rawData = cv::Mat(num_attrs, num_boxes, CV_32F, output);
    rawData = rawData.t();

    float* data = (float*)rawData.data;

    for (int i = 0; i < nmsResult.size(); ++i)
    {
        Detection detection;
        int idx = nmsResult[i];
        detection.class_id = class_ids[idx];
        detection.confidence = confidences[idx];
        detection.box = boxes[idx];
        detections.push_back(detection);

    }
    std::sort(detections.begin(), detections.end(), [](const Detection& a, const Detection& b) {
        return a.box.x < b.box.x;
        });
    for (int i = 0; i < detections.size(); i++)
    {
        Detection detection = detections[i];
        std::cout << "class: " << vecName[detection.class_id] << "  confidence: " << detection.confidence
            << " x: " << detection.box.x << " y: " << detection.box.y << " width: " << detection.box.width
            << "height:" << detection.box.height << std::endl;
        cv::rectangle(img, detection.box, cv::Scalar(0, 255, 0), 2);
        std::string label = vecName[detection.class_id] + " " + cv::format("%.2f", detection.confidence);
        int baseline = 0;
        cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);

        cv::Point labelOrigin(detection.box.x, detection.box.y - 5 < 0 ? detection.box.y + labelSize.height + 5 : detection.box.y - 5);

        cv::rectangle(img, labelOrigin + cv::Point(0, baseline),
            labelOrigin + cv::Point(labelSize.width, -labelSize.height),
            cv::Scalar(0, 255, 0), cv::FILLED);

        cv::putText(img, label, labelOrigin, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
        cv::imwrite("detection_result.jpg", img);  // Save image
    }

    // OR display it in a window (for debugging)
    cv::imshow("Detections", img);
    cv::waitKey(0);  // Wait for key press
    cv::destroyAllWindows();
}

int main() {
    // Initialize environment and session options
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "YOLOv8");
    const wchar_t* model_path = L"/best.onnx";

#ifdef TESTMODE
    std::string image_directory = "/image";

    std::vector<std::string> image_paths;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(image_directory)) {
        if (entry.is_regular_file()) {
            std::string file_path = entry.path().generic_string();
            if (file_path.find(".bmp") != std::string::npos || file_path.find(".jpg") != std::string::npos || file_path.find(".png") != std::string::npos) {
                image_paths.push_back(file_path);
                std::cout << "found the image " << file_path << std::endl;
            }
        }
    }
    std::sort(image_paths.begin(), image_paths.end());
    std::string test_image = image_paths[0];
    std::cout << "Test image: " << test_image << std::endl;
    cv::Mat img = loadImage(test_image);
#else
    HWND hWnd = GetGameWnd();
    if (!hWnd)
    {
        return 1;
    }
    RECT rect;
    GetWindowRect(hWnd, &rect);
    int gameWidth = rect.right - rect.left;
    int gameHeight = rect.bottom - rect.top;
    BYTE* rgbBuffer = GetRgbBuffer(hWnd, 0, 0, gameWidth, gameHeight);
    if (!rgbBuffer) {
        return 2;
    }
    cv::Mat img(gameHeight, gameWidth, CV_8UC3, rgbBuffer);
#endif // TESTMODE

    Ort::AllocatorWithDefaultOptions allocator;
    // Path to your ONNX model
    auto model_session = loadModel(model_path, env);
    // Access the raw Ort::Session object
    Ort::Session& session = *model_session;  // Dereferencing unique_ptr to get a reference
    // Print input info
    size_t num_input_nodes = session.GetInputCount();
    std::cout << "Number of inputs = " << num_input_nodes << std::endl;
    std::vector<const char*> input_node_names(num_input_nodes);  // replace with your model's actual input name
    for (size_t i = 0; i < num_input_nodes; i++) {
        Ort::AllocatedStringPtr input_name_ptr = session.GetInputNameAllocated(i, allocator);
        std::string strInputName = input_name_ptr.get();
        input_node_names[i] = _strdup(strInputName.c_str());
        std::cout << "Input " << i << " : name = " << strInputName << std::endl;

        Ort::TypeInfo type_info = session.GetInputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        ONNXTensorElementDataType type = tensor_info.GetElementType();

        std::vector<int64_t> input_node_dims = tensor_info.GetShape();
        std::cout << "Input " << i << " dims: ";
        for (auto dim : input_node_dims) std::cout << dim << " ";
        std::cout << std::endl;
    }

    // Get output node names
    size_t num_output_nodes = session.GetOutputCount();
    std::vector<const char*> output_node_names(num_output_nodes);

    for (size_t i = 0; i < num_output_nodes; i++) {
        Ort::AllocatedStringPtr output_name_ptr = session.GetOutputNameAllocated(i, allocator);
        std::string strOutputName = output_name_ptr.get();
        output_node_names[i] = _strdup(strOutputName.c_str());
        std::cout << "Output " << i << " : name = " << strOutputName << std::endl;
    }

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

    cv::Mat preprocessed_img = preprocessImage(img, INPUT_WIDRH, INPUT_HEIGHT);
    #ifdef TESTMODE
        BOOL bSwapRB = TRUE;
    #else
        BOOL bSwapRB = FALSE;
    #endif
    cv::Mat blob = cv::dnn::blobFromImage(preprocessed_img, static_cast<double>(1.0 / 255.0), cv::Size(INPUT_WIDRH, INPUT_HEIGHT), cv::Scalar(), bSwapRB, false);

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, (float*)blob.data, 3 * INPUT_HEIGHT * INPUT_WIDRH, input_shape.data(), input_shape.size());
    
    std::vector <Ort::Value> output_tensors;
    try {
        output_tensors = session.Run(
            Ort::RunOptions{ nullptr },
            input_node_names.data(),
            &input_tensor,
            1,
            output_node_names.data(),
            output_node_names.size()
        );
        std::cout << "Inference successful." << std::endl;
    }
    catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime Error: " << e.what() << std::endl;
    }

    for (size_t i = 0; i < output_tensors.size(); ++i) {
        std::cout << "Processing output " << i << std::endl;
        Ort::Value& output_tensor = output_tensors[i];

        if (!output_tensor.IsTensor()) {
            std::cerr << "output_tensor is not a tensor!" << std::endl;
        }
        processResults(output_tensor, img, 0.6f);
    }
    
    return 0;
}
