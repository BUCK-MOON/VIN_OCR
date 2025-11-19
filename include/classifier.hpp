#include "opencv2/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"
#include <opencv2/opencv.hpp>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <vector>

#include <cstring>
#include <fstream>
#include <numeric>

#include <include/preprocessor.hpp>
#include <include/postprocessor.hpp>
#include <include/commons.hpp>
#include <onnxruntime/onnxruntime_cxx_api.h>
namespace OCR
{
    class Classifier
    {
        Ort::Env env_;
        std::unique_ptr<Ort::Session> session_;
        std::vector<const char *> input_names_;
        std::vector<std::string> input_names_str_;
        std::vector<const char *> output_names_;
        std::vector<std::string> output_names_str_;

        double e = 1.0 / 255.0;
        std::vector<float> mean_ = {0.5f, 0.5f, 0.5f};
        std::vector<float> scale_ = {0.5f, 0.5f, 0.5f};
        int cls_batch_num_ = 1;
        std::vector<int> cls_image_shape_ = {3, 48, 192};
        ClsPreProcessor pre_processor_;
        template <class ForwardIterator>
        inline static size_t argmax(ForwardIterator first, ForwardIterator last)
        {
            return std::distance(first, std::max_element(first, last));
        }

    public:
        double cls_thresh_ = 0.5;
        explicit Classifier();
        void run(std::vector<cv::Mat> img_list, std::vector<OCRResult> &ocr_results);
    };
}