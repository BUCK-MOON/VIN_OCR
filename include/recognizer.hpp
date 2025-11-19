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
    class Recognizer
    {
        Ort::Env env_;
        std::unique_ptr<Ort::Session> session_;
        std::vector<const char *> input_names_;
        std::vector<std::string> input_names_str_;
        std::vector<const char *> output_names_;
        std::vector<std::string> output_names_str_;

        std::vector<float> mean_ = {0.5f, 0.5f, 0.5f};
        std::vector<float> scale_ = {1 / 0.5f, 1 / 0.5f, 1 / 0.5f};
        bool is_scale_ = true;

        std::vector<std::string> label_list_;
        int rec_batch_num_ = 6;
        int rec_img_h_ = 48;
        int rec_img_w_ = 320;

        std::vector<int> rec_image_shape_ = {3, rec_img_h_, rec_img_w_};
        RecPreProcessor pre_processor_;
        // DetPostProcessor post_processor_;
        std::vector<std::string> ReadDict(const std::string &path);
        std::vector<int> argsort(const std::vector<float> &array);
        template <class ForwardIterator>
        inline static size_t argmax(ForwardIterator first, ForwardIterator last)
        {
            return std::distance(first, std::max_element(first, last));
        }

    public:
        explicit Recognizer();
        void run(std::vector<cv::Mat> img_list, std::vector<OCRResult> &ocr_results);
    };
}