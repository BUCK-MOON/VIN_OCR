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
    class Detector
    {
        Ort::Env env_;
        std::unique_ptr<Ort::Session> session_;
        std::vector<const char *> input_names_;
        std::vector<std::string> input_names_str_;
        std::vector<const char *> output_names_;
        std::vector<std::string> output_names_str_;
        DetPreProcessor pre_processor_;
        DetPostProcessor post_processor_;
        std::vector<float> mean_ = {0.485f, 0.456f, 0.406f};
        std::vector<float> scale_ = {1 / 0.229f, 1 / 0.224f, 1 / 0.225f};
        bool is_scale_ = true;
        float ratio_h_, ratio_w_;
        double det_db_thresh_ = 0.3;
        double det_db_box_thresh_ = 0.5;
        double det_db_unclip_ratio_ = 2.0;
        std::string det_db_score_mode_ = "slow";
        bool use_dilation_ = false;
        const double threshold_ = det_db_thresh_ * 255;
        const double maxvalue_ = 255;

    public:
        explicit Detector();
        void run(cv::Mat &src_img, std::vector<OCRResult> &ocr_results);
    };
}