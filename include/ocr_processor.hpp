#pragma once
#include <include/detector.hpp>
#include <include/classifier.hpp>
#include <include/recognizer.hpp>
namespace OCR
{
    class OCRProcessor
    {
        Detector *detector_ = nullptr;
        Classifier *classifier_ = nullptr;
        Recognizer *recognizer_ = nullptr;
        cv::Mat getRotateCropImage(const cv::Mat &srcimage,
                                   std::vector<std::vector<int>> box);

    public:
        explicit OCRProcessor();
        ~OCRProcessor();

        std::vector<OCRResult> ocr(cv::Mat & img);
    };
} // namespace OCR