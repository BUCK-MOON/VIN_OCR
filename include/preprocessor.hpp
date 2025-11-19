#pragma once

#include <iostream>
#include <vector>

#include "opencv2/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"

namespace OCR
{
    class DetPreProcessor
    {
    public:
        virtual void detResizeImg(const cv::Mat &img, cv::Mat &resize_img,
                                  std::string limit_type, int limit_side_len, float &ratio_h,
                                  float &ratio_w);
        virtual void normalizeImg(cv::Mat *im, const std::vector<float> &mean,
                                  const std::vector<float> &scale, const bool is_scale = true);
        // RGB -> CHW
        virtual void permuteImg(const cv::Mat *im, float *data);
    };
    class ClsPreProcessor
    {
    public:
        virtual void clsResizeImg(const cv::Mat &img, cv::Mat &resize_img,
                                  const std::vector<int> &rec_image_shape = {3, 48, 192});
    };
    class RecPreProcessor
    {
    public:
        virtual void recResizeImg(const cv::Mat &img, cv::Mat &resize_img, float wh_ratio,
                                  const std::vector<int> &rec_image_shape = {3, 32, 320});
        virtual void normalizeImg(cv::Mat *im, const std::vector<float> &mean,
                                  const std::vector<float> &scale, const bool is_scale = true);
        virtual void permuteImg(const std::vector<cv::Mat> imgs, float *data);
    };
}
