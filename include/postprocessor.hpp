#pragma once

#include <chrono>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <stdlib.h>
#include <vector>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <numeric>

#include "opencv2/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"

#include <include/clipper.hpp> //用于多边形检测

namespace OCR
{
    class DetPostProcessor
    {
    public:
        std::vector<std::vector<std::vector<int>>>
        BoxesFromBitmap(const cv::Mat pred, const cv::Mat bitmap,
                        const float &box_thresh, const float &det_db_unclip_ratio,
                        const std::string &det_db_score_mode);
        std::vector<std::vector<std::vector<int>>> FilterTagDetRes(
            std::vector<std::vector<std::vector<int>>> boxes, float ratio_h,
            float ratio_w, cv::Mat srcimg);

    private:
        // 数值范围限制函数模板
        template <class T>
        inline T clamp(T x, T min, T max)
        {
            if (x > max)
                return max;
            if (x < min)
                return min;
            return x;
        }
        inline float clampf(float x, float min, float max)
        {
            if (x > max)
                return max;
            if (x < min)
                return min;
            return x;
        }
        inline int _max(int a, int b) { return a >= b ? a : b; }

        inline int _min(int a, int b) { return a >= b ? b : a; }
        // 将OpenCV Mat转换为二维浮点数数组
        static bool XsortFp32(std::vector<float> a, std::vector<float> b);
        static bool XsortInt(std::vector<int> a, std::vector<int> b);
        std::vector<std::vector<float>> Mat2Vector(cv::Mat mat);
        float PolygonScoreAcc(std::vector<cv::Point> contour,
                              cv::Mat pred);
        float BoxScoreFast(std::vector<std::vector<float>> box_array,
                           cv::Mat pred);
        std::vector<std::vector<float>> GetMiniBoxes(cv::RotatedRect box,
                                                     float &ssid);
        cv::RotatedRect UnClip(std::vector<std::vector<float>> box,
                               const float &unclip_ratio);
        std::vector<std::vector<int>> OrderPointsClockwise(std::vector<std::vector<int>> pts);
        void GetContourArea(const std::vector<std::vector<float>> &box,
                            float unclip_ratio, float &distance);
    };
}
