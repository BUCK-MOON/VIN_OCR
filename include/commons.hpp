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

namespace OCR
{
    struct OCRResult
    {
        std::vector<std::vector<int>> box;
        std::string text;
        float score = -1.0;
        float cls_score;
        int cls_label = -1;
    };
}