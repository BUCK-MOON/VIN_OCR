#include <onnxruntime/onnxruntime_cxx_api.h>
#include <string>
#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include "include/ocr_processor.hpp"

using namespace OCR;
using namespace cv;

bool filter_and_find_vin(std::vector<OCRResult> &ocr_results)
{
    // VIN字符权重映射函数
    auto char_to_value = [](char c) -> int
    {
        if (std::isdigit(c))
            return c - '0';

        c = std::toupper(c);
        // clang-format off
    switch (c) {
        case 'A': case 'J': return 1;
        case 'B': case 'K': case 'S': return 2;
        case 'C': case 'L': case 'T': return 3;
        case 'D': case 'M': case 'U': return 4;
        case 'E': case 'N': case 'V': return 5;
        case 'F': case 'W': return 6;
        case 'G': case 'P': case 'X': return 7;
        case 'H': case 'Y': return 8;
        case 'R': case 'Z': return 9;
        default: return 0;
    }
        // clang-format on
    };

    // VIN校验权重
    const int weights[17] = {8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2};

    bool found_vin = false;
    auto it = ocr_results.begin();

    while (it != ocr_results.end())
    {
        std::string processed_text;

        // 预处理文本：移除非字母数字字符，转换为大写
        for (char c : it->text)
        {
            if (std::isalnum(c))
            {
                char upper_c = std::toupper(c);
                // 排除I、O、Q
                if (upper_c != 'I' && upper_c != 'O' && upper_c != 'Q')
                {
                    processed_text += upper_c;
                }
            }
        }

        // 检查长度是否为17
        if (processed_text.length() != 17)
        {
            it = ocr_results.erase(it);
            continue;
        }

        // 计算校验和
        int sum = 0;
        for (int i = 0; i < 17; i++)
        {
            sum += char_to_value(processed_text[i]) * weights[i];
        }

        int remainder = sum % 11;
        char check_digit = (remainder == 10) ? 'X' : '0' + remainder;

        // 验证校验位
        if (processed_text[8] == check_digit)
        {
            // 更新文本为处理后的VIN
            it->text = processed_text;
            found_vin = true;
            ++it;
        }
        else
        {
            it = ocr_results.erase(it);
        }
    }

    return found_vin;
}
int main()
{
    OCRProcessor ocr_processor;
    for (int i = 1; i <= 16; i++)
    {
        cv::Mat image = cv::imread("../images/" + std::to_string(i) + ".jpg");
        // std::cout << i << std::endl;

        if (image.empty())
        {
            std::cerr << "Failed to load image: " << i << std::endl;
            continue;
        }
        cv::Mat processor = image.clone();

        // std::vector<OCRResult> ocr_results;
        // ocr_results = ocr_processor.ocr(image);
        cv::Size window_size(1600, 1600);
        cv::Size step_size(200, 200);
        int x_steps = (image.cols - window_size.width) / step_size.width + 1;
        int y_steps = (image.rows - window_size.height) / step_size.height + 1;
        // 判断图像是否需要整图识别
        if (image.cols < window_size.width || image.rows < window_size.height)
        {
            // 图像尺寸小于滑窗，直接识别整张图
            // cv::Rect roi(0, 0, image.cols, image.rows);
            // cv::Mat window = image(roi).clone();

            std::vector<OCRResult> ocr_result = ocr_processor.ocr(image);
            for (const auto &result : ocr_result)
            {
                std::cout << result.text << std::endl;
            }
            // Utility::print_result(ocr_result);
            if (filter_and_find_vin(ocr_result))
            {
                // 找到VIN码，在原图上绘制结果
                for (const auto &result : ocr_result)
                {
                    // 绘制文本框
                    cv::rectangle(image,
                                  cv::Point(result.box[0][0], result.box[0][1]),
                                  cv::Point(result.box[2][0], result.box[2][1]),
                                  cv::Scalar(0, 255, 0), 2);

                    // 绘制VIN文本
                    cv::putText(image, result.text,
                                cv::Point(result.box[0][0], result.box[0][1] - 10),
                                cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 2);
                    std::cout << "找到VIN码" << std::endl;
                    std::cout << result.text << std::endl;
                }
            }
            else
            {
                std::cout << "未找到VIN码" << std::endl;
            }
            // 显示结果
            cv::namedWindow("VIN Detection Result", cv::WINDOW_NORMAL);
            cv::resizeWindow("VIN Detection Result", 800, 800);
            cv::imshow("VIN Detection Result", image);
            cv::waitKey(0);
        }
        else
        {
            int flag = false;
            // 正常滑窗处理
            int x_steps = (image.cols - window_size.width) / step_size.width + 1;
            int y_steps = (image.rows - window_size.height) / step_size.height + 1;

            for (int y = 0; y <= image.rows - window_size.height; y += step_size.height)
            {
                for (int x = 0; x <= image.cols - window_size.width; x += step_size.width)
                {
                    cv::Rect roi(x, y, window_size.width, window_size.height);
                    cv::Mat window = processor(roi).clone();
                    std::vector<OCRResult> ocr_result = ocr_processor.ocr(window);
                    for (const auto &result : ocr_result)
                    {
                        std::cout << result.text << std::endl;
                    }
                    if (filter_and_find_vin(ocr_result))
                    {
                        flag = true;
                        // 找到VIN码，在原图上绘制结果
                        for (const auto &result : ocr_result)
                        {
                            // 调整坐标到原图
                            std::vector<std::vector<int>> adjusted_box = result.box;
                            for (auto &point : adjusted_box)
                            {
                                point[0] += x; // 调整X坐标
                                point[1] += y; // 调整Y坐标
                            }
                            int a = x + y;
                            // std::cout << a << std::endl;
                            // 绘制文本框
                            cv::rectangle(image,
                                          cv::Point(adjusted_box[0][0], adjusted_box[0][1]),
                                          cv::Point(adjusted_box[2][0], adjusted_box[2][1]),
                                          cv::Scalar(0, 255, 0), 2);

                            // 绘制VIN文本
                            cv::putText(image, result.text,
                                        cv::Point(adjusted_box[0][0], adjusted_box[0][1] - 10),
                                        cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 2);
                            std::cout << "找到VIN码" << std::endl;
                            std::cout << result.text << std::endl;
                            break;
                        }
                    }
                }
                if (flag)
                {
                    break;
                }
            }
            if (!flag)
            {
                std::cout << "未找到VIN码" << std::endl;
            }
            // 显示结果
            cv::namedWindow("VIN Detection Result", cv::WINDOW_NORMAL);
            cv::resizeWindow("VIN Detection Result", 800, 800);
            cv::imshow("VIN Detection Result", image);
            cv::waitKey(0);
        }
    }
}