#include <include/detector.hpp>
namespace OCR
{
    Detector::Detector()
    {
        env_ = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "Detector");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_ = std::make_unique<Ort::Session>(env_, "../model/det/det_model.onnx", session_options);
        

        // 获取输入信息
        Ort::AllocatorWithDefaultOptions allocator;
        size_t num_inputs = session_->GetInputCount();
        input_names_.resize(num_inputs);
        input_names_str_.resize(num_inputs);
        for (size_t i = 0; i < num_inputs; i++)
        {
            auto input_name = session_->GetInputNameAllocated(i, allocator);
            input_names_str_[i] = input_name.get();
            input_names_[i] = input_names_str_[i].c_str();
            // std::cout << "Input " << i << " name: " << input_names_[i] << std::endl;
        }

        // 获取输出信息
        size_t num_outputs = session_->GetOutputCount();
        // std::cout << num_outputs << std::endl;
        output_names_.resize(num_outputs);
        output_names_str_.resize(num_outputs);
        for (size_t i = 0; i < num_outputs; i++)
        {
            auto output_name = session_->GetOutputNameAllocated(i, allocator);
            output_names_str_[i] = output_name.get();
            output_names_[i] = output_names_str_[i].c_str();
            // std::cout << "Output " << i << " name: " << output_names_[i] << std::endl;
        }
    }
    void Detector::run(cv::Mat &src_img, std::vector<OCRResult> &ocr_results)
    {
        cv::Mat det = src_img.clone();
        // 预处理图像
        pre_processor_.detResizeImg(det, det, "max", 960, ratio_h_, ratio_w_);
        pre_processor_.normalizeImg(&det, mean_, scale_, is_scale_);
        std::vector<float> input(1 * 3 * det.rows * det.cols, 0.0f);
        pre_processor_.permuteImg(&det, input.data());
        // 创建输入张量
        std::vector<int64_t> input_shape = {1, 3, det.rows, det.cols};
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, input.data(), input.size(), input_shape.data(), input_shape.size());
        auto output_tensors = session_->Run(
            Ort::RunOptions{nullptr},
            input_names_.data(), // 使用正确的输入名称数组
            &input_tensor,
            1,
            output_names_.data(), // 使用正确的输出名称数组
            1);
        //
        // 获取第一个输出张量的引用
        Ort::Value &output_tensor = output_tensors[0];
        // 获取输出张量的数据指针（浮点型）
        float *out_data = output_tensor.GetTensorMutableData<float>();
        // 获取输出张量的形状信息
        auto output_shape = output_tensor.GetTensorTypeAndShapeInfo().GetShape();
        // 提取输出张量的高度和宽度
        const size_t n2 = output_shape[2]; // 高度
        const size_t n3 = output_shape[3]; // 宽度
        const int n = n2 * n3;             // 总像素数
        // 创建向量存储原始预测值（浮点数）
        std::vector<float> pred(n, 0.0);
        // 创建向量存储转换后的像素值（0-255范围）
        std::vector<unsigned char> cbuf(n, ' ');

        for (int i = 0; i < n; i++)
        {
            pred[i] = float(out_data[i]);
            cbuf[i] = (unsigned char)((out_data[i]) * 255);
        }
        cv::Mat cbuf_map(n2, n3, CV_8UC1, (unsigned char *)cbuf.data());
        // 创建OpenCV矩阵存储预测数据：单通道32位浮点数
        // 使用pred数据创建OpenCV矩阵，用于后续处理
        // CV_32F: 32位浮点单通道
        cv::Mat pred_map(n2, n3, CV_32F, (float *)pred.data());
        cv::Mat bit_map;
        // 应用阈值处理：大于阈值设为255，否则为0
        cv::threshold(cbuf_map, bit_map, threshold_, maxvalue_, cv::THRESH_BINARY);
        if (use_dilation_)
        {
            // 创建2x2矩形结构元素
            cv::Mat dila_ele =
                cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2));
            // 执行膨胀操作
            cv::dilate(bit_map, bit_map, dila_ele);
        }
        std::vector<std::vector<std::vector<int>>> boxes;
        // 从二值图和预测图提取文本框
        boxes = post_processor_.BoxesFromBitmap(
            pred_map, bit_map, det_db_box_thresh_, det_db_unclip_ratio_,
            det_db_score_mode_);
        boxes = post_processor_.FilterTagDetRes(boxes, ratio_h_, ratio_w_, src_img);
        // // 在原图上绘制检测框
        // for (const auto &box : boxes)
        // {
        //     // 将浮点坐标转换为整数坐标
        //     std::vector<cv::Point> points;
        //     for (const auto &point : box)
        //     {
        //         points.push_back(cv::Point(static_cast<int>(point[0]), static_cast<int>(point[1])));
        //     }

        //     // 绘制多边形
        //     const cv::Point *pts = &points[0];
        //     int npts = points.size();
        //     cv::polylines(src_img, &pts, &npts, 1, true, cv::Scalar(0, 255, 0), 2);

        //     // 在第一个点处绘制一个小圆圈标记起点
        //     cv::circle(src_img, points[0], 3, cv::Scalar(0, 0, 255), -1);
        // }
        // // 显示带有检测框的原图
        // cv::namedWindow("Detection Result", cv::WINDOW_NORMAL);
        // cv::resizeWindow("Detection Result", 800, 800);
        // cv::imshow("Detection Result", src_img);

        // // 可选：保存结果图像
        // // cv::imwrite("../results/result_" + std::to_string(i) + ".jpg", original_image);

        // cv::waitKey(0);
        // std::cout<<"1"<<std::endl;
        for (int i = 0; i < boxes.size(); i++)
        {
            OCRResult res;
            res.box = boxes[i];
            ocr_results.push_back(res);
        }
        // std::cout << "1" << std::endl;

        // src_img = det;
    }
}