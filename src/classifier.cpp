#include <include/classifier.hpp>
namespace OCR
{
    Classifier::Classifier()
    {
        env_ = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "Classifier");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_ = std::make_unique<Ort::Session>(env_, "../model/cls/cls_model.onnx", session_options);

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
    void Classifier::run(std::vector<cv::Mat> img_list, std::vector<OCRResult> &ocr_results)
    {
        std::vector<int> cls_labels(img_list.size(), 0);
        std::vector<float> cls_scores(img_list.size(), 0);
        std::vector<double> cls_times;

        int img_num = img_list.size();
        for (int beg_img_no = 0; beg_img_no < img_num; beg_img_no += this->cls_batch_num_)
        {
            int end_img_no = std::min(img_num, beg_img_no + this->cls_batch_num_);
            int batch_num = end_img_no - beg_img_no;

            // 准备输入数据
            std::vector<Ort::Value> input_tensors;
            std::vector<int64_t> input_shape = {batch_num, cls_image_shape_[0], cls_image_shape_[1], cls_image_shape_[2]}; // 输入形状（NCHW）

            // 创建输入数据缓冲区
            size_t input_tensor_size = batch_num * cls_image_shape_[0] * cls_image_shape_[1] * cls_image_shape_[2];
            std::vector<float> input_data(input_tensor_size);

            size_t data_offset = 0;
            // 预处理每个图像
            for (int ino = beg_img_no; ino < end_img_no; ino++)
            {
                cv::Mat srcimg;
                img_list[ino].copyTo(srcimg);
                cv::Mat resize_img;

                // 调整图像大小
                pre_processor_.clsResizeImg(srcimg, resize_img, this->cls_image_shape_);
                resize_img.convertTo(resize_img, CV_32FC3, e); // 转换为浮点并归一化到[0,1]

                // 如果宽度不足，进行填充
                if (resize_img.cols < cls_image_shape_[2])
                {
                    cv::copyMakeBorder(resize_img, resize_img, 0, 0, 0,
                                       cls_image_shape_[2] - resize_img.cols,
                                       cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
                }

                // 应用均值和缩放（归一化）
                cv::Mat normalized_img;
                resize_img.convertTo(normalized_img, CV_32FC3, 1.0, -0.5); // 减去均值0.5
                normalized_img = normalized_img / 0.5;                     // 除以缩放0.5（即乘以2）

                // 转换为CHW格式（OpenCV默认为HWC，ONNX需要CHW）
                cv::Mat chw_img;
                std::vector<cv::Mat> split_channels(3);
                cv::split(normalized_img, split_channels); // 分离通道
                for (auto &channel : split_channels)
                {
                    channel = channel.reshape(1, 1); // 展平每个通道
                    chw_img.push_back(channel);
                }
                chw_img = chw_img.reshape(1, 1); // 合并为连续内存

                // 复制数据到输入缓冲区
                memcpy(input_data.data() + data_offset, chw_img.data,
                       cls_image_shape_[0] * cls_image_shape_[1] * cls_image_shape_[2] * sizeof(float));
                data_offset += cls_image_shape_[0] * cls_image_shape_[1] * cls_image_shape_[2];
            }

            // 创建输入Tensor
            auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                memory_info, input_data.data(), input_tensor_size,
                input_shape.data(), input_shape.size());

            input_tensors.push_back(std::move(input_tensor));

            // 运行推理
            auto output_tensors = session_->Run(
                Ort::RunOptions{nullptr},
                input_names_.data(),
                input_tensors.data(),
                input_tensors.size(),
                output_names_.data(),
                output_names_.size());

            // 处理输出结果
            float *output_data = output_tensors[0].GetTensorMutableData<float>();                 // 获取输出数据指针
            size_t output_size = output_tensors[0].GetTensorTypeAndShapeInfo().GetElementCount(); // 获取输出元素数量

            // 解析每个批次的输出
            for (size_t batch_idx = 0; batch_idx < batch_num; batch_idx++)
            {
                // 获取预测标签（取概率最大的索引）
                int label = int(
                    argmax(&output_data[batch_idx * 2],
                           &output_data[(batch_idx + 1) * 2]));
                // 获取最大概率值作为得分
                float score = float(*std::max_element(
                    &output_data[batch_idx * 2],
                    &output_data[(batch_idx + 1) * 2]));
                cls_labels[beg_img_no + batch_idx] = label;
                cls_scores[beg_img_no + batch_idx] = score;
                // std::cout << "Image " << beg_img_no + batch_idx << ": label=" << label
                //           << ", score=" << score << std::endl;
            }
        }

        // 将结果写回OCR预测结果
        for (int i = 0; i < cls_labels.size(); i++)
        {
            ocr_results[i].cls_label = cls_labels[i];
            ocr_results[i].cls_score = cls_scores[i];
        }
    }
}