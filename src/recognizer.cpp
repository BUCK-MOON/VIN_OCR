#include <include/recognizer.hpp>
namespace OCR
{
    std::vector<std::string> Recognizer::ReadDict(const std::string &path)
    {
        std::ifstream in(path);
        std::string line;
        std::vector<std::string> m_vec;
        if (in)
        {
            while (getline(in, line))
            {
                m_vec.push_back(line);
            }
        }
        else
        {
            std::cout << "no such label file: " << path << ", exit the program..."
                      << std::endl;
            exit(1);
        }
        return m_vec;
    }
    Recognizer::Recognizer()
    {
        env_ = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "Classifier");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_ = std::make_unique<Ort::Session>(env_, "../model/rec/rec_model.onnx", session_options);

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

        // 读取标签文件
        this->label_list_ = ReadDict("../data/ppocr_keys_v1.txt");
        this->label_list_.insert(this->label_list_.begin(), "#"); // blank char for ctc
        this->label_list_.push_back(" ");
    }

    std::vector<int> Recognizer::argsort(const std::vector<float> &array)
    {
        const int array_len(array.size());
        std::vector<int> array_index(array_len, 0);
        for (int i = 0; i < array_len; ++i)
            array_index[i] = i;

        std::sort(
            array_index.begin(), array_index.end(),
            [&array](int pos1, int pos2)
            { return (array[pos1] < array[pos2]); });

        return array_index;
    }
    void Recognizer::run(std::vector<cv::Mat> img_list, std::vector<OCRResult> &ocr_results)
    {
        std::vector<std::string> rec_texts(img_list.size(), "");
        std::vector<float> rec_text_scores(img_list.size(), 0);
        int img_num = img_list.size();
        std::vector<float> width_list;
        for (int i = 0; i < img_num; i++)
        {
            width_list.push_back(float(img_list[i].cols) / img_list[i].rows);
        }
        std::vector<int> indices = argsort(width_list);
        for (int beg_img_no = 0; beg_img_no < img_num;
             beg_img_no += this->rec_batch_num_)
        {
            int end_img_no = std::min(img_num, beg_img_no + this->rec_batch_num_);
            int batch_num = end_img_no - beg_img_no;
            int imgH = this->rec_image_shape_[1];
            int imgW = this->rec_image_shape_[2];
            float max_wh_ratio = imgW * 1.0 / imgH;
            for (int ino = beg_img_no; ino < end_img_no; ino++)
            {
                int h = img_list[indices[ino]].rows;
                int w = img_list[indices[ino]].cols;
                float wh_ratio = w * 1.0 / h;
                max_wh_ratio = std::max(max_wh_ratio, wh_ratio);
            }

            int batch_width = imgW;
            std::vector<cv::Mat> norm_img_batch;
            for (int ino = beg_img_no; ino < end_img_no; ino++)
            {
                cv::Mat srcimg;
                img_list[indices[ino]].copyTo(srcimg);
                cv::Mat resize_img;
                // preprocess
                pre_processor_.recResizeImg(srcimg, resize_img, max_wh_ratio, this->rec_image_shape_);
                pre_processor_.normalizeImg(&resize_img, this->mean_, this->scale_,
                                            this->is_scale_);
                norm_img_batch.push_back(resize_img);
                batch_width = std::max(resize_img.cols, batch_width);
            }

            // 准备输入数据
            std::vector<float> input(batch_num * 3 * imgH * batch_width, 0.0f);
            pre_processor_.permuteImg(norm_img_batch, input.data());

            // 创建输入张量
            std::vector<int64_t> input_shape = {batch_num, 3, imgH, batch_width};
            Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(
                OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault);
            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                memory_info, input.data(), input.size(), input_shape.data(), input_shape.size());

            // 运行推理
            auto output_tensors = session_->Run(
                Ort::RunOptions{nullptr},
                input_names_.data(),
                &input_tensor,
                1,
                output_names_.data(),
                output_names_.size());

            // 获取输出数据
            float *out_data = output_tensors[0].GetTensorMutableData<float>();
            auto predict_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();

            // 处理输出结果
            for (int m = 0; m < predict_shape[0]; m++)
            {
                std::string str_res;
                int argmax_idx;
                int last_index = 0;
                float score = 0.f;
                int count = 0;
                float max_value = 0.0f;

                for (int n = 0; n < predict_shape[1]; n++)
                {
                    // 获取索引
                    argmax_idx = int(argmax(
                        &out_data[(m * predict_shape[1] + n) * predict_shape[2]],
                        &out_data[(m * predict_shape[1] + n + 1) * predict_shape[2]]));
                    // 获取分数
                    max_value = float(*std::max_element(
                        &out_data[(m * predict_shape[1] + n) * predict_shape[2]],
                        &out_data[(m * predict_shape[1] + n + 1) * predict_shape[2]]));

                    if (argmax_idx > 0 && (!(n > 0 && argmax_idx == last_index)))
                    {
                        score += max_value;
                        count += 1;
                        str_res += this->label_list_[argmax_idx];
                    }
                    last_index = argmax_idx;
                }
                score /= count;
                if (std::isnan(score))
                {
                    continue;
                }
                rec_texts[indices[beg_img_no + m]] = str_res;
                rec_text_scores[indices[beg_img_no + m]] = score;
            }
        }
        // 将识别结果写回OCR结果
        for (int i = 0; i < rec_texts.size(); i++)
        {
            ocr_results[i].text = rec_texts[i];
            ocr_results[i].score = rec_text_scores[i];
        }
    }

}
