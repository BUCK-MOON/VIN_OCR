#include <include/ocr_processor.hpp>

namespace OCR
{
    OCRProcessor::OCRProcessor()
    {
        this->detector_ = new Detector();
        this->classifier_ = new Classifier();
        this->recognizer_ = new Recognizer();
    }
    cv::Mat OCRProcessor::getRotateCropImage(const cv::Mat &srcimage,
                                             std::vector<std::vector<int>> box)
    {
        cv::Mat image;
        srcimage.copyTo(image);                     // 创建原始图像的副本
        std::vector<std::vector<int>> points = box; // 复制文本框点坐标
        // 提取所有点的x和y坐标
        int x_collect[4] = {box[0][0], box[1][0], box[2][0], box[3][0]};
        int y_collect[4] = {box[0][1], box[1][1], box[2][1], box[3][1]};
        // 计算文本框的外接矩形边界
        int left = int(*std::min_element(x_collect, x_collect + 4));
        int right = int(*std::max_element(x_collect, x_collect + 4));
        int top = int(*std::min_element(y_collect, y_collect + 4));
        int bottom = int(*std::max_element(y_collect, y_collect + 4));

        cv::Mat img_crop;
        // 裁剪出文本框的外接矩形区域
        image(cv::Rect(left, top, right - left, bottom - top)).copyTo(img_crop);

        // 将文本框坐标转换为相对于裁剪后图像的坐标
        for (int i = 0; i < points.size(); i++)
        {
            points[i][0] -= left;
            points[i][1] -= top;
        }
        // 计算文本框的宽度和高度（基于点之间的距离）
        int img_crop_width = int(sqrt(pow(points[0][0] - points[1][0], 2) +
                                      pow(points[0][1] - points[1][1], 2)));
        int img_crop_height = int(sqrt(pow(points[0][0] - points[3][0], 2) +
                                       pow(points[0][1] - points[3][1], 2)));
        // 定义目标透视变换的标准矩形点（左上、右上、右下、左下）
        cv::Point2f pts_std[4];
        pts_std[0] = cv::Point2f(0., 0.);
        pts_std[1] = cv::Point2f(img_crop_width, 0.);
        pts_std[2] = cv::Point2f(img_crop_width, img_crop_height);
        pts_std[3] = cv::Point2f(0.f, img_crop_height);
        // 将文本框点转换为OpenCV的Point2f格式
        cv::Point2f pointsf[4];
        pointsf[0] = cv::Point2f(points[0][0], points[0][1]);
        pointsf[1] = cv::Point2f(points[1][0], points[1][1]);
        pointsf[2] = cv::Point2f(points[2][0], points[2][1]);
        pointsf[3] = cv::Point2f(points[3][0], points[3][1]);
        // 计算透视变换矩阵
        cv::Mat M = cv::getPerspectiveTransform(pointsf, pts_std);
        // 应用透视变换，将倾斜的文本框校正为矩形
        cv::Mat dst_img;
        cv::warpPerspective(img_crop, dst_img, M,
                            cv::Size(img_crop_width, img_crop_height),
                            cv::BORDER_REPLICATE);
        // 处理特殊情况：如果图像高度远大于宽度，则进行旋转（可能是竖直文本）
        if (float(dst_img.rows) >= float(dst_img.cols) * 1.5)
        {
            cv::Mat srcCopy = cv::Mat(dst_img.rows, dst_img.cols, dst_img.depth());
            cv::transpose(dst_img, srcCopy); // 转置图像（相当于旋转90度）
            cv::flip(srcCopy, srcCopy, 0);   // 垂直翻转（相当于顺时针旋转90度）
            return srcCopy;
        }
        else
        {
            return dst_img; // 返回校正后的图像
        }
    }
    std::vector<OCRResult> OCRProcessor::ocr(cv::Mat &img)
    {
        std::vector<OCRResult> ocr_result;
        detector_->run(img, ocr_result);
        // std::cout << "1" << std::endl;
        std::vector<cv::Mat> img_list;
        for (int j = 0; j < ocr_result.size(); j++)
        {
            cv::Mat crop_img;
            // 使用Utility工具获取旋转裁剪后的图像
            crop_img = getRotateCropImage(img, ocr_result[j].box);
            img_list.push_back(crop_img);
        }
        // 步骤3：文本方向分类（如果分类器存在）
        if (this->classifier_ != nullptr)
        {
            // 运行分类器判断文本方向（0度/180度）
            this->classifier_->run(img_list, ocr_result);
            for (int i = 0; i < img_list.size(); i++)
            {
                // 如果分类结果为180度且置信度超过阈值，则旋转图像校正方向
                if (ocr_result[i].cls_label % 2 == 1 &&
                    ocr_result[i].cls_score > classifier_->cls_thresh_)
                {
                    cv::rotate(img_list[i], img_list[i], 1); // 1表示旋转90度（实际需确认旋转参数含义）
                }
            }
        }
        //进行文字识别
        this->recognizer_->run(img_list, ocr_result);

        return ocr_result;
    }
    OCRProcessor::~OCRProcessor()
    {
        if (this->detector_ != nullptr)
        {
            delete this->detector_;
        }
        if (this->classifier_ != nullptr)
        {
            delete this->classifier_;
        }
        if (this->recognizer_ != nullptr)
        {
            delete this->recognizer_;
        }
    }

}