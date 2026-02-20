# 数字图像处理课程实验

本仓库包含数字图像处理课程的三个实验，涵盖色彩空间转换、直方图处理、图像滤波降噪，以及综合系统开发。

---

## 目录结构

```
├── exp1/                       # 实验一：色彩空间转换与直方图处理
├── exp2/                       # 实验二：图像加噪与滤波
├── exp_final/                  # 实验三（大作业）：人像美颜与背景虚化迁移系统
│   └── data/                   # 实验输入图像
│   └── output/                 # 实验输出图像
└── image_processing_system/    # 实验三配套 PyQt5 图形界面系统
```

---

## 实验一：色彩空间转换与直方图处理

**目录**：[`exp1/`](exp1/)  
**代码**：[`exp1/exp1_code.ipynb`](exp1/exp1_code.ipynb)

**主要内容**：

- 读入彩色图像，转换为 HSV 色彩空间并调整亮度
- 将彩色图像转为灰度图并绘制直方图
- 使用直方图均衡化（HE）、自适应直方图均衡化（AHE）、CLAHE、MinMax 归一化等方法提升图像质量，并进行效果对比

**结果展示**：

| HSV 亮度增强 | 灰度图 |
|:-----------:|:------:|
| ![HSV 增强](exp1/output-HSV.png) | ![灰度图](exp1/output-gray.png) |

| 直方图均衡化方法对比 |
|:-------------------:|
| ![方法对比](exp1/output-cmp.png) |

---

## 实验二：图像加噪与滤波

**目录**：[`exp2/`](exp2/)  
**代码**：[`exp2/exp2_code.ipynb`](exp2/exp2_code.ipynb)

**主要内容**：

- 向图像中添加椒盐噪声与斑点噪声
- 输出噪声区域二值图（背景黑色，噪声区域白色）
- 使用均值滤波、中值滤波、高斯滤波三种方法分别对含噪图像进行降噪，并比较效果

**结果展示**：

| 添加噪声 | 噪声二值图 |
|:--------:|:---------:|
| ![添加噪声](exp2/output-添加噪声.png) | ![噪声二值图](exp2/output-噪声二值图像.png) |

| 椒盐噪声降噪结果 | 高斯噪声降噪结果 |
|:--------------:|:--------------:|
| ![椒盐降噪](exp2/output-椒盐噪声降噪.png) | ![高斯降噪](exp2/output-高斯噪声降噪.png) |

---

## 实验三（大作业）：人像美颜与背景虚化迁移系统

**目录**：[`exp_final/`](exp_final/)  &  [`image_processing_system/`](image_processing_system/)  
**实验代码**：[`exp_final/exp_code.ipynb`](exp_final/exp_code.ipynb)  
**图像处理系统**：[`image_processing_system/ui_main.py`](image_processing_system/ui_main.py)

**主要内容**：

- 人像美颜：对比双边滤波与 PS 磨皮算法去除面部皱纹与色斑，选取最优方案
- 背景虚化：对风景图片进行高斯模糊处理
- 人像分割：使用 GrabCut / MediaPipe 对人像进行前景分割，生成蒙版
- 图像合成：将美颜后人像与虚化背景合成，完成人像迁移
- 后处理：自动检测并用红色矩形框标注变化最大的面部区域，标注色斑位置
- 交互系统：基于 PyQt5 开发，支持图像选择、处理与结果展示

**系统界面与结果**：

| 系统 UI 界面展示 |
|:---------------:|
| ![结果展示](exp_final/Show.png) |

| 人像与风景输入 | 背景虚化效果 | 最终人像迁移结果 |
|:------------:|:----------:|:--------------:|
| ![输入图像](exp_final/output/output-人脸图像与风景图像.png) | ![背景虚化](exp_final/output/output-背景虚化.png) | ![迁移结果](exp_final/output/output-人像迁移结果.png) |

---

## 环境配置

| 依赖 | 版本 |
|------|------|
| Python | 3.x |
| OpenCV | ≥ 4.x |
| NumPy | ≥ 1.x |
| Matplotlib | ≥ 3.x |
| PyQt5 | ≥ 5.x |
| MediaPipe | ≥ 0.9 |
| dlib | ≥ 19.x |

推荐使用 conda 管理环境

---

## 运行方式

- **实验一 / 实验二 / 实验三 实验代码**：使用 Jupyter Notebook 打开对应 `.ipynb` 文件，逐单元格运行即可。
- **实验三 交互系统**：

```bash
cd image_processing_system
python ui_main.py
```

---

## 参考资料

- [OpenCV 官方文档](https://docs.opencv.org/)
- [MediaPipe 官方文档](https://mediapipe.dev/)
- [PyQt5 文档](https://www.riverbankcomputing.com/software/pyqt/)
- Gonzalez R C, Woods R E. *Digital Image Processing* (4th ed.)
