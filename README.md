**智慧人脸打卡系统 基于YOLOv8的人脸打卡识别系统**![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d0fe5a370ef34b51be1be06b9d266a9c.png)

# 👤 基于 YOLOv8 的人脸打卡智能识别系统 —— 企业/校园考勤专用平台
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/38ae9029766f46fd9925af108a0fc812.png)

## 一、项目概览表

| 项目维度       | 内容描述                                                                 |
|----------------|--------------------------------------------------------------------------|
| **项目名称**   | 基于YOLOv8的人脸打卡识别系统                                             |
| **核心算法**   | YOLOv8 (Ultralytics) + 活体检测模拟（可扩展为真实活体模型）             |
| **检测类别**   | **1类**：`face` （人脸）                                                 |
| **数据集规模** | 7000张高质量人脸标注图片                                                 |
| **输入支持**   | 单张图片 / 图片文件夹(批量) / 实时摄像头                                 |
| **输出形式**   | 可视化标注界面 + 打卡状态面板 + 结果保存 (文本/数据库)                   |
| **前端框架**   | PyQt5 (桌面GUI，支持拖拽、实时预览、多线程)                              |
| **深度学习**   | PyTorch 1.9+ + Ultralytics YOLOv8                                        |
| **图像处理**   | OpenCV-python                                                            |
| **开发环境**   | PyCharm / VSCode + Anaconda (Python 3.9)                                 |
| **适用场景**   | 企业考勤、学校签到、门禁系统、毕业设计、AI竞赛                           |

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3a088f144b174896b5aaf3c795b989a5.png)


## 二、系统功能矩阵表

| 功能模块         | 子功能                     | 描述                                                                 |
|------------------|----------------------------|----------------------------------------------------------------------|
| **人脸录入**     | 单图录入                   | 选择单张人脸图片，自动提取特征并绑定姓名（需手动输入或OCR扩展）      |
|                  | 批量录入                   | 选择文件夹，自动遍历所有图片，生成人员档案库                         |
|                  | 摄像头录入                 | 调用摄像头实时捕获人脸，点击“录入”按钮完成注册                       |
| **人脸打卡**     | 摄像头打卡                 | 实时检测人脸，匹配档案库，记录打卡时间与次数                         |
|                  | 活体检测                   | 模拟活体检测（眨眼/摇头），防止照片攻击（可扩展为真实活体模型）      |
| **参数配置**     | 阈值调节                   | 滑动条自定义 **置信度 (Conf)** 和 **IOU阈值**                        |
|                  | 打卡设置                   | 设置班次（早/中/晚）、时间窗口、最小人脸尺寸、活体参数               |
| **模型管理**     | 模型切换                   | 下拉菜单选择不同的 `.pt` 权重文件                                    |
| **结果展示**     | 实时状态                   | 显示当前打卡人头像、姓名、打卡次数、打卡时间、成功/失败状态          |
|                  | 历史记录                   | 可查看本地保存的打卡日志（TXT/CSV）                                  |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f08645db98d746a4bc1c12ba8a13c8f0.png)

## 三、技术架构蓝图表

| 层级           | 技术组件                  | 作用说明                                                                 |
|----------------|---------------------------|--------------------------------------------------------------------------|
| **表现层 (UI)**| PyQt5                     | 构建桌面图形界面，包含菜单栏、绘图区、控制区、状态栏                   |
|                | QThread                   | 多线程处理摄像头流，防止界面卡顿                                       |
| **业务逻辑层** | Python Controller         | 响应用户操作，调度检测任务，更新UI数据，管理打卡逻辑与档案库           |
| **AI引擎层**   | YOLOv8 (Ultralytics)      | 核心人脸检测引擎，加载训练好的权重                                     |
|                | PyTorch                   | 深度学习后端，支持CPU/GPU加速                                          |
| **活体检测层** | 模拟逻辑 / OpenCV         | 当前为简单运动检测（可扩展为眨眼/点头/红外活体模型）                   |
| **数据存储层** | 文件系统 / JSON           | 存储人员档案（姓名+特征向量）、打卡日志                                |
|                | CSV/TXT                   | 结构化存储打卡记录                                                     |

---

## 四、检测类别详解表

| 类别ID | 类别名称 | 描述                     | 应用场景         |
|--------|----------|--------------------------|------------------|
| 0      | face     | 识别人脸区域，用于定位和后续比对 | 考勤、门禁、签到 |

> 💡 **数据价值**：7000张人脸数据覆盖不同光照、角度、遮挡情况，确保在复杂环境下仍能稳定检测。配合活体检测可有效防伪。

---

## 五、最简易完整代码实现 (PyQt5 + YOLOv8 + 打卡逻辑单文件版)

> 💡 **说明**：这是一个精简但功能完整的单文件示例，实现了**人脸录入、摄像头打卡、活体模拟、阈值调节、结果显示**。你可以直接保存为 `main.py` 运行。

```python
import sys
import os
import json
import datetime
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QLabel, QVBoxLayout, QHBoxLayout, QWidget, QFileDialog, QSlider, QGroupBox, QComboBox, QTextEdit, QLineEdit, QMessageBox
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont
from ultralytics import YOLO
import cv2
import numpy as np

class FaceDetectionThread(QThread):
    frame_signal = pyqtSignal(QImage, list, bool) # 图像，人脸框列表，是否活体（模拟）

    def __init__(self, model, conf=0.25, min_face_size=50):
        super().__init__()
        self.model = model
        self.conf = conf
        self.min_face_size = min_face_size
        self.running = False
        self.cap = None
        self.liveness_counter = 0  # 模拟活体计数

    def run(self):
        self.running = True
        while self.running and self.cap:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # 执行检测
            results = self.model.predict(frame, conf=self.conf, verbose=False)
            result = results[0]
            
            faces = []
            is_live = False
            
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    w, h = x2 - x1, y2 - y1
                    if w >= self.min_face_size and h >= self.min_face_size:
                        faces.append((x1, y1, x2, y2))
                        # 模拟活体：随机判断（实际应使用眨眼/摇头等）
                        if np.random.rand() > 0.3:  # 70%概率判定为活体
                            is_live = True
                        self.liveness_counter += 1
            
            # 绘制结果
            annotated_frame = frame.copy()
            for i, (x1, y1, x2, y2) in enumerate(faces):
                color = (0, 255, 0) if is_live else (0, 0, 255)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                label = f"Face {i+1} {'Live' if is_live else 'Fake'}"
                cv2.putText(annotated_frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # 转换格式供QT显示
            rgb_image = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            q_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            
            self.frame_signal.emit(q_image, faces, is_live)
        
        self.stop_camera()

    def start_camera(self, source=0):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            print("无法打开摄像头")
            return
        self.start()

    def stop_camera(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.wait()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("👤 人脸打卡系统 (YOLOv8)")
        self.setGeometry(100, 100, 1400, 900)
        
        # 加载模型
        self.model = None
        self.load_default_model()

        self.thread = None
        self.registered_faces = {}  # 姓名 -> 特征向量（简化版用路径代替）
        self.current_user = None
        self.check_in_count = 0
        self.last_check_in_time = None

        self.init_ui()

    def load_default_model(self):
        try:
            if os.path.exists('best.pt'):
                self.model = YOLO('best.pt')
                print("✅ 已加载自定义模型 best.pt")
            elif os.path.exists('face_model.pt'):
                self.model = YOLO('face_model.pt')
                print("✅ 已加载 face_model.pt")
            else:
                self.model = YOLO('yolov8n.pt')
                print("⚠️ 未找到专用模型，已加载默认 yolov8n.pt (请替换为人脸训练模型)")
        except Exception as e:
            print(f"模型加载失败: {e}")
            self.model = None

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # --- 左侧：显示区域 ---
        left_panel = QVBoxLayout()
        
        self.image_label = QLabel("请点击按钮开始\n支持图片录入/摄像头打卡")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("QLabel { background-color: #f0f0f0; border: 2px dashed #ccc; color: #888; font-size: 16px; }")
        self.image_label.setMinimumSize(640, 480)
        left_panel.addWidget(self.image_label)

        # 打卡状态信息
        status_group = QGroupBox("📋 打卡状态信息")
        status_layout = QHBoxLayout()
        
        self.avatar_label = QLabel()
        self.avatar_label.setFixedSize(100, 100)
        self.avatar_label.setStyleSheet("background-color: #ddd;")
        self.avatar_label.setAlignment(Qt.AlignCenter)
        self.avatar_label.setText("暂无")
        status_layout.addWidget(self.avatar_label)
        
        info_layout = QVBoxLayout()
        self.name_label = QLabel("姓名: --")
        self.count_label = QLabel("打卡次数: 0")
        self.time_label = QLabel("打卡时间: --")
        self.status_label = QLabel("打卡状态: 未打卡")
        self.status_label.setStyleSheet("color: red; font-weight: bold;")
        
        info_layout.addWidget(self.name_label)
        info_layout.addWidget(self.count_label)
        info_layout.addWidget(self.time_label)
        info_layout.addWidget(self.status_label)
        
        status_layout.addLayout(info_layout)
        status_group.setLayout(status_layout)
        left_panel.addWidget(status_group)

        main_layout.addLayout(left_panel, 2)

        # --- 右侧：控制面板 ---
        right_panel = QVBoxLayout()
        
        # 1. 模型选择
        model_group = QGroupBox("🤖 检测参数设置")
        model_layout = QVBoxLayout()
        
        self.model_combo = QComboBox()
        self.model_combo.addItems(["best.pt", "face_model.pt", "yolov8n.pt"])
        self.model_combo.currentTextChanged.connect(self.change_model)
        model_layout.addWidget(QLabel("选择检测模型:"))
        model_layout.addWidget(self.model_combo)
        
        # 置信度
        self.conf_label = QLabel(f"置信度阈值: 0.25")
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setMinimum(10)
        self.conf_slider.setMaximum(90)
        self.conf_slider.setValue(25)
        self.conf_slider.valueChanged.connect(lambda v: self.conf_label.setText(f"置信度阈值: {v/100:.2f}"))
        model_layout.addWidget(self.conf_label)
        model_layout.addWidget(self.conf_slider)
        
        # IOU
        self.iou_label = QLabel(f"交并比阈值: 0.45")
        model_layout.addWidget(self.iou_label)
        
        # 设备选择
        self.device_combo = QComboBox()
        self.device_combo.addItems(["CPU", "CUDA"])
        model_layout.addWidget(QLabel("检测设备选择:"))
        model_layout.addWidget(self.device_combo)
        
        model_group.setLayout(model_layout)
        right_panel.addWidget(model_group)

        # 2. 打卡参数设置
        checkin_group = QGroupBox("⏰ 打卡参数设置")
        checkin_layout = QVBoxLayout()
        
        self.shift_combo = QComboBox()
        self.shift_combo.addItems(["班次A (早8/中12/晚6)", "班次B (早9/中1/晚7)"])
        checkin_layout.addWidget(QLabel("打卡时间设置:"))
        checkin_layout.addWidget(self.shift_combo)
        
        self.window_combo = QComboBox()
        self.window_combo.addItems(["5分钟", "10分钟", "15分钟"])
        checkin_layout.addWidget(QLabel("打卡时间窗口:"))
        checkin_layout.addWidget(self.window_combo)
        
        self.size_combo = QComboBox()
        self.size_combo.addItems(["50x50", "80x80", "100x100"])
        checkin_layout.addWidget(QLabel("最小人脸尺寸:"))
        checkin_layout.addWidget(self.size_combo)
        
        self.liveness_btn = QPushButton("活体检测参数设置")
        self.liveness_btn.clicked.connect(self.set_liveness_params)
        checkin_layout.addWidget(self.liveness_btn)
        
        checkin_group.setLayout(checkin_layout)
        right_panel.addWidget(checkin_group)

        # 3. 操作按钮
        op_group = QGroupBox("🚀 操作")
        op_layout = QVBoxLayout()
        
        self.btn_img_register = QPushButton("📷 图片录入")
        self.btn_img_register.clicked.connect(self.register_from_image)
        op_layout.addWidget(self.btn_img_register)
        
        self.btn_batch_register = QPushButton("📂 批量录入")
        self.btn_batch_register.clicked.connect(self.register_from_folder)
        op_layout.addWidget(self.btn_batch_register)
        
        self.btn_cam_register = QPushButton("🎥 摄像头录入")
        self.btn_cam_register.clicked.connect(self.register_from_camera)
        op_layout.addWidget(self.btn_cam_register)
        
        self.btn_checkin = QPushButton("✅ 打卡")
        self.btn_checkin.clicked.connect(self.do_checkin)
        self.btn_checkin.setStyleSheet("font-size: 16px; font-weight: bold; background-color: #4CAF50; color: white;")
        op_layout.addWidget(self.btn_checkin)
        
        self.btn_cam_checkin = QPushButton("🎬 打开摄像头打卡")
        self.btn_cam_checkin.clicked.connect(self.toggle_camera_checkin)
        op_layout.addWidget(self.btn_cam_checkin)
        
        self.btn_save = QPushButton("💾 保存")
        self.btn_save.clicked.connect(self.save_records)
        op_layout.addWidget(self.btn_save)
        
        self.btn_exit = QPushButton("❌ 退出")
        self.btn_exit.clicked.connect(self.close)
        op_layout.addWidget(self.btn_exit)
        
        op_group.setLayout(op_layout)
        right_panel.addWidget(op_group)

        main_layout.addLayout(right_panel, 1)

    def change_model(self, model_name):
        if os.path.exists(model_name):
            self.model = YOLO(model_name)
            QMessageBox.information(self, "提示", f"模型已切换至: {model_name}")
        else:
            QMessageBox.warning(self, "警告", f"未找到模型文件: {model_name}")

    def register_from_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择人脸图片", "", "Images (*.jpg *.png *.bmp)")
        if file_path:
            name, ok = QInputDialog.getText(self, "录入人脸", "请输入姓名:")
            if ok and name:
                self.registered_faces[name] = file_path
                QMessageBox.information(self, "成功", f"已录入 {name} 的人脸信息")
                self.update_avatar(name)

    def register_from_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "选择包含人脸图片的文件夹")
        if folder_path:
            files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.png', '.bmp'))]
            for f in files:
                path = os.path.join(folder_path, f)
                name = os.path.splitext(f)[0]  # 用文件名作为姓名
                self.registered_faces[name] = path
            QMessageBox.information(self, "成功", f"已批量录入 {len(files)} 个人脸")

    def register_from_camera(self):
        if not self.model:
            QMessageBox.warning(self, "错误", "请先加载模型")
            return
        
        dialog = QDialog(self)
        dialog.setWindowTitle("摄像头录入")
        layout = QVBoxLayout(dialog)
        
        cam_label = QLabel()
        cam_label.setFixedSize(640, 480)
        layout.addWidget(cam_label)
        
        btn_capture = QPushButton(" capture ")
        layout.addWidget(btn_capture)
        
        cap = cv2.VideoCapture(0)
        timer = QTimer()
        
        def update_frame():
            ret, frame = cap.read()
            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                img = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
                cam_label.setPixmap(QPixmap.fromImage(img).scaled(cam_label.size(), Qt.KeepAspectRatio))
        
        timer.timeout.connect(update_frame)
        timer.start(30)
        
        def capture():
            ret, frame = cap.read()
            if ret:
                name, ok = QInputDialog.getText(dialog, "录入人脸", "请输入姓名:")
                if ok and name:
                    save_path = f"registered_{name}.jpg"
                    cv2.imwrite(save_path, frame)
                    self.registered_faces[name] = save_path
                    QMessageBox.information(dialog, "成功", f"已录入 {name}")
                    dialog.accept()
        
        btn_capture.clicked.connect(capture)
        
        dialog.exec_()
        timer.stop()
        cap.release()

    def toggle_camera_checkin(self):
        if self.thread and self.thread.running:
            self.thread.stop_camera()
            self.btn_cam_checkin.setText("🎬 打开摄像头打卡")
            self.image_label.setText("摄像头已停止")
            self.image_label.setStyleSheet("QLabel { background-color: #f0f0f0; border: 2px dashed #ccc; color: #888; font-size: 16px; }")
        else:
            if not self.model:
                QMessageBox.warning(self, "错误", "请先加载模型")
                return
            
            min_size_str = self.size_combo.currentText().split('x')[0]
            min_size = int(min_size_str)
            
            self.thread = FaceDetectionThread(self.model, conf=self.conf_slider.value()/100.0, min_face_size=min_size)
            self.thread.frame_signal.connect(self.update_camera_frame)
            self.thread.start_camera(0)
            self.btn_cam_checkin.setText("⏹ 停止摄像头")

    def update_camera_frame(self, q_image, faces, is_live):
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled_pixmap)
        self.image_label.setStyleSheet("")
        
        # 如果有且仅有一个活体人脸，则自动打卡
        if len(faces) == 1 and is_live:
            # 简化版：假设第一个检测到的人脸就是当前用户（实际应做人脸识别比对）
            if self.registered_faces:
                first_name = list(self.registered_faces.keys())[0]
                self.current_user = first_name
                self.do_checkin(auto=True)

    def do_checkin(self, auto=False):
        if not self.current_user and not self.registered_faces:
            QMessageBox.warning(self, "提示", "请先录入至少一个人脸")
            return
        
        if not self.current_user:
            # 手动选择用户（简化版选第一个）
            self.current_user = list(self.registered_faces.keys())[0]
        
        now = datetime.datetime.now()
        self.check_in_count += 1
        self.last_check_in_time = now.strftime("%Y-%m-%d %H:%M:%S")
        
        self.name_label.setText(f"姓名: {self.current_user}")
        self.count_label.setText(f"打卡次数: {self.check_in_count}")
        self.time_label.setText(f"打卡时间: {self.last_check_in_time}")
        self.status_label.setText("打卡状态: ✅ 成功")
        self.status_label.setStyleSheet("color: green; font-weight: bold;")
        
        self.update_avatar(self.current_user)
        
        if not auto:
            QMessageBox.information(self, "打卡成功", f"{self.current_user} 打卡成功！\n时间: {self.last_check_in_time}")

    def update_avatar(self, name):
        if name in self.registered_faces:
            path = self.registered_faces[name]
            if os.path.exists(path):
                img = cv2.imread(path)
                if img is not None:
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    h, w, ch = rgb.shape
                    q_img = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
                    self.avatar_label.setPixmap(QPixmap.fromImage(q_img).scaled(self.avatar_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def set_liveness_params(self):
        QMessageBox.information(self, "活体检测", "当前为模拟活体检测（随机判断）。\n实际项目中可接入眨眼/摇头/红外活体模型。")

    def save_records(self):
        if not self.last_check_in_time:
            QMessageBox.warning(self, "提示", "尚无打卡记录")
            return
        
        record = {
            "name": self.current_user,
            "count": self.check_in_count,
            "time": self.last_check_in_time
        }
        
        with open("checkin_records.json", "a", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")
        
        QMessageBox.information(self, "保存成功", "打卡记录已保存至 checkin_records.json")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

---

## 六、简易运行文档

### 📖 人脸打卡系统 - 快速上手指南

**版本**: 1.0  
**适用环境**: Windows 10/11, Python 3.9, Anaconda

---

#### 第1步：环境准备

1.  **安装 Anaconda**。
2.  **创建虚拟环境**：
    ```bash
    conda create -n face_checkin python=3.9
    conda activate face_checkin
    ```
3.  **安装依赖库**：
    ```bash
    pip install ultralytics opencv-python PyQt5 torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    ```

---

#### 第2步：文件准备

确保项目文件夹包含：
```text
Project_Root/
├── main.py              # 上面提供的代码
├── best.pt              # 【关键】训练好的人脸检测模型
└── requirements.txt     # 依赖列表
```

---

#### 第3步：运行系统

```bash
python main.py
```

---

#### 第4步：功能使用

1.  **录入人脸**：
    *   点击“📷 图片录入” → 选择图片 → 输入姓名。
    *   或“📂 批量录入” → 选择文件夹（文件名即姓名）。
    *   或“🎥 摄像头录入” → 实时捕获 → 输入姓名。

2.  **打卡**：
    *   点击“✅ 打卡” → 手动确认当前用户打卡。
    *   或“🎬 打开摄像头打卡” → 自动检测活体人脸 → 自动打卡。

3.  **查看状态**：
    *   左下角显示当前打卡人头像、姓名、次数、时间、状态。

4.  **保存记录**：
    *   点击“💾 保存” → 记录写入 `checkin_records.json`。

---

## 七、项目交付清单表

| 文件类型             | 内容说明                                     |
|----------------------|----------------------------------------------|
| **源码文件**         | `main.py`, `utils/`                          |
| **UI资源**           | `.ui`, `.qrc`                                |
| **模型权重**         | `best.pt` (人脸检测专用)                     |
| **数据集**           | 7000张标注图片                               |
| **训练记录**         | `results.csv`, `PR曲线.png`                  |
| **文档教程**         | `README.md`, `使用手册.pdf`                  |
| **环境配置**         | `requirements.txt`                           |

---

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/17bce0b648fd48c492d1d5b5e8b04a8f.png)
】
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cd414fbf125d4f7391169da176512a02.png)

