"""PyQt5 界面逻辑：连接按钮与图像处理流水线。"""

import os
from typing import Optional

import cv2
from PyQt5 import QtCore, QtGui, QtWidgets

from image_processing import ImageProcessingPipeline
# from qt_material import apply_stylesheet


def numpy_to_qpixmap(img_bgr, target_label: QtWidgets.QLabel) -> QtGui.QPixmap:
	"""将 BGR numpy 图像转换为适配 QLabel 的 QPixmap。"""

	img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
	h, w, ch = img_rgb.shape
	bytes_per_line = ch * w
	qimage = QtGui.QImage(img_rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
	pixmap = QtGui.QPixmap.fromImage(qimage)
	return pixmap.scaled(target_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)


class MainWindow(QtWidgets.QDialog):
	"""连接 UI 控件与图像处理功能。"""

	def __init__(self, parent=None) -> None:
		super().__init__(parent)
		from my_ui import Ui_Dialog  # 延迟导入生成的 UI 类

		self.ui = Ui_Dialog()
		self.ui.setupUi(self)

		self.pipeline = ImageProcessingPipeline()
		self.predictor_path = "./image_processing_system/shape_predictor_68_face_landmarks.dat"

		self.face_path: Optional[str] = None
		self.scenery_path: Optional[str] = None
		self.beauty_img: Optional[object] = None
		self.blurred_bg: Optional[object] = None
		self.fused_img: Optional[object] = None
		self.marked_change_img: Optional[object] = None

		self._bind_signals()

	def _bind_signals(self) -> None:
		self.ui.select_face.clicked.connect(self.on_select_face)
		self.ui.select_scenery.clicked.connect(self.on_select_scenery)
		self.ui.beauty.clicked.connect(self.on_beauty)
		self.ui.background_blur.clicked.connect(self.on_background_blur)
		self.ui.add.clicked.connect(self.on_add)
		self.ui.mark1.clicked.connect(self.on_mark_change)
		self.ui.mark2.clicked.connect(self.on_mark_spots)

	def _warn(self, message: str) -> None:
		QtWidgets.QMessageBox.warning(self, "提示", message)

	def on_select_face(self) -> None:
		path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择人像图像", "", "Images (*.png *.jpg *.jpeg *.bmp)")
		if not path:
			return
		img = cv2.imread(path)
		if img is None:
			self._warn("人像图像读取失败")
			return
		self.face_path = path
		self.pipeline.face_img = img
		self.ui.face_label.setPixmap(numpy_to_qpixmap(img, self.ui.face_label))

	def on_select_scenery(self) -> None:
		path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择风景图像", "", "Images (*.png *.jpg *.jpeg *.bmp)")
		if not path:
			return
		img = cv2.imread(path)
		if img is None:
			self._warn("风景图像读取失败")
			return
		self.scenery_path = path
		self.pipeline.scenery_img = img
		self.ui.scenery_label.setPixmap(numpy_to_qpixmap(img, self.ui.scenery_label))

	def on_beauty(self) -> None:
		if self.pipeline.face_img is None:
			self._warn("请先选择人像图像。")
			return
		if not os.path.exists(self.predictor_path):
			self._warn(f"未找到人脸关键点模型文件: {self.predictor_path}")
			return
		try:
			self.pipeline.detect_face_and_landmarks(self.predictor_path)
			self.pipeline.build_skin_and_effect_mask()
			self.beauty_img = self.pipeline.run_ps()
		except Exception as exc:  # noqa: BLE001
			self._warn(f"除皱祛斑失败: {exc}")
			return
		self.ui.result_label.setPixmap(numpy_to_qpixmap(self.beauty_img, self.ui.result_label))
		self.fused_img = self.beauty_img.copy()
		self.marked_change_img = None

	def on_background_blur(self) -> None:
		if self.pipeline.face_img is None or self.pipeline.scenery_img is None:
			self._warn("请先选择人像与风景图像。")
			return
		scenery_resized = self.pipeline.resize_scenery_to_face()
		self.blurred_bg = self.pipeline.blur_background(scenery_resized, kernel_size=(21, 21))
		self.ui.scenery_label.setPixmap(numpy_to_qpixmap(self.blurred_bg, self.ui.scenery_label))

	def on_add(self) -> None:
		if self.beauty_img is None:
			self._warn("请先执行除皱祛斑。")
			return
		if self.blurred_bg is None:
			self._warn("请先执行背景虚化。")
			return
		try:
			_, soft_mask = self.pipeline.generate_mp_mask(self.beauty_img)
			self.fused_img = self.pipeline.fuse_portrait_and_bg(self.beauty_img, self.blurred_bg, soft_mask)
		except Exception as exc:  # noqa: BLE001
			self._warn(f"人像迁移失败: {exc}")
			return
		self.ui.result_label.setPixmap(numpy_to_qpixmap(self.fused_img, self.ui.result_label))
		self.marked_change_img = self.fused_img.copy()

	def on_mark_change(self) -> None:
		if self.fused_img is None or self.beauty_img is None:
			self._warn("请先完成人像迁移。")
			return
		try:
			rect, _ = self.pipeline.locate_max_change(self.beauty_img)
		except Exception as exc:  # noqa: BLE001
			self._warn(f"标注变化区域失败: {exc}")
			return
		img = self.fused_img.copy()
		if rect:
			x, y, w, h = rect
			cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 3)
		self.marked_change_img = img
		self.ui.result_label.setPixmap(numpy_to_qpixmap(img, self.ui.result_label))

	def on_mark_spots(self) -> None:
		if self.marked_change_img is None:
			self._warn("请先标注变化区域。")
			return
		try:
			contours, _ = self.pipeline.detect_spots(self.pipeline.face_img)
		except Exception as exc:  # noqa: BLE001
			self._warn(f"标注色斑失败: {exc}")
			return
		img = self.marked_change_img.copy()
		cv2.drawContours(img, contours, -1, (255, 0, 0), 1)
		self.ui.result_label.setPixmap(numpy_to_qpixmap(img, self.ui.result_label))
		self.marked_change_img = img


if __name__ == "__main__":
	import sys

	app = QtWidgets.QApplication(sys.argv)
	window = MainWindow()
	
	# apply_stylesheet(app, theme='dark_amber.xml')

	window.show()
	sys.exit(app.exec_())
