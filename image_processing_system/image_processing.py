"""
图像处理核心功能实现

本模块实验流程拆解为可复用的类与函数，涵盖预处理、肤色/人脸区域检测、
磨皮滤波、分割与融合，以及变化/色斑标注等步骤，便于后续在PyQt5界面中直接调用。
"""

from typing import Dict, Optional, Tuples
import cv2
import dlib
import mediapipe as mp
import numpy as np
from PIL import Image
from rembg import new_session, remove
from skimage.metrics import structural_similarity as ssim


def expand_rect(
	rect: dlib.rectangle,
	image_shape: Tuples[int, int, int],
	scale_bottom: float = 0.01,
	scale_left: float = 0.15,
	scale_right: float = 0.1,
) -> dlib.rectangle:
	"""
	扩展人脸矩形框，默认向上扩展以覆盖额头。

	Args:
		rect: dlib 检测到的人脸矩形框。
		image_shape: 图像形状 (H, W, C)。
		scale_bottom: 底部扩展比例。
		scale_left: 左侧扩展比例。
		scale_right: 右侧扩展比例。

	Returns:
		扩展后的 dlib 矩形框。
	"""

	h, w = image_shape[:2]
	l, t, r, b = rect.left(), rect.top(), rect.right(), rect.bottom()
	width = r - l
	height = b - t

	new_l = max(0, int(l - width * scale_left))
	new_t = 0
	new_r = min(w, int(r + width * scale_right))
	new_b = min(h, int(b + height * scale_bottom))

	return dlib.rectangle(new_l, new_t, new_r, new_b)


def build_feature_mask(face_landmarks: dlib.full_object_detection, image_shape: Tuples[int, int, int]) -> np.ndarray:
	"""生成五官保护罩 Mask（保护罩不包含鼻子）。"""

	feature_mask = np.zeros(image_shape[:2], dtype=np.uint8)
	protected_features_indices = [
		range(17, 22),  # 左眉
		range(22, 27),  # 右眉
		range(36, 42),  # 左眼
		range(42, 48),  # 右眼
		range(48, 60),  # 嘴巴
	]

	for indices in protected_features_indices:
		current_points = []
		for i in indices:
			pt = face_landmarks.part(i)
			current_points.append((pt.x, pt.y))
		points_array = np.array(current_points, dtype=np.int32)
		cv2.fillConvexPoly(feature_mask, points_array, 255)

	morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
	feature_mask_dilated = cv2.dilate(feature_mask, morph_kernel, iterations=1)
	return feature_mask_dilated


def detect_skin_mask_ycrcb(face_img: np.ndarray, face_rect_expanded: dlib.rectangle) -> np.ndarray:
	"""在扩展的人脸 ROI 内进行 YCrCb 肤色检测，返回全图尺寸的掩膜。"""

	skin_mask_full = np.zeros(face_img.shape[:2], dtype=np.uint8)
	x1, y1, x2, y2 = (
		face_rect_expanded.left(),
		face_rect_expanded.top(),
		face_rect_expanded.right(),
		face_rect_expanded.bottom(),
	)

	face_roi = face_img[y1:y2, x1:x2]
	face_roi_blurred = cv2.GaussianBlur(face_roi, (5, 5), 0)
	face_roi_ycrcb = cv2.cvtColor(face_roi_blurred, cv2.COLOR_BGR2YCrCb)

	lower_skin = np.array([10, 146, 70], dtype=np.uint8)
	upper_skin = np.array([200, 173, 119], dtype=np.uint8)

	roi_skin_mask = cv2.inRange(face_roi_ycrcb, lower_skin, upper_skin)
	kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
	roi_skin_mask = cv2.morphologyEx(roi_skin_mask, cv2.MORPH_CLOSE, kernel)

	skin_mask_full[y1:y2, x1:x2] = roi_skin_mask
	return skin_mask_full


def bilateral_filter(img_raw: np.ndarray, mask_skin: np.ndarray, d: int = 30, sigmaColor: int = 80, sigmaSpace: int = 80) -> np.ndarray:
	"""双边滤波磨皮并按皮肤掩膜融合。"""

	img_bilateral = cv2.bilateralFilter(img_raw, d, sigmaColor, sigmaSpace)
	mask_3ch = cv2.merge([mask_skin, mask_skin, mask_skin]) / 255.0
	img_raw_float = img_raw.astype(np.float32)
	img_bilateral_float = img_bilateral.astype(np.float32)
	img_fused_float = img_bilateral_float * mask_3ch + img_raw_float * (1.0 - mask_3ch)
	return img_fused_float.astype(np.uint8)


def non_local_means_filter(
	img_raw: np.ndarray,
	mask_skin: np.ndarray,
	h: float = 15,
	templateWindowSize: int = 7,
	searchWindowSize: int = 21,
) -> np.ndarray:
	"""非局部均值滤波磨皮并融合。"""

	hColor = h
	img_nlm = cv2.fastNlMeansDenoisingColored(img_raw, None, h, hColor, templateWindowSize, searchWindowSize)
	mask_3ch = cv2.merge([mask_skin, mask_skin, mask_skin]) / 255.0
	img_raw_float = img_raw.astype(np.float32)
	img_nlm_float = img_nlm.astype(np.float32)
	img_fused_float = img_nlm_float * mask_3ch + img_raw_float * (1.0 - mask_3ch)
	return img_fused_float.astype(np.uint8)


def ps_dermabrasion_filter(
	img_raw: np.ndarray,
	mask_skin: np.ndarray,
	opacity: int = 50,
	d: int = 30,
	sigmaColor: int = 80,
	sigmaSpace: int = 80,
) -> np.ndarray:
	"""模拟 PS 磨皮：高反差保留+线性光混合，并用掩膜限制到皮肤区域。"""

	img_float = img_raw.astype(np.float32)
	img_bilateral = cv2.bilateralFilter(img_raw, d, sigmaColor, sigmaSpace).astype(np.float32)
	img_highpass = img_bilateral - img_float + 128.0
	img_blur_highpass = cv2.GaussianBlur(img_highpass, (5, 5), 0)
	img_linear_light = img_float + 2.0 * img_blur_highpass - 256.0
	opacity_rate = opacity / 100.0
	img_ps_processed = img_float * (1.0 - opacity_rate) + img_linear_light * opacity_rate
	img_ps_processed = np.clip(img_ps_processed, 0, 255).astype(np.uint8)

	mask_3ch = cv2.merge([mask_skin, mask_skin, mask_skin]) / 255.0
	img_final_float = img_ps_processed.astype(np.float32) * mask_3ch + img_float * (1.0 - mask_3ch)
	return img_final_float.astype(np.uint8)


def evaluate_algorithms(
	img_original: np.ndarray,
	img_processed: np.ndarray,
	roi_rect: Tuples[int, int, int, int],
	forehead_rect: Tuples[int, int, int, int],
) -> Tuples[float, float]:
	"""计算 SSIM 和额头局部区域标准差。"""

	x1, y1, x2, y2 = roi_rect
	roi_orig_gray = cv2.cvtColor(img_original[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
	roi_proc_gray = cv2.cvtColor(img_processed[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
	ssim_score, _ = ssim(roi_orig_gray, roi_proc_gray, full=True)

	fx, fy, fw, fh = forehead_rect
	patch_proc = cv2.cvtColor(img_processed[fy : fy + fh, fx : fx + fw], cv2.COLOR_BGR2GRAY)
	std_score = float(np.std(patch_proc))
	return float(ssim_score), std_score


def create_blurred_background(scenery_img_rgb: np.ndarray, kernel_size: Tuples[int, int] = (31, 31), sigma: int = 0) -> np.ndarray:
	"""对风景图做高斯模糊以获得虚化背景。"""

	return cv2.GaussianBlur(scenery_img_rgb, kernel_size, sigma)


def calculate_body_rect(face_rect: dlib.rectangle, img_shape: Tuples[int, int, int]) -> Tuples[int, int, int, int]:
	"""基于人脸框推断包含头肩的矩形框 (GrabCut 初始化使用)。"""

	h_img, w_img = img_shape[:2]
	l, t, r, b = face_rect.left(), face_rect.top(), face_rect.right(), face_rect.bottom()
	face_w = r - l
	face_h = b - t

	new_y = 0
	new_b = h_img
	new_x = max(0, int(l - face_w * 0.65))
	new_r = min(w_img, int(r + face_w * 0.8))

	rect_w = new_r - new_x
	rect_h = new_b - new_y
	return new_x, new_y, rect_w, rect_h


def generate_portrait_mask(
	img_input: np.ndarray,
	rect: Tuples[int, int, int, int],
	iter_count: int = 5,
	erode_iter: int = 2,
) -> np.ndarray:
	"""GrabCut + 轻腐蚀 + 羽化的人像掩膜。"""

	mask = np.zeros(img_input.shape[:2], np.uint8)
	bgdModel = np.zeros((1, 65), np.float64)
	fgdModel = np.zeros((1, 65), np.float64)
	cv2.grabCut(img_input, mask, rect, bgdModel, fgdModel, iter_count, cv2.GC_INIT_WITH_RECT)

	mask_binary = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8") * 255
	kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
	mask_closed = cv2.morphologyEx(mask_binary, cv2.MORPH_CLOSE, kernel_close)
	kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
	mask_eroded = cv2.erode(mask_closed, kernel_erode, iterations=erode_iter)
	mask_feathered = cv2.GaussianBlur(mask_eroded, (15, 15), 0)
	return mask_feathered


def generate_mp_portrait_mask(img_bgr: np.ndarray, blur_kernel: Tuples[int, int] = (15, 15)) -> Tuples[np.ndarray, np.ndarray]:
	"""使用 MediaPipe SelfieSegmentation 生成二值与柔边掩膜。"""

	mp_selfie_segmentation = mp.solutions.selfie_segmentation
	with mp_selfie_segmentation.SelfieSegmentation(model_selection=1) as segmenter:
		img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
		results = segmenter.process(img_rgb)
		probability_map = results.segmentation_mask
		condition = probability_map > 0.5
		strict_binary_mask = np.where(condition, 255, 0).astype(np.uint8)
		soft_alpha_mask = cv2.GaussianBlur(strict_binary_mask, blur_kernel, 0)
		return strict_binary_mask, soft_alpha_mask


def generate_u2net_mask(img_rgb: np.ndarray, model_name: str = "u2net_human_seg", session: Optional[object] = None) -> np.ndarray:
	"""使用 rembg(U2Net) 生成二值人像掩膜。"""

	sess = session or new_session(model_name)
	pil_image = Image.fromarray(img_rgb)
	rgba = remove(pil_image, session=sess)
	alpha = np.array(rgba.split()[-1])
	_, binary_mask = cv2.threshold(alpha, 128, 255, cv2.THRESH_BINARY)
	return binary_mask


def alpha_blend_images(img_foreground: np.ndarray, img_background: np.ndarray, mask_alpha: np.ndarray) -> np.ndarray:
	"""Alpha 融合前景与背景。"""

	fg_float = img_foreground.astype(np.float32)
	bg_float = img_background.astype(np.float32)
	alpha = mask_alpha.astype(np.float32) / 255.0
	alpha_3ch = cv2.merge([alpha, alpha, alpha])
	beta_3ch = 1.0 - alpha_3ch
	result_float = fg_float * alpha_3ch + bg_float * beta_3ch
	result_clipped = np.clip(result_float, 0, 255)
	return result_clipped.astype(np.uint8)


def find_max_change_region(
	img_orig_bgr: np.ndarray,
	img_processed_bgr: np.ndarray,
	mask_skin: np.ndarray,
	diff_thresh: int = 30,
	morph_kernel_size: Tuples[int, int] = (25, 25),
) -> Tuples[Optional[Tuples[int, int, int, int]], Dict[str, np.ndarray]]:
	"""基于前后差分寻找变化最大的区域，返回矩形与中间结果。"""

	gray_orig = cv2.cvtColor(img_orig_bgr, cv2.COLOR_BGR2GRAY)
	gray_proc = cv2.cvtColor(img_processed_bgr, cv2.COLOR_BGR2GRAY)
	diff_abs = cv2.absdiff(gray_orig, gray_proc)
	_ = mask_skin  # 占位，保留参数以便后续按需加入掩膜
	_, diff_binary = cv2.threshold(diff_abs, diff_thresh, 255, cv2.THRESH_BINARY)
	kernel = cv2.getStructuringElement(cv2.MORPH_RECT, morph_kernel_size)
	diff_dilated = cv2.dilate(diff_binary, kernel, iterations=1)
	contours, _ = cv2.findContours(diff_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

	max_rect: Optional[Tuples[int, int, int, int]] = None
	if contours:
		max_cnt = max(contours, key=cv2.contourArea)
		area = cv2.contourArea(max_cnt)
		if area > 800:
			x, y, w, h = cv2.boundingRect(max_cnt)
			padding = 5
			x = max(0, x - padding)
			y = max(0, y - padding)
			w = min(img_orig_bgr.shape[1] - x, w + 2 * padding)
			h = min(img_orig_bgr.shape[0] - y, h + 2 * padding)
			max_rect = (x, y, w, h)

	vis_pack = {
		"diff_abs": diff_abs,
		"diff_binary": diff_binary,
		"diff_dilated": diff_dilated,
	}
	return max_rect, vis_pack


def detect_facial_spots(
	img_bgr: np.ndarray,
	mask_skin: np.ndarray,
	kernel_size: Tuples[int, int] = (15, 15),
	thresh_val: int = 10,
) -> Tuples[np.ndarray, Dict[str, np.ndarray]]:
	"""黑帽+几何筛选检测面部色斑，返回有效轮廓与中间结果。"""

	gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
	gray_masked = gray.copy()
	gray_masked[mask_skin == 0] = 255
	kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
	blackhat = cv2.morphologyEx(gray_masked, cv2.MORPH_BLACKHAT, kernel)
	_, spots_binary = cv2.threshold(blackhat, thresh_val, 255, cv2.THRESH_BINARY)
	contours, _ = cv2.findContours(spots_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

	valid_spots = []
	for cnt in contours:
		area = cv2.contourArea(cnt)
		if area < 50 or area > 1000:
			continue
		x, y, w, h = cv2.boundingRect(cnt)
		if w == 0 or h == 0:
			continue
		aspect_ratio = float(w) / h if w > h else float(h) / w
		if aspect_ratio > 3:
			continue
		perimeter = cv2.arcLength(cnt, True)
		if perimeter == 0:
			continue
		circularity = 4 * np.pi * area / (perimeter * perimeter)
		if circularity < 0.086:
			continue
		valid_spots.append(cnt)

	vis_pack = {
		"gray_masked": gray_masked,
		"blackhat": blackhat,
		"spots_binary": spots_binary,
	}
	return np.array(valid_spots, dtype=object), vis_pack


class ImageProcessingPipeline:
	"""人像与风景融合的处理流水线，封装 notebook 中的主要步骤。"""

	def __init__(self) -> None:
		self.face_img: Optional[np.ndarray] = None
		self.scenery_img: Optional[np.ndarray] = None
		self.face_rect: Optional[dlib.rectangle] = None
		self.face_landmarks: Optional[dlib.full_object_detection] = None
		self.feature_mask: Optional[np.ndarray] = None
		self.skin_mask_full: Optional[np.ndarray] = None
		self.mask_skin: Optional[np.ndarray] = None
		self.detector = dlib.get_frontal_face_detector()
		self.landmark_predictor: Optional[dlib.shape_predictor] = None

	def load_images(self, face_path: str, scenery_path: str) -> Tuples[np.ndarray, np.ndarray]:
		"""读取人像与风景图像（BGR），并存入状态。"""

		face_img = cv2.imread(face_path)
		scenery_img = cv2.imread(scenery_path)
		if face_img is None:
			raise FileNotFoundError("人脸图像读取失败，请检查文件路径")
		if scenery_img is None:
			raise FileNotFoundError("风景图像读取失败，请检查文件路径")
		self.face_img = face_img
		self.scenery_img = scenery_img
		return face_img, scenery_img

	def resize_scenery_to_face(self) -> np.ndarray:
		"""将风景图缩放至人像尺寸。"""

		if self.face_img is None or self.scenery_img is None:
			raise ValueError("请先加载人像与风景图像。")
		target_height, target_width = self.face_img.shape[:2]
		scenery_img_resized = cv2.resize(self.scenery_img, (target_width, target_height))
		return scenery_img_resized

	def detect_face_and_landmarks(self, predictor_path: str) -> Tuples[dlib.rectangle, dlib.full_object_detection, np.ndarray]:
		"""执行人脸检测与 68 点关键点提取，并生成五官保护罩。"""

		if self.face_img is None:
			raise ValueError("请先加载人像图像。")
		if self.landmark_predictor is None:
			self.landmark_predictor = dlib.shape_predictor(predictor_path)

		face_img_gray = cv2.cvtColor(self.face_img, cv2.COLOR_BGR2GRAY)
		detected_faces = self.detector(face_img_gray, 1)
		if len(detected_faces) == 0:
			raise RuntimeError("未检测到人脸，请检查图片质量。")

		self.face_rect = detected_faces[0]
		self.face_landmarks = self.landmark_predictor(face_img_gray, self.face_rect)
		self.feature_mask = build_feature_mask(self.face_landmarks, self.face_img.shape)
		return self.face_rect, self.face_landmarks, self.feature_mask

	def build_skin_and_effect_mask(self) -> Tuples[np.ndarray, np.ndarray]:
		"""生成肤色掩膜与最终磨皮区域掩膜(肤色-五官)。"""

		if self.face_img is None or self.face_rect is None or self.feature_mask is None:
			raise ValueError("请先完成人脸检测并生成五官保护罩。")
		face_rect_expanded = expand_rect(self.face_rect, self.face_img.shape)
		self.skin_mask_full = detect_skin_mask_ycrcb(self.face_img, face_rect_expanded)
		self.mask_skin = cv2.bitwise_and(self.skin_mask_full, cv2.bitwise_not(self.feature_mask))
		return self.skin_mask_full, self.mask_skin

	def run_bilateral(self, d: int = 30, sigmaColor: int = 80, sigmaSpace: int = 80) -> np.ndarray:
		"""对当前人像执行双边滤波磨皮。"""

		if self.face_img is None or self.mask_skin is None:
			raise ValueError("请先生成磨皮区域掩膜。")
		return bilateral_filter(self.face_img, self.mask_skin, d=d, sigmaColor=sigmaColor, sigmaSpace=sigmaSpace)

	def run_nlm(self, h: float = 17, templateWindowSize: int = 9, searchWindowSize: int = 31) -> np.ndarray:
		"""对当前人像执行非局部均值磨皮。"""

		if self.face_img is None or self.mask_skin is None:
			raise ValueError("请先生成磨皮区域掩膜。")
		return non_local_means_filter(self.face_img, self.mask_skin, h=h, templateWindowSize=templateWindowSize, searchWindowSize=searchWindowSize)

	def run_ps(self, opacity: int = 65, d: int = 30, sigmaColor: int = 80, sigmaSpace: int = 80) -> np.ndarray:
		"""对当前人像执行 PS 风格磨皮。"""

		if self.face_img is None or self.mask_skin is None:
			raise ValueError("请先生成磨皮区域掩膜。")
		return ps_dermabrasion_filter(self.face_img, self.mask_skin, opacity=opacity, d=d, sigmaColor=sigmaColor, sigmaSpace=sigmaSpace)

	def evaluate(self, img_processed: np.ndarray, face_rect_expanded: Optional[dlib.rectangle] = None) -> Tuples[float, float]:
		"""对处理结果计算 SSIM 与额头区域标准差。"""

		if self.face_img is None:
			raise ValueError("请先加载人像图像。")
		rect = face_rect_expanded or expand_rect(self.face_rect, self.face_img.shape) if self.face_rect else None
		if rect is None:
			raise ValueError("缺少人脸矩形框，无法评估。")
		roi_coords = (rect.left(), rect.top(), rect.right(), rect.bottom())
		roi_w = roi_coords[2] - roi_coords[0]
		roi_h = roi_coords[3] - roi_coords[1]
		patch_w, patch_h = 70, 70
		patch_x = int(roi_coords[0] + roi_w / 2 - patch_w / 2)
		patch_y = int(roi_coords[1] + roi_h * 0.15)
		forehead_coords = (patch_x, patch_y, patch_w, patch_h)
		return evaluate_algorithms(self.face_img, img_processed, roi_coords, forehead_coords)

	def generate_grabcut_mask(self, img_input: np.ndarray, face_rect: Optional[dlib.rectangle] = None) -> np.ndarray:
		"""基于 GrabCut 生成柔边人像掩膜。"""

		rect = calculate_body_rect(face_rect or self.face_rect, img_input.shape)  # type: ignore[arg-type]
		return generate_portrait_mask(img_input, rect)

	def generate_mp_mask(self, img_bgr: np.ndarray, blur_kernel: Tuples[int, int] = (15, 15)) -> Tuples[np.ndarray, np.ndarray]:
		"""调用 MediaPipe 生成二值与柔边掩膜。"""

		return generate_mp_portrait_mask(img_bgr, blur_kernel=blur_kernel)

	def generate_u2net_mask(self, img_bgr: np.ndarray, model_name: str = "u2net_human_seg", session: Optional[object] = None) -> np.ndarray:
		"""调用 U2Net(rembg) 生成二值掩膜。"""

		img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
		return generate_u2net_mask(img_rgb, model_name=model_name, session=session)

	def fuse_portrait_and_bg(self, img_portrait_bgr: np.ndarray, img_bg_bgr: np.ndarray, mask_alpha: np.ndarray) -> np.ndarray:
		"""利用给定掩膜将前景与背景融合。"""

		return alpha_blend_images(img_portrait_bgr, img_bg_bgr, mask_alpha)

	def blur_background(self, scenery_img_rgb: np.ndarray, kernel_size: Tuples[int, int] = (21, 21)) -> np.ndarray:
		"""生成背景虚化图。"""

		return create_blurred_background(scenery_img_rgb, kernel_size=kernel_size)

	def locate_max_change(self, img_processed_bgr: np.ndarray, diff_thresh: int = 16, morph_kernel_size: Tuples[int, int] = (3, 3)) -> Tuples[Optional[Tuples[int, int, int, int]], Dict[str, np.ndarray]]:
		"""标注处理前后变化最大的区域。"""

		if self.face_img is None or self.mask_skin is None:
			raise ValueError("请先生成磨皮区域掩膜。")
		return find_max_change_region(self.face_img, img_processed_bgr, self.mask_skin, diff_thresh=diff_thresh, morph_kernel_size=morph_kernel_size)

	def detect_spots(self, img_bgr: np.ndarray, kernel_size: Tuples[int, int] = (31, 31), thresh_val: int = 15) -> Tuples[np.ndarray, Dict[str, np.ndarray]]:
		"""检测色斑并返回轮廓与中间结果。"""

		if self.mask_skin is None:
			raise ValueError("请先生成磨皮区域掩膜。")
		return detect_facial_spots(img_bgr, self.mask_skin, kernel_size=kernel_size, thresh_val=thresh_val)

