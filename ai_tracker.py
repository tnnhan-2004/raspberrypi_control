import cv2
import numpy as np
import time
from ultralytics import YOLO
import onnxruntime as ort

class AITracker:
    def __init__(self, uart_controller):
        self.uart = uart_controller
        self.mode = "MANUAL" # Mac dinh o che do cho lenh tu App
        self.yolo_model_name = "yolo26n_160.onnx"
        self.reid_model_name = "osnet_x0_25_market1501_v18.onnx"
        self.conf = 0.75
        self.iou = 0.75
        self.img_size = 160
        self.sim_threshold = 0.70
        
        self.center_x = 160
        self.frame_skip = 2
        
        # THÊM CÁC BIẾN CHO P-CONTROLLER
        self.kp_turn = 0.2      # Hệ số bẻ lái trục ngang
        self.kp_forward = 0.005 # Hệ số tiến lùi trục dọc
        self.target_area = 25000 # Diện tích Bounding Box mục tiêu (khoảng cách lý tưởng)
        self.dead_zone_x = 20    # Vùng chết trục ngang
        self.dead_zone_area = 5000 # Vùng chết trục dọc (chống xe nhấp nhổm)
        
        self.yolo_model = None
        self.reid_session = None
        self.load_models()

        # Khoi tao Camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def load_models(self):
        print(f"[AI] Dang tai mo hinh YOLO: {self.yolo_model_name}...")
        self.yolo_model = YOLO(self.yolo_model_name, task='detect')
        self.yolo_model.overrides['conf'] = self.conf
        self.yolo_model.overrides['iou'] = self.iou
        self.yolo_model.overrides['imgsz'] = self.img_size

        if self.reid_session is None:
            print("[AI] Dang tai mo hinh ReID (OSNet)...")
            self.reid_session = ort.InferenceSession(self.reid_model_name, providers=['CPUExecutionProvider'])
        print("[AI] Da tai xong mo hinh AI!")

    def update_config(self, config):
        if 'model' in config and config['model'] != self.yolo_model_name:
            self.yolo_model_name = config['model']
            self.load_models()
        if 'conf' in config:
            self.conf = float(config['conf'])
            self.yolo_model.overrides['conf'] = self.conf
        if 'mode' in config:
            self.mode = config['mode']
            if self.mode == "MANUAL":
                self.uart.send_lost() # Dung xe ngay lap tuc khi chuyen sang Manual
            
        # HỨNG THÔNG SỐ TUNING TỪ APP
        if 'kp_turn' in config:
            self.kp_turn = float(config['kp_turn'])
        if 'kp_forward' in config:
            self.kp_forward = float(config['kp_forward'])

    def extract_feature(self, crop_img):
        img = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (128, 256))
        img = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        input_name = self.reid_session.get_inputs()[0].name
        output = self.reid_session.run(None, {input_name: img})
        return output[0].flatten()

    def cosine_similarity(self, v1, v2):
        return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

    def generate_frames(self):
        target_feature = None
        initial_area = 0
        initial_height = 1
        frame_count = 0

        while True:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                continue

            frame_count += 1

            # ==========================================
            # CHE DO THU CONG (MANUAL)
            # ==========================================
            if self.mode == "MANUAL":
                cv2.putText(frame, "CHE DO THU CONG", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                target_feature = None # Xoa bo nho muc tieu cu
                
            # ==========================================
            # CHE DO TU DONG (AUTO) - AI TRACKING
            # ==========================================
            elif self.mode == "AUTO":
                if frame_count % self.frame_skip == 0:
                    best_match_box = None
                    
                    results = self.yolo_model(frame, classes=0, verbose=False, device='cpu')
                    
                    all_detections = []
                    for r in results:
                        for box in r.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            # Loai bo cac box qua nho
                            if (x2 - x1) < 20 or (y2 - y1) < 20: continue
                            all_detections.append((x1, y1, x2, y2))

                    # 1. Giai doan khoa muc tieu ban dau
                    if target_feature is None and len(all_detections) > 0:
                        largest_area = 0
                        best_box = None
                        for (x1, y1, x2, y2) in all_detections:
                            area = (x2 - x1) * (y2 - y1)
                            if area > largest_area:
                                largest_area = area
                                best_box = (x1, y1, x2, y2)
                        
                        if best_box is not None:
                            x1, y1, x2, y2 = best_box
                            target_crop = frame[y1:y2, x1:x2]
                            if target_crop.size > 0:
                                target_feature = self.extract_feature(target_crop)
                                initial_area = largest_area
                                initial_height = y2 - y1

                    # 2. Giai doan bam sat muc tieu
                    elif target_feature is not None and len(all_detections) > 0:
                        highest_sim = -1.0
                        best_current_feature = None # Them bien luu dac trung cua frame nay
                        
                        for (x1, y1, x2, y2) in all_detections:
                            target_crop = frame[y1:y2, x1:x2]
                            if target_crop.size == 0: continue
                            current_feature = self.extract_feature(target_crop)
                            sim = self.cosine_similarity(target_feature, current_feature)
                            
                            if sim > highest_sim and sim > self.sim_threshold:
                                highest_sim = sim
                                best_match_box = (x1, y1, x2, y2)
                                best_current_feature = current_feature # Luu lai vector tot nhat

                    # 3. Ra lenh UART va ve hinh
                    if best_match_box is not None:
                        # ==========================================
                        # ==========================================
                        alpha = 0.9 
                        target_feature = alpha * target_feature + (1.0 - alpha) * best_current_feature
                        # Chuan hoa vector ve do dai 1 de dung cho ham cosine_similarity
                        target_feature = target_feature / np.linalg.norm(target_feature)
                        # ==========================================

                        x1, y1, x2, y2 = best_match_box                        
                        current_area = (x2 - x1) * (y2 - y1)
                        target_center_x = (x1 + x2) // 2
                        
                        # --- THUẬT TOÁN P-CONTROLLER ---
                        # Tính sai số (Error)
                        error_x = target_center_x - self.center_x
                        error_area = self.target_area - current_area
                        
                        # Áp dụng Dead Zone
                        if abs(error_x) <= self.dead_zone_x: error_x = 0
                        if abs(error_area) <= self.dead_zone_area: error_area = 0
                        
                        # Tính lực (Power)
                        turn_power = error_x * self.kp_turn
                        forward_power = error_area * self.kp_forward
                        
                        # Bộ trộn Vi sai (Differential Mixer)
                        pwm_left = forward_power - turn_power
                        pwm_right = forward_power + turn_power
                        
                        # Giới hạn PWM không vượt quá 100 và không nhỏ hơn -100
                        pwm_left = max(min(pwm_left, 100), -100)
                        pwm_right = max(min(pwm_right, 100), -100)
                        
                        self.uart.send_p_controller(int(pwm_left), int(pwm_right))
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                        cv2.putText(frame, f"L:{int(pwm_left)} R:{int(pwm_right)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    else:
                        self.uart.send_lost()
                        cv2.putText(frame, "MAT DAU", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # Dong goi frame duoi dang JPEG de gui qua HTTP cho Flutter App
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
