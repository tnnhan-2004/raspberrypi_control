import serial

class STM32Controller:
    def __init__(self, port='/dev/serial0', baud=115200):
        try:
            self.ser = serial.Serial(port, baud)
            print(f"[UART] Ket noi thanh cong tren cong {port}")
        except Exception as e:
            self.ser = None
            print(f"[UART] Loi ket noi: {e}")

    def send_tracking(self, offset_x, height_ratio, current_area, initial_area):
        if self.ser and self.ser.is_open:
            msg = f"T,{int(offset_x)},{height_ratio:.2f},{int(current_area)},{int(initial_area)}\n"
            try:
                self.ser.write(msg.encode('utf-8'))
            except Exception as e:
                print(f"[UART] Loi gui du lieu Tracking: {e}")

    def send_lost(self):
        if self.ser and self.ser.is_open:
            try:
                self.ser.write(b"L\n")
            except Exception as e:
                print(f"[UART] Loi gui lenh Lost: {e}")

    def send_manual(self, dir_l, dir_r, speed):
        """ dir_l, dir_r: 1 (Tien), -1 (Lui), 0 (Dung). speed: 0-100 """
        if self.ser and self.ser.is_open:
            msg = f"M,{dir_l},{dir_r},{speed}\n"
            try:
                self.ser.write(msg.encode('utf-8'))
            except Exception as e:
                print(f"[UART] Loi gui lenh Manual: {e}")
    def send_p_controller(self, pwm_left, pwm_right):
        try:
            if self.ser is not None and self.ser.is_open:
                command = f"P,{int(pwm_left)},{int(pwm_right)}\n"
                self.ser.write(command.encode('utf-8'))
        except Exception as e:
            print(f"[UART Error] Loi gui lenh P-Controller: {e}")

