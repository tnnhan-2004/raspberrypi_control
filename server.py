import os # Them thu vien os de goi lenh he thong Linux
from flask import Flask, Response, request
from flask_socketio import SocketIO
from stm_uart import STM32Controller
from ai_tracker import AITracker

app = Flask(__name__)
# Chuyen async_mode tu 'eventlet' sang 'threading' de tranh treo ONNX
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# ==========================================
# KHOI TAO CAC MODULE CON
# ==========================================
print("[SERVER] Dang khoi tao giao tiep STM32...")
uart = STM32Controller()

print("[SERVER] Dang khoi tao AI Tracker...")
tracker = AITracker(uart)

# ==========================================
# HTTP ROUTES (XU LY STREAM VIDEO)
# ==========================================
@app.route('/video_feed')
def video_feed():
    # Endpoint de App Flutter lay luong video MJPEG
    return Response(
        tracker.generate_frames(), 
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

# ==========================================
# SOCKET.IO EVENTS (XU LY LENH THOI GIAN THUC)
# ==========================================
@socketio.on('connect')
def handle_connect():
    print(f"[SOCKET] Thiet bi da ket noi: {request.sid}")

@socketio.on('disconnect')
def handle_disconnect():
    print(f"[SOCKET] Thiet bi da ngat ket noi: {request.sid}")
    # An toan: Tu dong dung xe khi mat ket noi voi dien thoai
    uart.send_lost()

@socketio.on('update_config')
def handle_config(data):
    # Nhan cau hinh (Mode, Model, Confidence) tu App
    print(f"[SOCKET] Nhan cau hinh moi: {data}")
    tracker.update_config(data)

@socketio.on('manual_move')
def handle_move(data):
    # Nhan tin hieu Joystick tu App
    # Chi cho phep dieu khien thu cong neu dang o che do MANUAL
    if tracker.mode == "MANUAL":
        dir_l = data.get('dirL', 0)
        dir_r = data.get('dirR', 0)
        speed = data.get('speed', 0)
        uart.send_manual(dir_l, dir_r, speed)

@socketio.on('shutdown_pi')
def handle_shutdown():
    # Nhan lenh tat may tu dien thoai. Dang tat nguon an toan...
    print("[SERVER] Nhan lenh tat may tu dien thoai. Dang tat nguon an toan...")
    os.system("sudo poweroff")
    
@socketio.on('restart_service')
def handle_restart_service():
    # Nhan lenh khoi dong lai service tu dien thoai
    print("[SERVER] Nhan lenh khoi dong lai service. Dang khoi dong lai...")
    os.system("sudo systemctl restart robot_motor.service")
@socketio.on('enable_hotspot')
def handle_hotspot():
    print("[SERVER] Nhan lenh bat Hotspot. Dang ngat Wi-Fi hien tai...")
    os.system("sudo nmcli connection up Hotspot")

@socketio.on('connect_wifi')
def handle_wifi(data):
    ssid = data.get('ssid', '')
    password = data.get('password', '')
    print(f"[SERVER] Nhan lenh ket noi Wi-Fi toi mang: {ssid}")
    os.system(f'sudo nmcli device wifi connect "{ssid}" password "{password}"')
@socketio.on('check_temp')
def handle_check_temp():
    try:
        # Chay lenh doc nhiet do (Ket qua thuong co dang: "temp=45.0'C\n")
        result = os.popen("vcgencmd measure_temp").readline()
        
        # Cat bo chu "temp=" va khoang trang de lay dung con so
        temp_value = result.replace("temp=", "").strip()
        print(f"[SERVER] Nhiet do CPU hien tai: {temp_value}")
        
        # Gui ket qua nguoc lai cho App Flutter
        socketio.emit('temp_update', {'temp': temp_value})
    except Exception as e:
        print(f"[SERVER] Loi doc nhiet do: {e}")
        socketio.emit('temp_update', {'temp': "Loi!"})
# ==========================================
# KHOI CHAY MAY CHU
# ==========================================
if __name__ == '__main__':
    print("\n[SERVER] Da san sang! Dang lang nghe tren cong 5000...")
    # host='0.0.0.0' cho phep moi thiet bi truy cap thong qua IP cua tram phat Wi-Fi
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
