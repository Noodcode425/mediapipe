import cv2
import mediapipe as mp
import time
from flask import Flask, render_template, Response

app = Flask(__name__, template_folder='.')

# 設定 MediaPipe Tasks API 變數
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# 模型路徑 (請確認 face_landmarker.task 位於此路徑)
MODEL_PATH = 'face_landmarker.task'

def get_expression(blendshapes):
    """
    根據 MediaPipe 的 blendshapes 分數來判斷基礎表情。
    blendshapes 是一個包含 52 個特徵分數的列表。
    """
    if not blendshapes:
        return "Neutral 😐"
    
    # 將 blendshapes 轉換為字典以方便透過名稱查詢分數
    shapes = {shape.category_name: shape.score for shape in blendshapes[0]}
    
    # 判斷微笑 (快樂)：左嘴角與右嘴角上揚
    smile_score = (shapes.get('mouthSmileLeft', 0) + shapes.get('mouthSmileRight', 0)) / 2
    if smile_score > 0.5:
        return "Happy 😊"
        
    # 判斷驚訝：下巴張開 (嘴巴打開) 且 眉毛內側抬起
    if shapes.get('jawOpen', 0) > 0.4 and shapes.get('browInnerUp', 0) > 0.4:
        return "Surprised 😲"
        
    # 判斷生氣/專注：兩側眉毛下壓
    brow_down_score = (shapes.get('browDownLeft', 0) + shapes.get('browDownRight', 0)) / 2
    if brow_down_score > 0.6:
        return "Angry / Focused 😠"
        
    # 判斷閉眼 / 睡覺
    blink_score = (shapes.get('eyeBlinkLeft', 0) + shapes.get('eyeBlinkRight', 0)) / 2
    if blink_score > 0.6:
        return "Blinking / Sleepy 😴"
        
    return "Neutral 😐"

# 設定 FaceLandmarker 選項作為全域變數
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    output_face_blendshapes=True,
    num_faces=1
)

def generate_frames():
    cap = cv2.VideoCapture(0)
    last_timestamp_ms = 0
    
    with FaceLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            # 確保 timestamp 嚴格遞增
            timestamp_ms = int(time.time() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms
            
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            expression = "No Face Detected"
            if result.face_blendshapes:
                expression = get_expression(result.face_blendshapes)

            cv2.putText(frame, f"Expression: {expression}", (30, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)

            # 將處理後的圖片編碼為 JPEG 格式
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            # 透過 generator 產出 multipart/x-mixed-replace 格式的資料流
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                   
    cap.release()

@app.route('/')
def index():
    # 渲染前端 HTML
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    # 影音串流 API 路由
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # 啟動 Flask 伺服器，port 設為 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
