# MediaPipe 即時表情辨識系統

這是一個使用 Flask 與 MediaPipe Face Landmarker 實作的即時表情辨識網頁應用程式。

## 系統需求與安裝

1. 建立並啟動虛擬環境 (可選)
2. 安裝所需套件：
   ```bash
   pip install -r requirements.txt
   ```
3. 下載模型檔案 (`face_landmarker.task`) 並放置於與 `app.py` 相同的專案根目錄：
   ```bash
   wget -O face_landmarker.task -q https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
   ```

## 執行方法

啟動伺服器：
```bash
python app.py
```
啟動後，開啟瀏覽器並前往 `http://127.0.0.1:5000` 即可看到即時畫面與表情辨識結果。
