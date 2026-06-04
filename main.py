# import cv2
# import numpy as np
# import base64
# from ultralytics import YOLO
# from fastapi import FastAPI, WebSocket, WebSocketDisconnect
# import asyncio

# app = FastAPI()

# # Load your single model at startup
# model = YOLO("weight8x/best.pt")  # or "last.pt"
# print("Model loaded. Device:", model.device)

# from fastapi.responses import HTMLResponse

# @app.get("/")
# async def root():
#     html = """
#     <html>
#         <head><title>YOLO ML API</title></head>
#         <body>
#             <h1>YOLO Dental Tools API</h1>
#             <p>WebSocket endpoint: <code>ws://localhost:8000/ws</code></p>
#             <p>Send base64‑encoded frames, receive JSON detections.</p>
#         </body>
#     </html>
#     """
#     return HTMLResponse(html)

# @app.websocket("/ws")
# async def websocket_endpoint(websocket: WebSocket):
#     await websocket.accept()
#     try:
#         while True:
#             # Receive base64 encoded frame as text
#             data = await websocket.receive_text()

#             # Decode base64 to image
#             img_bytes = base64.b64decode(data)
#             np_arr = np.frombuffer(img_bytes, np.uint8)
#             img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

#             if img is None:
#                 await websocket.send_json({"error": "Invalid image"})
#                 continue

#             # Run inference (blocking, but we'll run in thread pool to not block the event loop)
#             loop = asyncio.get_event_loop()
#             results = await loop.run_in_executor(None, model.predict, img, False)  # verbose=False

#             # Format detections
#             detections = []
#             for r in results:
#                 if r.boxes is not None:
#                     for box in r.boxes:
#                         detections.append({
#                             "bbox": box.xyxy[0].tolist(),
#                             "confidence": float(box.conf[0]),
#                             "class_id": int(box.cls[0]),
#                             "class_name": model.names[int(box.cls[0])]
#                         })

#             # Send JSON back
#             await websocket.send_json({"detections": detections})

#     except WebSocketDisconnect:
#         print("Client disconnected")


import socketio
import cv2
import numpy as np
import base64
from fastapi import FastAPI
from inference import YOLOModel   # your existing YOLO inference class

# ---------- Socket.IO server ----------
sio = socketio.AsyncServer(async_mode='asgi', cors_allowed_origins='*')

# ---------- FastAPI app ----------
app = FastAPI()

# Mount Socket.IO server onto FastAPI
app.mount("/", socketio.ASGIApp(sio))   # Socket.IO at root path

# ---------- Load single YOLO model ----------
model = None

@app.on_event("startup")
async def startup_event():
    global model
    model = YOLOModel("weight11l/best.pt")   # your best.pt
    if hasattr(model.model, 'device'):
        print(f"Model device: {model.model.device}")
    print("✅ ML API: model loaded.")

# # temporary test endpoint to verify model works via HTTP POST
# from fastapi import UploadFile, File
# import base64

# @app.post("/test")
# async def test_inference(file: UploadFile = File(...)):
#     contents = await file.read()
#     np_arr = np.frombuffer(contents, np.uint8)
#     img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
#     if img is None:
#         return {"error": "Invalid image"}
#     detections = model.predict(img)
#     annotated = draw_boxes(img.copy(), detections)
#     _, buffer = cv2.imencode('.jpg', annotated)
#     annotated_b64 = base64.b64encode(buffer).decode('utf-8')
#     return {"detections": detections, "annotated_b64": annotated_b64}



# ---------- Socket.IO event handlers ----------
@sio.event
async def connect(sid, environ):
    print(f"✅ ML API client connected: {sid}")

@sio.event
async def disconnect(sid):
    print(f"❌ ML API client disconnected: {sid}")


def draw_boxes(image: np.ndarray, detections: list) -> np.ndarray:
    """Draw bounding boxes and labels on the image."""
    for det in detections:
        x1, y1, x2, y2 = map(int, det['bbox'])
        label = f"{det['class_name']} {det['confidence']:.2f}"
        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # Draw label background
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(image, (x1, y1 - h - 10), (x1 + w, y1), (0, 255, 0), -1)
        # Draw label text
        cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    return image

@sio.event
async def frame(sid, data):
    print(f"📥 Frame received from {sid}, requestId: {data.get('requestId')}")
    try:
        request_id = data.get('requestId')
        image_b64 = data['image']
        if image_b64.startswith('data:image'):
            image_b64 = image_b64.split(',')[1]

        img_bytes = base64.b64decode(image_b64)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            print("❌ Invalid image (decoding failed)")
            await sio.emit('error', {'requestId': request_id, 'message': 'Invalid image'}, room=sid)
            return

        print("🔍 Running inference...")
        detections = model.predict(img)
        print(f"✅ Inference done, {len(detections)} detections")

        # Draw boxes on a copy of the image (to keep original unchanged)
        annotated_img = img.copy()
        annotated_img = draw_boxes(annotated_img, detections)

        # Encode annotated image to base64
        _, buffer = cv2.imencode('.jpg', annotated_img)
        annotated_b64 = base64.b64encode(buffer).decode('utf-8')
        # Optionally add the data URL prefix (matching frontend expectation)
        annotated_b64 = "data:image/jpeg;base64," + annotated_b64

        response = {
            'annotated_image': annotated_b64,
            'detections': detections
        }
        if request_id:
            response['requestId'] = request_id
        await sio.emit('detections', response, room=sid)
        print(f"📤 Annotated image sent back to {sid}")

    except Exception as e:
        print(f"🔥 Exception in frame handler: {e}")
        await sio.emit('error', {'requestId': request_id, 'message': str(e)}, room=sid)