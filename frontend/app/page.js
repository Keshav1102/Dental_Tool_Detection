// static page.js for Next.js app, serves as the main entry point for the frontend application. It contains the React component that handles the camera feed, Socket.IO connection, and UI rendering for the dental tool detection application. The code is structured to manage state, handle side effects, and provide a responsive user interface using Tailwind CSS for styling.

// "use client";

// import { useEffect, useRef, useState } from "react";
// import io from "socket.io-client";

// export default function EyeCamera() {
//   const videoRef = useRef(null);          // still needed to capture frames (hidden)
//   const canvasRef = useRef(null);          // for capturing frames (hidden)
//   const imgRef = useRef(null);              // displays the annotated image
//   const socketRef = useRef(null);

//   const [connected, setConnected] = useState(false);
//   const [fps, setFps] = useState(5);
//   const [annotatedImage, setAnnotatedImage] = useState(null); // base64 of last annotated frame

//   // 1️⃣ Start Camera (unchanged, but video is hidden)
//   useEffect(() => {
//     const startCamera = async () => {
//       const stream = await navigator.mediaDevices.getUserMedia({
//         video: true,
//         audio: false,
//       });
//       if (videoRef.current) {
//         videoRef.current.srcObject = stream;
//         videoRef.current.onloadedmetadata = () => videoRef.current?.play();
//       }
//     };
//     startCamera();
//   }, []);

//   // 2️⃣ Socket.IO connection
//   useEffect(() => {
//     const socket = io("http://localhost:5000");
//     socketRef.current = socket;

//     socket.on("connect", () => {
//       console.log("Socket connected");
//       setConnected(true);
//     });

//     socket.on("detections", (data) => {
//       // data contains { annotated_image, detections }
//       if (data.annotated_image) {
//         setAnnotatedImage(data.annotated_image);
//       }
//     });

//     socket.on("error", (err) => {
//       console.error("Socket error:", err.message);
//     });

//     socket.on("disconnect", () => {
//       console.log("Socket disconnected");
//       setConnected(false);
//     });

//     return () => {
//       socket.disconnect();
//     };
//   }, []);

//   // 3️⃣ Frame capture loop (unchanged – sends raw frames)
//   useEffect(() => {
//     if (!connected) return;

//     const sendFrame = () => {
//       const video = videoRef.current;
//       const canvas = canvasRef.current;
//       if (!video || !canvas) return;
//       if (video.readyState !== 4) {
//         requestAnimationFrame(sendFrame);
//         return;
//       }
//       const ctx = canvas.getContext("2d");
//       canvas.width = video.videoWidth;
//       canvas.height = video.videoHeight;
//       ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
//       const base64 = canvas.toDataURL("image/jpeg", 0.6);

//       socketRef.current?.emit("frame", { image: base64 });

//       setTimeout(sendFrame, 1000 / fps);
//     };

//     sendFrame();
//   }, [connected, fps]);

//   return (
//     <div style={{ padding: 20 }}>
//       <h2>Dental Tool Detection – Annotated Stream</h2>
//       <p>Status: {connected ? "🟢 Connected" : "🔴 Disconnected"}</p>

//       <div style={{ position: "relative", display: "inline-block" }}>
//         {annotatedImage ? (
//           <img
//             ref={imgRef}
//             src={annotatedImage}
//             alt="Annotated feed"
//             width={640}
//           />
//         ) : (
//           <p>Waiting for annotated frames...</p>
//         )}
//       </div>

//       {/* Hidden video and canvas for capturing */}
//       <video ref={videoRef} autoPlay playsInline style={{ display: "none" }} />
//       <canvas ref={canvasRef} style={{ display: "none" }} />

//       <div style={{ marginTop: 20 }}>
//         <label>FPS: {fps}</label>
//         <br />
//         <input
//           type="range"
//           min="1"
//           max="20"
//           value={fps}
//           onChange={(e) => setFps(Number(e.target.value))}
//         />
//       </div>
//     </div>
//   );
// }









// dynamic page.js with enhanced UI, error handling, and detection statistics. It uses Tailwind CSS for styling and provides a more user-friendly interface while maintaining the core functionality of capturing frames, sending them to the server, and displaying the annotated feed and detections in real-time.
"use client";

import { useEffect, useRef, useState } from "react";
import io from "socket.io-client";

export default function EyeCamera() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const imgRef = useRef(null);
  const socketRef = useRef(null);

  const [connected, setConnected] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [fps, setFps] = useState(5);
  const [annotatedImage, setAnnotatedImage] = useState(null);
  const [detections, setDetections] = useState([]);
  const [error, setError] = useState(null);

  // 1️⃣ Start hidden camera
  useEffect(() => {
    const startCamera = async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.onloadedmetadata = () => videoRef.current?.play();
        }
      } catch (err) {
        setError("Camera access denied or not available.");
      }
    };
    startCamera();
  }, []);

  // 2️⃣ Socket.IO connection
  useEffect(() => {
    const socket = io("http://localhost:5000");
    socketRef.current = socket;

    socket.on("connect", () => {
      console.log("Socket connected");
      setConnected(true);
      setError(null);
    });

    socket.on("detections", (data) => {
      if (data.annotated_image) {
        setAnnotatedImage(data.annotated_image);
      }
      if (data.detections) {
        setDetections(data.detections);
      }
    });

    socket.on("error", (err) => {
      console.error("Socket error:", err.message);
      setError(err.message);
    });

    socket.on("disconnect", () => {
      console.log("Socket disconnected");
      setConnected(false);
      setIsStreaming(false);
    });

    return () => {
      socket.disconnect();
    };
  }, []);

  // 3️⃣ Frame capture loop
 useEffect(() => {
  if (!connected || !isStreaming) return;

  let timeoutId = null;

  const sendFrame = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;
    if (video.readyState !== 4) {
      requestAnimationFrame(() => setTimeout(sendFrame, 0));
      return;
    }
    const ctx = canvas.getContext("2d");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const base64 = canvas.toDataURL("image/jpeg", 0.6);
    socketRef.current?.emit("frame", { image: base64 });

    timeoutId = setTimeout(sendFrame, 1000 / fps);
  };

  sendFrame();

  return () => {
    if (timeoutId) clearTimeout(timeoutId);
  };
}, [connected, isStreaming, fps]);

  const toggleStreaming = () => {
    if (!connected) {
      setError("Not connected to server. Please wait.");
      return;
    }
    setIsStreaming((prev) => !prev);
  };

  // Calculate statistics
  const totalDetections = detections.length;
  const avgConfidence = totalDetections > 0
    ? (detections.reduce((sum, d) => sum + d.confidence, 0) / totalDetections) * 100
    : 0;

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-900 to-gray-800 text-white p-6">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-purple-500">
            🦷 DENT-PICK
          </h1>
          <p className="text-gray-300 mt-2">Dental Instrument Detection and Robotic Picking using Intelligent Computer Knowledge</p>
        </div>

        {/* Status & Controls */}
        <div className="flex flex-wrap items-center justify-between bg-gray-800/50 backdrop-blur-sm rounded-xl p-4 mb-6 border border-gray-700">
          <div className="flex items-center space-x-4">
            <div className={`w-3 h-3 rounded-full ${connected ? "bg-green-500 animate-pulse" : "bg-red-500"}`} />
            <span className="font-medium">{connected ? "Connected" : "Disconnected"}</span>
          </div>
          <div className="flex items-center space-x-4">
            <label className="text-sm">FPS:</label>
            <input
              type="range"
              min="1"
              max="20"
              value={fps}
              onChange={(e) => setFps(Number(e.target.value))}
              className="w-32 accent-blue-500"
              disabled={!connected}
            />
            <span className="text-sm text-gray-300">{fps} fps</span>
          </div>
          <button
            onClick={toggleStreaming}
            disabled={!connected}
            className={`px-6 py-2 rounded-full font-semibold transition-all ${
              !connected
                ? "bg-gray-600 cursor-not-allowed opacity-50"
                : isStreaming
                ? "bg-red-600 hover:bg-red-700 shadow-lg"
                : "bg-green-600 hover:bg-green-700 shadow-lg"
            }`}
          >
            {isStreaming ? "⏹️ Stop Detection" : "▶️ Start Detection"}
          </button>
        </div>

        {/* Error message */}
        {error && (
          <div className="bg-red-500/20 border border-red-500 text-red-200 px-4 py-3 rounded-xl mb-6">
            {error}
          </div>
        )}

        {/* Main grid: Feed + Detection Panel */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left: Annotated Feed */}
          <div className="lg:col-span-2 bg-gray-800/30 backdrop-blur-sm rounded-xl border border-gray-700 p-4">
            <h2 className="text-xl font-semibold mb-3 flex items-center gap-2">
              <span className="text-blue-400">📹</span> Live Annotated Feed
            </h2>
            <div className="bg-black/40 rounded-lg flex items-center justify-center min-h-[400px]">
              {annotatedImage ? (
                <img
                  ref={imgRef}
                  src={annotatedImage}
                  alt="Annotated feed"
                  className="max-w-full max-h-[400px] rounded shadow-2xl"
                />
              ) : (
                <p className="text-gray-400">
                  {isStreaming
                    ? "Waiting for annotated frames..."
                    : "Detection not started"}
                </p>
              )}
            </div>
          </div>

          {/* Right: Detection Panel */}
          <div className="bg-gray-800/30 backdrop-blur-sm rounded-xl border border-gray-700 p-4">
            <h2 className="text-xl font-semibold mb-3 flex items-center gap-2">
              <span className="text-purple-400">🔍</span> Detection Panel
            </h2>
            <div className="flex justify-between items-center mb-4 p-3 bg-gray-700/30 rounded-lg">
              <div>
                <p className="text-sm text-gray-300">Total Objects</p>
                <p className="text-2xl font-bold text-blue-400">{totalDetections}</p>
              </div>
              <div>
                <p className="text-sm text-gray-300">Avg Confidence</p>
                <p className="text-2xl font-bold text-green-400">{avgConfidence.toFixed(1)}%</p>
              </div>
            </div>

            {detections.length > 0 ? (
              <ul className="space-y-3 max-h-[320px] overflow-y-auto pr-2 custom-scroll">
                {detections.map((det, idx) => (
                  <li key={idx} className="bg-gray-700/50 rounded-lg p-3">
                    <div className="flex justify-between items-center mb-1">
                      <span className="font-medium">{det.class_name}</span>
                      <span className="text-sm text-gray-300">{(det.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-gray-600 rounded-full h-2">
                      <div
                        className="bg-gradient-to-r from-blue-500 to-purple-500 h-2 rounded-full transition-all duration-300"
                        style={{ width: `${det.confidence * 100}%` }}
                      />
                    </div>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-gray-400 text-center py-8">No objects detected</p>
            )}
          </div>
        </div>

        {/* Hidden video & canvas for capturing */}
        <video ref={videoRef} autoPlay playsInline className="hidden" />
        <canvas ref={canvasRef} className="hidden" />
      </div>

      <style jsx>{`
        .custom-scroll::-webkit-scrollbar {
          width: 5px;
        }
        .custom-scroll::-webkit-scrollbar-track {
          background: #1f2937;
          border-radius: 10px;
        }
        .custom-scroll::-webkit-scrollbar-thumb {
          background: #3b82f6;
          border-radius: 10px;
        }
      `}</style>
    </div>
  );
}



















// last 



// "use client";

// import { useEffect, useRef, useState } from "react";
// import io from "socket.io-client";

// export default function EyeCamera() {
//   const videoRef = useRef(null);
//   const canvasRef = useRef(null);
//   const socketRef = useRef(null);

//   const [connected, setConnected] = useState(false);
//   const [isStreaming, setIsStreaming] = useState(false);
//   const [fps, setFps] = useState(5);
//   const [annotatedImage, setAnnotatedImage] = useState(null);
//   const [detections, setDetections] = useState([]);
//   const [error, setError] = useState(null);

//   // 1️⃣ Start Camera (hidden)
//   useEffect(() => {
//     const startCamera = async () => {
//       try {
//         const stream = await navigator.mediaDevices.getUserMedia({
//           video: true,
//           audio: false,
//         });
//         if (videoRef.current) {
//           videoRef.current.srcObject = stream;
//           videoRef.current.onloadedmetadata = () => videoRef.current?.play();
//         }
//       } catch (err) {
//         setError("Camera access denied or not available.");
//       }
//     };
//     startCamera();
//   }, []);

//   // 2️⃣ Socket.IO connection
//   useEffect(() => {
//     const socket = io("http://localhost:5000");
//     socketRef.current = socket;

//     socket.on("connect", () => {
//       console.log("Socket connected");
//       setConnected(true);
//       setError(null);
//     });

//     socket.on("detections", (data) => {
//       if (data.annotated_image) {
//         setAnnotatedImage(data.annotated_image);
//       }
//       if (data.detections) {
//         setDetections(data.detections);
//       }
//     });

//     socket.on("error", (err) => {
//       console.error("Socket error:", err.message);
//       setError(err.message);
//     });

//     socket.on("disconnect", () => {
//       console.log("Socket disconnected");
//       setConnected(false);
//       setIsStreaming(false);
//     });

//     return () => {
//       socket.disconnect();
//     };
//   }, []);

//   // 3️⃣ Frame capture loop (only when streaming)
//   useEffect(() => {
//     if (!connected || !isStreaming) return;

//     const sendFrame = () => {
//       const video = videoRef.current;
//       const canvas = canvasRef.current;
//       if (!video || !canvas) return;
//       if (video.readyState !== 4) {
//         requestAnimationFrame(sendFrame);
//         return;
//       }
//       const ctx = canvas.getContext("2d");
//       canvas.width = video.videoWidth;
//       canvas.height = video.videoHeight;
//       ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
//       const base64 = canvas.toDataURL("image/jpeg", 0.6);

//       socketRef.current?.emit("frame", { image: base64 });

//       setTimeout(sendFrame, 1000 / fps);
//     };

//     sendFrame();
//   }, [connected, isStreaming, fps]);

//   const toggleStreaming = () => {
//     if (!connected) {
//       setError("Not connected to server. Please wait.");
//       return;
//     }
//     setIsStreaming((prev) => !prev);
//   };

//   return (
//     <div className="min-h-screen bg-gray-100 p-6">
//       <div className="max-w-7xl mx-auto">
//         <h1 className="text-4xl font-bold text-center text-gray-800 mb-2">
//           🦷 Dental Tool Detection
//         </h1>
//         <p className="text-center text-gray-600 mb-8">
//           Real‑time YOLO inference with live annotated stream
//         </p>

//         {/* Status & Controls */}
//         <div className="flex flex-wrap items-center justify-between bg-white rounded-lg shadow p-4 mb-6">
//           <div className="flex items-center space-x-4">
//             <div
//               className={`w-3 h-3 rounded-full ${
//                 connected ? "bg-green-500" : "bg-red-500"
//               }`}
//             />
//             <span className="font-medium">
//               {connected ? "Connected" : "Disconnected"}
//             </span>
//           </div>
//           <div className="flex items-center space-x-4">
//             <label className="font-medium">FPS:</label>
//             <input
//               type="range"
//               min="1"
//               max="20"
//               value={fps}
//               onChange={(e) => setFps(Number(e.target.value))}
//               className="w-32"
//               disabled={!connected}
//             />
//             <span className="text-sm text-gray-600">{fps} fps</span>
//           </div>
//           <button
//             onClick={toggleStreaming}
//             disabled={!connected}
//             className={`px-6 py-2 rounded-full font-semibold text-white transition ${
//               !connected
//                 ? "bg-gray-400 cursor-not-allowed"
//                 : isStreaming
//                 ? "bg-red-600 hover:bg-red-700"
//                 : "bg-green-600 hover:bg-green-700"
//             }`}
//           >
//             {isStreaming ? "Stop Detection" : "Start Detection"}
//           </button>
//         </div>

//         {/* Error message */}
//         {error && (
//           <div className="bg-red-100 border border-red-400 text-red-700 px-4 py-3 rounded mb-6">
//             {error}
//           </div>
//         )}

//         {/* Main content: Video feed + Detection panel */}
//         <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
//           {/* Left / Main: Annotated Feed */}
//           <div className="lg:col-span-2 bg-white rounded-lg shadow p-4">
//             <h2 className="text-xl font-semibold mb-3">📹 Annotated Feed</h2>
//             <div className="bg-gray-200 rounded-lg flex items-center justify-center min-h-[400px]">
//               {annotatedImage ? (
//                 <img
//                   src={annotatedImage}
//                   alt="Annotated feed"
//                   className="max-w-full max-h-[400px] rounded"
//                 />
//               ) : (
//                 <p className="text-gray-500">
//                   {isStreaming
//                     ? "Waiting for annotated frames..."
//                     : "Detection not started"}
//                 </p>
//               )}
//             </div>
//           </div>

//           {/* Right: Detection Panel */}
//           <div className="bg-white rounded-lg shadow p-4">
//             <h2 className="text-xl font-semibold mb-3">🔍 Detection Panel</h2>
//             <div className="mb-4">
//               <span className="text-gray-600">Total objects:</span>
//               <span className="ml-2 text-2xl font-bold text-blue-600">
//                 {detections.length}
//               </span>
//             </div>
//             {detections.length > 0 ? (
//               <ul className="space-y-3 max-h-[300px] overflow-y-auto pr-2">
//                 {detections.map((det, idx) => (
//                   <li key={idx} className="bg-gray-50 rounded p-2">
//                     <div className="flex justify-between items-center">
//                       <span className="font-medium">{det.class_name}</span>
//                       <span className="text-sm text-gray-600">
//                         {(det.confidence * 100).toFixed(1)}%
//                       </span>
//                     </div>
//                     <div className="w-full bg-gray-200 rounded-full h-2 mt-1">
//                       <div
//                         className="bg-green-500 h-2 rounded-full"
//                         style={{ width: `${det.confidence * 100}%` }}
//                       ></div>
//                     </div>
//                   </li>
//                 ))}
//               </ul>
//             ) : (
//               <p className="text-gray-500 text-center py-8">
//                 No objects detected
//               </p>
//             )}
//           </div>
//         </div>

//         {/* Hidden video & canvas elements */}
//         <video ref={videoRef} autoPlay playsInline className="hidden" />
//         <canvas ref={canvasRef} className="hidden" />
//       </div>
//     </div>
//   );
// }


// "use client";

// import { useEffect, useRef, useState } from "react";
// import io from "socket.io-client";

// export default function EyeCamera() {
//   const videoRef = useRef(null);
//   const canvasRef = useRef(null);
//   const socketRef = useRef(null);

//   const [connected, setConnected] = useState(false);
//   const [isStreaming, setIsStreaming] = useState(false);
//   const [fps, setFps] = useState(5);
//   const [annotatedImage, setAnnotatedImage] = useState(null);
//   const [detections, setDetections] = useState([]);
//   const [error, setError] = useState(null);

//   // 1️⃣ Start Camera (hidden)
//   useEffect(() => {
//     const startCamera = async () => {
//       try {
//         const stream = await navigator.mediaDevices.getUserMedia({
//           video: true,
//           audio: false,
//         });
//         if (videoRef.current) {
//           videoRef.current.srcObject = stream;
//           videoRef.current.onloadedmetadata = () => videoRef.current?.play();
//         }
//       } catch (err) {
//         setError("Camera access denied or not available.");
//       }
//     };
//     startCamera();
//   }, []);

//   // 2️⃣ Socket.IO connection
//   useEffect(() => {
//     const socket = io("http://localhost:5000");
//     socketRef.current = socket;

//     socket.on("connect", () => {
//       console.log("Socket connected");
//       setConnected(true);
//       setError(null);
//     });

//     socket.on("detections", (data) => {
//       if (data.annotated_image) {
//         setAnnotatedImage(data.annotated_image);
//       }
//       if (data.detections) {
//         setDetections(data.detections);
//       }
//     });

//     socket.on("error", (err) => {
//       console.error("Socket error:", err.message);
//       setError(err.message);
//     });

//     socket.on("disconnect", () => {
//       console.log("Socket disconnected");
//       setConnected(false);
//       setIsStreaming(false);
//     });

//     return () => {
//       socket.disconnect();
//     };
//   }, []);

//   // 3️⃣ Frame capture loop (only when streaming)
//   useEffect(() => {
//     if (!connected || !isStreaming) return;

//     const sendFrame = () => {
//       const video = videoRef.current;
//       const canvas = canvasRef.current;
//       if (!video || !canvas) return;
//       if (video.readyState !== 4) {
//         requestAnimationFrame(sendFrame);
//         return;
//       }
//       const ctx = canvas.getContext("2d");
//       canvas.width = video.videoWidth;
//       canvas.height = video.videoHeight;
//       ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
//       const base64 = canvas.toDataURL("image/jpeg", 0.6);

//       socketRef.current?.emit("frame", { image: base64 });

//       setTimeout(sendFrame, 1000 / fps);
//     };

//     sendFrame();
//   }, [connected, isStreaming, fps]);

//   const toggleStreaming = () => {
//     if (!connected) {
//       setError("Not connected to server. Please wait.");
//       return;
//     }
//     setIsStreaming((prev) => !prev);
//   };

//   return (
//     <div className="min-h-screen bg-gray-100 p-6">
//       <div className="max-w-7xl mx-auto">
//         <h1 className="text-4xl font-bold text-center text-gray-800 mb-2">
//           🦷 Dental Tool Detection
//         </h1>
//         <p className="text-center text-gray-600 mb-8">
//           Real‑time YOLO inference with live annotated stream
//         </p>

//         {/* Status & Controls */}
//         <div className="flex flex-wrap items-center justify-between bg-white rounded-lg shadow p-4 mb-6">
//           <div className="flex items-center space-x-4">
//             <div
//               className={`w-3 h-3 rounded-full ${
//                 connected ? "bg-green-500" : "bg-red-500"
//               }`}
//             />
//             <span className="font-medium">
//               {connected ? "Connected" : "Disconnected"}
//             </span>
//           </div>
//           <div className="flex items-center space-x-4">
//             <label className="font-medium">FPS:</label>
//             <input
//               type="range"
//               min="1"
//               max="20"
//               value={fps}
//               onChange={(e) => setFps(Number(e.target.value))}
//               className="w-32"
//               disabled={!connected}
//             />
//             <span className="text-sm text-gray-600">{fps} fps</span>
//           </div>
//           <button
//             onClick={toggleStreaming}
//             disabled={!connected}
//             className={`px-6 py-2 rounded-full font-semibold text-white transition ${
//               !connected
//                 ? "bg-gray-400 cursor-not-allowed"
//                 : isStreaming
//                 ? "bg-red-600 hover:bg-red-700"
//                 : "bg-green-600 hover:bg-green-700"
//             }`}
//           >
//             {isStreaming ? "Stop Detection" : "Start Detection"}
//           </button>
//         </div>

//         {/* Error message */}
//         {error && (
//           <div className="bg-red-100 border border-red-400 text-red-700 px-4 py-3 rounded mb-6">
//             {error}
//           </div>
//         )}

//         {/* Main content: Video feed + Detection panel */}
//         <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
//           {/* Left / Main: Annotated Feed */}
//           <div className="lg:col-span-2 bg-white rounded-lg shadow p-4">
//             <h2 className="text-xl font-semibold mb-3">📹 Annotated Feed</h2>
//             <div className="bg-gray-200 rounded-lg flex items-center justify-center min-h-[400px]">
//               {annotatedImage ? (
//                 <img
//                   src={annotatedImage}
//                   alt="Annotated feed"
//                   className="max-w-full max-h-[400px] rounded"
//                 />
//               ) : (
//                 <p className="text-gray-500">
//                   {isStreaming
//                     ? "Waiting for annotated frames..."
//                     : "Detection not started"}
//                 </p>
//               )}
//             </div>
//           </div>

//           {/* Right: Simplified Detection Panel */}
//           <div className="bg-white rounded-lg shadow p-4">
//             <h2 className="text-xl font-semibold mb-3">🔍 Detections</h2>
//             <div className="mb-4 text-center">
//               <span className="text-gray-600">Total objects:</span>
//               <span className="ml-2 text-2xl font-bold text-blue-600">
//                 {detections.length}
//               </span>
//             </div>
//             {detections.length > 0 ? (
//               <ul className="space-y-2 max-h-[300px] overflow-y-auto pr-2">
//                 {detections.map((det, idx) => (
//                   <li
//                     key={idx}
//                     className="flex justify-between items-center border-b border-gray-200 py-1"
//                   >
//                     <span className="font-medium">{det.class_name}</span>
//                     <span className="text-sm text-gray-600">
//                       {(det.confidence * 100).toFixed(1)}%
//                     </span>
//                   </li>
//                 ))}
//               </ul>
//             ) : (
//               <p className="text-gray-500 text-center py-8">
//                 No objects detected
//               </p>
//             )}
//           </div>
//         </div>

//         {/* Hidden video & canvas elements */}
//         <video ref={videoRef} autoPlay playsInline className="hidden" />
//         <canvas ref={canvasRef} className="hidden" />
//       </div>
//     </div>
//   );
// }