// const express = require("express");
// const http = require("http");
// const cors = require("cors");
// const { Server } = require("socket.io");
// const { io: ioSocket } = require("socket.io-client");   // Socket.IO client for ML API

// const app = express();
// app.use(cors());

// const server = http.createServer(app);

// // ---------- Socket.IO for frontend ----------
// const io = new Server(server, {
//   cors: {
//     origin: "http://localhost:3000",   // your Next.js frontend
//     methods: ["GET", "POST"]
//   }
// });

// // ---------- Connect to ML API via Socket.IO ----------
// const mlApiSocket = ioSocket("http://localhost:8000", {
//   transports: ["websocket"],           // use WebSocket for lowest latency
//   reconnection: true
// });

// mlApiSocket.on("connect", () => {
//   console.log("✅ Connected to ML API");
// });

// mlApiSocket.on("connect_error", (err) => {
//   console.error("❌ ML API connection error:", err.message);
// });

// mlApiSocket.on("disconnect", (reason) => {
//   console.log("❌ Disconnected from ML API, reason:", reason);
// });

// // Map to match requests with responses
// const pendingRequests = new Map();

// // Listen for detections from ML API
// mlApiSocket.on("detections", (data) => {
//   console.log("🎯 Detections received from ML API for requestId:", data.requestId);
//   const frontendSocketId = pendingRequests.get(data.requestId);
//   if (frontendSocketId) {
//     const frontendSocket = io.sockets.sockets.get(frontendSocketId);
//     if (frontendSocket) {
//       frontendSocket.emit("detections", data );
//     }
//     pendingRequests.delete(data.requestId);
//   }
// });

// // Listen for errors from ML API
// mlApiSocket.on("error", (data) => {
//   console.log("⚠️ Error from ML API:", data.message);
//   if (data.requestId) {
//     const frontendSocketId = pendingRequests.get(data.requestId);
//     if (frontendSocketId) {
//       const frontendSocket = io.sockets.sockets.get(frontendSocketId);
//       if (frontendSocket) {
//         frontendSocket.emit("error", { message: data.message });
//       }
//       pendingRequests.delete(data.requestId);
//     }
//   }
// });

// // ---------- Handle frontend connections ----------
// io.on("connection", (frontendSocket) => {
//   console.log("✅ Frontend connected:", frontendSocket.id);

//   // Listen for frames from the frontend
//   frontendSocket.on("frame", (data) => {
//     console.log("📸 Frame received from frontend, forwarding to ML API");
//     // Create a unique request ID to match the response
//     const requestId = `${Date.now()}-${Math.random().toString(36)}`;

//     // Store mapping: requestId -> frontend socket id
//     pendingRequests.set(requestId, frontendSocket.id);

//     // Forward the frame to ML API with the requestId
//     mlApiSocket.emit("frame", {
//       image: data.image,
//       requestId: requestId
//     });
//   });

//   frontendSocket.on("disconnect", () => {
//     console.log("❌ Frontend disconnected:", frontendSocket.id);
//     // Clean up any pending requests for this socket
//     for (const [reqId, socketId] of pendingRequests.entries()) {
//       if (socketId === frontendSocket.id) {
//         pendingRequests.delete(reqId);
//       }
//     }
//   });
// });

// app.get("/", (_, res) => res.send("Socket.IO proxy running"));

// server.listen(5000, () => {
//   console.log("🚀 Express backend running on http://localhost:5000");
// });


const express = require("express");
const http = require("http");
const cors = require("cors");
const { Server } = require("socket.io");
const { io: ioSocket } = require("socket.io-client");

const app = express();
app.use(cors());

const server = http.createServer(app);

// ---------- Socket.IO for frontend ----------
const io = new Server(server, {
  cors: {
    origin: "http://localhost:3000",
    methods: ["GET", "POST"]
  }
});

// ---------- Connect to ML API via Socket.IO ----------
const mlApiSocket = ioSocket("http://localhost:8000", {
  transports: ["websocket"],
  reconnection: true
});

mlApiSocket.on("connect", () => {
  console.log("✅ Connected to ML API");
});

mlApiSocket.on("connect_error", (err) => {
  console.error("❌ ML API connection error:", err.message);
});

mlApiSocket.on("disconnect", (reason) => {
  console.log("❌ Disconnected from ML API, reason:", reason);
});

// Map to match requests with responses
const pendingRequests = new Map();

// Listen for detections from ML API
mlApiSocket.on("detections", (data) => {
  console.log("🎯 Detections received from ML API for requestId:", data.requestId);
  const frontendSocketId = pendingRequests.get(data.requestId);
  if (frontendSocketId) {
    const frontendSocket = io.sockets.sockets.get(frontendSocketId);
    if (frontendSocket) {
      frontendSocket.emit("detections", data); // send full data (annotated_image + detections)
    }
    pendingRequests.delete(data.requestId);
  }
});

// Listen for errors from ML API
mlApiSocket.on("error", (data) => {
  console.log("⚠️ Error from ML API:", data.message);
  if (data.requestId) {
    const frontendSocketId = pendingRequests.get(data.requestId);
    if (frontendSocketId) {
      const frontendSocket = io.sockets.sockets.get(frontendSocketId);
      if (frontendSocket) {
        frontendSocket.emit("error", { message: data.message });
      }
      pendingRequests.delete(data.requestId);
    }
  }
});

// ---------- Handle frontend connections (single handler) ----------
io.on("connection", (frontendSocket) => {
  console.log("✅ Frontend connected:", frontendSocket.id);

  // Listen for frames from the frontend
  frontendSocket.on("frame", (data) => {
    console.log("📸 Frame received from frontend, forwarding to ML API");

    let imageBase64;

    // Check if data is a binary buffer (from canvas.toBlob)
    if (Buffer.isBuffer(data)) {
      imageBase64 = data.toString("base64");
    } else if (typeof data === "object" && data.image) {
      // Fallback for JSON‑encoded frames (not used in current setup)
      imageBase64 = data.image.replace(/^data:image\/\w+;base64,/, "");
    } else {
      console.error("Unknown frame format");
      return;
    }

    const requestId = `${Date.now()}-${Math.random().toString(36)}`;
    pendingRequests.set(requestId, frontendSocket.id);

    mlApiSocket.emit("frame", {
      image: imageBase64,
      requestId: requestId,
    });
  });

  frontendSocket.on("disconnect", () => {
    console.log("❌ Frontend disconnected:", frontendSocket.id);
    // Clean up any pending requests for this socket
    for (const [reqId, socketId] of pendingRequests.entries()) {
      if (socketId === frontendSocket.id) {
        pendingRequests.delete(reqId);
      }
    }
  });
});

app.get("/", (_, res) => res.send("Socket.IO proxy running"));

server.listen(5000, () => {
  console.log("🚀 Express backend running on http://localhost:5000");
});