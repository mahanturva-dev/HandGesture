const video = document.getElementById("video");
const result = document.getElementById("result");
const targetText = document.getElementById("target");

let targetGesture = null;

function setTarget(g) {
    targetGesture = g.trim().toLowerCase();
    targetText.innerText = g;
}

async function start() {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;

    video.onloadedmetadata = () => {
        setInterval(captureFrame, 300);
    };
}

async function captureFrame() {

    if (!targetGesture) {
        result.innerText = "Select a gesture first";
        result.className = "";
        return;
    }

    if (video.videoWidth === 0) return;

    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0);

    canvas.toBlob(async (blob) => {

        if (!blob) return;

        const formData = new FormData();
        formData.append("frame", blob, "frame.jpg");

        try {
            const res = await fetch("http://127.0.0.1:5000/predict", {
                method: "POST",
                body: formData
            });

            const data = await res.json();

            const predicted = data.gesture.trim().toLowerCase();
            const icon = data.gesture_icon;

            if (predicted === targetGesture) {
                result.innerHTML = `Correct ✔<br>${icon} ${data.gesture}`;
                result.className = "correct";
            } else {
                result.innerHTML = `Wrong ✖<br>${icon} ${data.gesture}`;
                result.className = "wrong";
            }

        } catch (err) {
            console.error("API error:", err);
        }

    }, "image/jpeg", 0.8);
}

window.onload = start;