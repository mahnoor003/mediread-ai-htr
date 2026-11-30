const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
let strokes = [];
let currentStroke = [];

// Draw and capture strokes
canvas.addEventListener('pointerdown', e => {
    currentStroke = [{x: e.offsetX, y: e.offsetY}];
    ctx.beginPath();
    ctx.moveTo(e.offsetX, e.offsetY);
});

canvas.addEventListener('pointermove', e => {
    if (e.pressure > 0) {
        currentStroke.push({x: e.offsetX, y: e.offsetY});
        ctx.lineTo(e.offsetX, e.offsetY);
        ctx.stroke();
    }
});

canvas.addEventListener('pointerup', () => {
    strokes.push(currentStroke);
    currentStroke = [];
    sendStrokes();
});

// Normalize strokes to 0-1
function normalizeStrokes(strokes) {
    const w = canvas.width;
    const h = canvas.height;
    return strokes.map(stroke =>
        stroke.map(p => ({x: p.x / w, y: p.y / h}))
    );
}

// Send strokes to backend
async function sendStrokes() {
    const normalized = normalizeStrokes(strokes);
    try {
        const res = await fetch('http://127.0.0.1:5000/predict', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({strokes: normalized})
        });
        const data = await res.json();
        document.getElementById('output').innerText = "Prediction: " + data.text;
    } catch(err) {
        console.error("Error sending strokes:", err);
    }
}
