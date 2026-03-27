let stage, layer;
let rectangles = [];
let uploadedFile = null;

let isDrawing = false;
let startX, startY;

// LOAD IMAGE
document.getElementById("imageUpload").addEventListener("change", function(e) {

    uploadedFile = e.target.files[0];

    const url = URL.createObjectURL(uploadedFile);
    const imageObj = new Image();
    imageObj.src = url;

    imageObj.onload = function() {

        document.getElementById("container").innerHTML = "";

        stage = new Konva.Stage({
            container: 'container',
            width: imageObj.width,
            height: imageObj.height
        });

        layer = new Konva.Layer();
        stage.add(layer);

        const image = new Konva.Image({
            image: imageObj
        });

        layer.add(image);

        rectangles = [];
        updateCount();

        stage.on('mousedown', function() {
            isDrawing = true;
            const pos = stage.getPointerPosition();
            startX = pos.x;
            startY = pos.y;

            const rect = new Konva.Rect({
                x: startX,
                y: startY,
                width: 0,
                height: 0,
                stroke: 'red',
                strokeWidth: 2
            });

            rectangles.push(rect);
            layer.add(rect);
        });

        stage.on('mousemove', function() {
            if (!isDrawing) return;

            const pos = stage.getPointerPosition();
            const rect = rectangles[rectangles.length - 1];

            rect.width(pos.x - startX);
            rect.height(pos.y - startY);
            layer.draw();
        });

        stage.on('mouseup', function() {
            isDrawing = false;
            updateCount();
        });

        layer.draw();
    };
});

// UPDATE COUNT
function updateCount() {
    document.getElementById("count").innerText = rectangles.length;
}

// SAVE IMAGE
function uploadImage() {

    const formData = new FormData();
    formData.append("image", uploadedFile);
    formData.append("count", rectangles.length);

    fetch("/upload", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(() => {
        alert("Saved!");
        loadImages();
    });
}

// LOAD GALLERY
function loadImages() {

    fetch("/images")
    .then(res => res.json())
    .then(data => {

        let html = "";

        data.forEach(img => {
            html += `
                <div style="margin-bottom:10px;">
                    <img src="/uploads/${img[1]}" width="100"><br>
                    Expected: ${img[2]}<br>
                    <button onclick="detectImage(${img[0]})">Detect</button>
                </div>
            `;
        });

        document.getElementById("gallery").innerHTML = html;
    });
}

// DETECT
function detectImage(id) {
    fetch(`/detect/${id}`)
    .then(res => res.json())
    .then(data => {
        alert(data.message);
    });
}

// LOAD ON START
window.onload = loadImages;