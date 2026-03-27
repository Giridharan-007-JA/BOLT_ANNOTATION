let stage, layer;
let rectangles = [];
let mode = "draw";
let uploadedFile = null;

let isDrawing = false;
let startX, startY;

function setMode(m) { mode = m; }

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

        const image = new Konva.Image({ image: imageObj });
        layer.add(image);

        rectangles = [];
        updateCount();

        stage.on('mousedown', function(e) {

            const pos = stage.getPointerPosition();

            if (mode === "draw") {
                isDrawing = true;
                startX = pos.x;
                startY = pos.y;

                const rect = new Konva.Rect({
                    x: startX,
                    y: startY,
                    width: 0,
                    height: 0,
                    stroke: 'lime',
                    strokeWidth: 2
                });

                rectangles.push(rect);
                layer.add(rect);
            }

            if (mode === "delete") {
                if (e.target.className === "Rect") {
                    e.target.destroy();
                    rectangles = rectangles.filter(r => r !== e.target);
                    layer.draw();
                    updateCount();
                }
            }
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

function updateCount() {
    document.getElementById("count").innerText = rectangles.length;
}

function clearBoxes() {
    rectangles.forEach(r => r.destroy());
    rectangles = [];
    layer.draw();
    updateCount();
}

function saveAnnotation() {

    const machine = document.getElementById("machineName").value;

    if (!machine) {
        alert("Enter machine name");
        return;
    }

    const formData = new FormData();
    formData.append("image", uploadedFile);
    formData.append("count", rectangles.length);
    formData.append("machine", machine);

    fetch("/save-machine", {
        method: "POST",
        body: formData
    })
    .then(() => alert("Machine saved!"));
}