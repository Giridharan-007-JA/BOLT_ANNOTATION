function loadMachines() {
    fetch("/machines")
    .then(res => res.json())
    .then(data => {

        let options = "";

        data.forEach(m => {
            options += `<option value="${m[1]}">${m[1]}</option>`;
        });

        document.getElementById("machineSelect").innerHTML = options;
    });
}

function detect() {

    const machine = document.getElementById("machineSelect").value;
    const file = document.getElementById("image").files[0];

    const formData = new FormData();
    formData.append("image", file);
    formData.append("machine", machine);

    fetch("/detect-machine", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        document.getElementById("result").innerText = data.message;
    });
}

window.onload = loadMachines;