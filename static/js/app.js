// static/js/app.js
// Expected HTML element IDs (ensure your index.html has these):
// fileInput, uploadBtn, dropZone, previewImg, startCamBtn, stopCamBtn, captureBtn,
// videoStream, resultPred, resultProbs, debugOutput, clearBtn

(function () {
  // DOM refs
  var fileInput = document.getElementById('fileInput');
  var uploadBtn = document.getElementById('uploadBtn');
  var dropZone = document.getElementById('dropZone');
  var previewImg = document.getElementById('previewImg');
  var startCamBtn = document.getElementById('startCamBtn');
  var stopCamBtn = document.getElementById('stopCamBtn');
  var captureBtn = document.getElementById('captureBtn');
  var video = document.getElementById('videoStream');
  var resultPred = document.getElementById('resultPred');
  var resultProbs = document.getElementById('resultProbs');
  var debugOutput = document.getElementById('debugOutput');
  var clearBtn = document.getElementById('clearBtn');

  var streamRef = null;

  // utility: show preview from file/blob
  function showPreview(fileOrUrl) {
    if (!previewImg) return;
    if (typeof fileOrUrl === 'string') {
      previewImg.src = fileOrUrl;
    } else {
      var url = URL.createObjectURL(fileOrUrl);
      previewImg.src = url;
      // revoke object URL after image loads to free memory
      previewImg.onload = function () {
        URL.revokeObjectURL(url);
      };
    }
  }

  // utility: display results
  function showResult(json) {
    if (!resultPred) return;
    if (json.error) {
      resultPred.textContent = 'Error: ' + json.error;
      resultProbs.textContent = '';
      debugOutput.textContent = '';
      return;
    }
    var pred = json.pred;
    var probs = json.probs || [];
    var dbg = json.debug || {};

    resultPred.textContent = 'Predicted: ' + pred;
    // format probs nicely
    resultProbs.textContent = 'Probabilities: ' + probs.map(function (p, i) {
      return i + ':' + (Math.round(p * 1000) / 1000);
    }).join('  ');
    debugOutput.textContent = JSON.stringify(dbg, null, 2);
  }

  // send image file/blob to /predict
  function sendToServer(file) {
    // small UI feedback
    resultPred.textContent = 'Predicting...';
    resultProbs.textContent = '';
    debugOutput.textContent = '';

    var fd = new FormData();
    fd.append('image', file, 'upload.jpg');

    fetch('/predict', {
      method: 'POST',
      body: fd
    }).then(function (res) {
      return res.json();
    }).then(function (json) {
      showResult(json);
    }).catch(function (err) {
      resultPred.textContent = 'Network/Server error';
      resultProbs.textContent = '';
      debugOutput.textContent = String(err);
      console.error('predict error', err);
    });
  }

  // Handle file chosen by user
  function handleFile(file) {
    if (!file) return;
    showPreview(file);
    // optionally wait a fraction before calling server to let preview appear
    setTimeout(function () {
      sendToServer(file);
    }, 120);
  }

  // File input change
  if (fileInput) {
    fileInput.addEventListener('change', function (e) {
      var f = e.target.files && e.target.files[0];
      if (f) handleFile(f);
    });
  }

  // Upload button triggers file input
  if (uploadBtn) {
    uploadBtn.addEventListener('click', function () {
      if (fileInput) fileInput.click();
    });
  }

  // Drag & drop
  if (dropZone) {
    dropZone.addEventListener('dragover', function (e) {
      e.preventDefault();
      dropZone.classList.add('dragover');
    });
    dropZone.addEventListener('dragleave', function (e) {
      dropZone.classList.remove('dragover');
    });
    dropZone.addEventListener('drop', function (e) {
      e.preventDefault();
      dropZone.classList.remove('dragover');
      var dt = e.dataTransfer;
      var f = dt && dt.files && dt.files[0];
      if (f) handleFile(f);
    });
  }

  // Camera: start
  if (startCamBtn) {
    startCamBtn.addEventListener('click', function () {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        alert('Camera API not supported in this browser');
        return;
      }
      var constraints = { video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false };
      navigator.mediaDevices.getUserMedia(constraints).then(function (s) {
        streamRef = s;
        video.srcObject = s;
        video.play();
        // show/hide UI as needed
        video.style.display = 'block';
      }).catch(function (err) {
        console.error('camera error', err);
        alert('Unable to access camera: ' + err.message);
      });
    });
  }

  // Camera: stop
  if (stopCamBtn) {
    stopCamBtn.addEventListener('click', function () {
      if (streamRef) {
        streamRef.getTracks().forEach(function (t) { t.stop(); });
        streamRef = null;
      }
      video.pause();
      video.srcObject = null;
      video.style.display = 'none';
    });
  }

  // Capture from camera
  if (captureBtn) {
    captureBtn.addEventListener('click', function () {
      if (!video || !streamRef) {
        alert('Camera not active');
        return;
      }
      // draw current frame to canvas, then convert to blob
      var w = video.videoWidth || 640;
      var h = video.videoHeight || 480;
      var canvas = document.createElement('canvas');
      // keep aspect ratio — server will preprocess and resize to 28x28
      canvas.width = w;
      canvas.height = h;
      var ctx = canvas.getContext('2d');
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      // optionally show preview
      canvas.toBlob(function (blob) {
        if (!blob) {
          alert('Capture failed');
          return;
        }
        showPreview(URL.createObjectURL(blob));
        // send blob to server
        sendToServer(blob);
      }, 'image/jpeg', 0.9);
    });
  }

  // Clear UI
  if (clearBtn) {
    clearBtn.addEventListener('click', function () {
      if (previewImg) previewImg.src = '';
      if (resultPred) resultPred.textContent = '';
      if (resultProbs) resultProbs.textContent = '';
      if (debugOutput) debugOutput.textContent = '';
    });
  }

  // Initialize small visual state
  if (video) video.style.display = 'none';
})();