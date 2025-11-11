const videoElement = document.getElementById('input_video');
const outputDiv = document.getElementById('output');
const letraSelect = document.getElementById('letra');
const contador = document.getElementById('contador');
const textoDetectado = document.getElementById('textoDetectado');

let model;
let dataset = [];
let letrasClases = [];
let letraActual = "";
let ultimaLandmarks = null;

function getLandmarksArray(landmarks) {
  if (!landmarks) return null;
  return landmarks.flatMap(p => [p.x, p.y, p.z]);
}

function detectarSeña(landmarks) {
  const input = getLandmarksArray(landmarks);
  if (!input || !model || !window.letrasClases) return;
  const tensor = tf.tensor2d([input]);
  const prediction = model.predict(tensor);
  prediction.array().then(arr => {
    const result = arr[0];
    const index = result.indexOf(Math.max(...result));
    letraActual = window.letrasClases[index];
    outputDiv.innerText = `Letra detectada: ${letraActual}`;
  });
  tensor.dispose();
}

function grabarEjemplo() {
  if (!ultimaLandmarks) {
    alert('No se ha detectado una mano. Asegúrate de que tu mano esté visible en la cámara.');
    return;
  }
  const letra = letraSelect.value;
  if (!letra) {
    alert('Selecciona una letra primero.');
    return;
  }
  const entrada = getLandmarksArray(ultimaLandmarks);
  if (entrada) {
    dataset.push([letra, ...entrada]);
    contador.innerText = `Ejemplos grabados: ${dataset.length}`;
    outputDiv.innerText = `Ejemplo de "${letra}" grabado.`;
  }
}

async function entrenarModeloLocal() {
  if (dataset.length === 0) {
    alert("No hay datos grabados para entrenar.");
    return;
  }

  const letras = dataset.map(d => d[0]);
  const entradas = dataset.map(d => d.slice(1));
  const clases = [...new Set(letras)];

  const xs = tf.tensor2d(entradas);
  const ys = tf.tensor2d(letras.map(l => {
    const index = clases.indexOf(l);
    return Array(clases.length).fill(0).map((_, i) => i === index ? 1 : 0);
  }));

  model = tf.sequential();
  model.add(tf.layers.dense({inputShape: [63], units: 64, activation: 'relu'}));
  model.add(tf.layers.dense({units: 32, activation: 'relu'}));
  model.add(tf.layers.dense({units: clases.length, activation: 'softmax'}));
  model.compile({loss: 'categoricalCrossentropy', optimizer: 'adam', metrics: ['accuracy']});

  outputDiv.innerText = "Iniciando entrenamiento del modelo local...";
  await model.fit(xs, ys, {
    epochs: 20,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        outputDiv.innerText = `Entrenando... Epoch ${epoch + 1} - Loss: ${logs.loss.toFixed(4)} - Accuracy: ${(logs.acc * 100).toFixed(2)}%`;
      },
      onTrainEnd: () => {
        outputDiv.innerText = "Modelo entrenado con ejemplos locales. Listo para detectar.";
        window.letrasClases = clases;
        xs.dispose();
        ys.dispose();
      }
    }
  });
}

function descargarDatos() {
  if (dataset.length === 0) {
    alert('No hay datos para descargar.');
    return;
  }
  let csv = "letra," + Array.from({length: 63}, (_, i) => `v${i}`).join(',') + "\n";
  dataset.forEach(fila => {
    csv += fila.join(',') + "\n";
  });
  const blob = new Blob([csv], {type: 'text/csv'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'datos_senas_abecedario.csv';
  a.click();
  URL.revokeObjectURL(url);
}

document.getElementById('csvUploader').addEventListener('change', leerCSV, false);

function leerCSV(event) {
  const file = event.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = function(e) {
    const contenido = e.target.result;
    const lineas = contenido.split('\n').filter(line => line.trim() !== '');
    //const cabecera = lineas.shift(); // Descartar cabecera
    const letras = [];
    const entradas = [];
    dataset = []; // Limpiar dataset actual para usar los del CSV

    for (let i = 1; i < lineas.length; i++) { // Empezar desde la segunda línea (después de la cabecera)
      const linea = lineas[i];
      const partes = linea.split(',');
      const letra = partes[0];
      const valores = partes.slice(1).map(Number);
      if (valores.length === 63) {
        letras.push(letra);
        entradas.push(valores);
        dataset.push([letra, ...valores]); // Actualizar el dataset local también
      }
    }
    contador.innerText = `Ejemplos grabados: ${dataset.length} (importados)`;


    const clases = [...new Set(letras)];
    const targets = letras.map(l => {
      const index = clases.indexOf(l);
      return Array(clases.length).fill(0).map((_, i) => i === index ? 1 : 0);
    });

    const xs = tf.tensor2d(entradas);
    const ys = tf.tensor2d(targets);

    entrenarConDatos(xs, ys, clases);
  };
  reader.readAsText(file);
}

async function entrenarConDatos(xs, ys, clases) {
  model = tf.sequential();
  model.add(tf.layers.dense({inputShape: [63], units: 64, activation: 'relu'}));
  model.add(tf.layers.dense({units: 32, activation: 'relu'}));
  model.add(tf.layers.dense({units: clases.length, activation: 'softmax'}));
  model.compile({loss: 'categoricalCrossentropy', optimizer: 'adam', metrics: ['accuracy']});

  outputDiv.innerText = "Iniciando entrenamiento del modelo con CSV...";
  await model.fit(xs, ys, {
    epochs: 20,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        outputDiv.innerText = `Entrenando... Epoch ${epoch + 1} - Loss: ${logs.loss.toFixed(4)} - Accuracy: ${(logs.acc * 100).toFixed(2)}%`;
      },
      onTrainEnd: () => {
        outputDiv.innerText = "Modelo entrenado con CSV. Listo para detectar.";
        window.letrasClases = clases;
        xs.dispose();
        ys.dispose();
      }
    }
  });
}

const hands = new Hands({locateFile: file => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`});
hands.setOptions({
  maxNumHands: 1,
  modelComplexity: 1,
  minDetectionConfidence: 0.7,
  minTrackingConfidence: 0.5
});
hands.onResults(results => {
  if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
    ultimaLandmarks = results.multiHandLandmarks[0];
    detectarSeña(ultimaLandmarks);
  } else {
    ultimaLandmarks = null; // Resetear si no hay mano
    outputDiv.innerText = 'Esperando seña...';
    letraActual = ""; // Limpiar letra actual si no hay mano
  }
});

async function iniciarCamara() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    videoElement.srcObject = stream;

    const camera = new Camera(videoElement, {
      onFrame: async () => {
        await hands.send({image: videoElement});
      },
      width: 640,
      height: 480
    });
    camera.start();
  } catch (error) {
    outputDiv.innerText = 'Error al acceder a la cámara: ' + error.message;
    console.error('Failed to access the camera:', error);
  }
}

iniciarCamara();

function agregarEspacio() {
  textoDetectado.innerText += " ";
}

function borrarUltimaLetra() {
  textoDetectado.innerText = textoDetectado.innerText.slice(0, -1);
}

function borrarTodo() {
  textoDetectado.innerText = "";
}

let autoEscritura = false;
let intervaloAutoEscritura;

function toggleAutoEscritura() {
  autoEscritura = !autoEscritura;
  const btn = document.querySelector('button[onclick="toggleAutoEscritura()"]');
  if (autoEscritura) {
    btn.innerText = "Detener auto-escritura";
    // Solo añadir si hay una letra detectada y no es un espacio vacío
    intervaloAutoEscritura = setInterval(() => {
      if (letraActual && letraActual.length === 1 && letraActual !== ' ') { // Asegura que sea una letra válida
        textoDetectado.innerText += letraActual;
      }
    }, 500); // Intervalo un poco más largo para evitar escritura excesiva
  } else {
    clearInterval(intervaloAutoEscritura);
    btn.innerText = "Iniciar auto-escritura";
  }
}