<DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <title>Monitor de Somnolencia y Alcohol</title>
  <style>
    body {
      font-family: Arial, sans-serif;
      background: #111;
      color: #eee;
      margin: 0;
      padding: 0;
    }
    header {
      padding: 16px;
      background: #222;
      text-align: center;
    }
    main {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      padding: 16px;
      gap: 16px;
    }
    .card {
      background: #222;
      padding: 16px;
      border-radius: 8px;
      min-width: 260px;
    }
    .card h2 {
      margin-top: 0;
    }
    .alerta {
      color: #ff5555;
      font-weight: bold;
      margin-top: 8px;
    }
    .suave {
      color: #ffcc00;
      font-weight: bold;
    }
    .grave {
      color: #ff5555;
      font-weight: bold;
    }
    .label {
      color: #aaa;
    }
  </style>
</head>
<body>
  <header>
    <h1>Monitor de Somnolencia y Alcohol</h1>
  </header>

  <main>
    <div class="card">
      <h2>Somnolencia</h2>
      <p><span class="label">Tiempo:</span> <span id="t_label">00:00</span></p>
      <p><span class="label">DRI:</span> <span id="dri">0.00</span></p>
      <p><span class="label">PERCLOS:</span> <span id="perclos">0.00</span></p>
      <p><span class="label">Parpadeos prolongados (ventana):</span> <span id="long_blinks">0</span></p>
      <p><span class="label">Cabeceos (ventana):</span> <span id="nods">0</span></p>
      <p><span class="label">Bostezos (ventana):</span> <span id="yawns">0</span></p>
      <p><span class="label">Estado:</span> <span id="som_state">ninguna</span></p>
      <p class="label">Conteos totales:</p>
      <p>Parpadeos: <span id="blink_count">0</span> |
         Bostezos: <span id="yawn_count">0</span> |
         Cabeceos: <span id="nod_count">0</span></p>
    </div>

    <div class="card">
      <h2>Alcohol</h2>
      <p><span class="label">%BAC:</span> <span id="bac">--</span></p>
      <p><span class="label">mg/L:</span> <span id="mgL">--</span></p>
      <p class="alerta" id="alc_alert"></p>
    </div>
  </main>

  <script>
    const tLabelSpan     = document.getElementById("t_label");
    const driSpan        = document.getElementById("dri");
    const perclosSpan    = document.getElementById("perclos");
    const longBlinksSpan = document.getElementById("long_blinks");
    const nodsSpan       = document.getElementById("nods");
    const yawnsSpan      = document.getElementById("yawns");
    const somStateSpan   = document.getElementById("som_state");

    const blinkCountSpan = document.getElementById("blink_count");
    const yawnCountSpan  = document.getElementById("yawn_count");
    const nodCountSpan   = document.getElementById("nod_count");

    const bacSpan        = document.getElementById("bac");
    const mgLSpan        = document.getElementById("mgL");
    const alcAlertP      = document.getElementById("alc_alert");

    async function refreshState() {
      try {
        const resp = await fetch("/state");
        if (resp.ok) {
          console.error("Error HTTP en /state:", resp.status);
          return;
        }
        const data = await resp.json();

        tLabelSpan.textContent  = data.t_label || "00:00";
        driSpan.textContent     = (data.dri  0).toFixed(2);
        perclosSpan.textContent = (data.perclos  0).toFixed(2);

        longBlinksSpan.textContent = data.long_blinks_window  0;
        nodsSpan.textContent       = data.nods_window  0;
        yawnsSpan.textContent      = data.yawns_window  0;

        blinkCountSpan.textContent = data.blink_count  0;
        yawnCountSpan.textContent  = data.yawn_count  0;
        nodCountSpan.textContent   = data.nod_count  0;

        const level = data.somnolence_level || "ninguna";
        somStateSpan.textContent = level;
        somStateSpan.className = "";
        if (level === "suave") somStateSpan.classList.add("suave");
        if (level === "grave") somStateSpan.classList.add("grave");

        if (data.alcohol_bac != null) {
          bacSpan.textContent = data.alcohol_bac.toFixed(3) + " %";
        } else {
          bacSpan.textContent = "--";
        }

        if (data.alcohol_mgL != null) {
          mgLSpan.textContent = data.alcohol_mgL.toFixed(3);
        } else {
          mgLSpan.textContent = "--";
        }

        if (data.alcohol_alert) {
          alcAlertP.textContent = "ALERTA: alcohol por encima del umbral";
        } else {
          alcAlertP.textContent = "";
        }

      } catch (err) {
        console.error("Error al refrescar /state:", err);
      }
    }

    // Actualizar cada 1 segundo
    setInterval(refreshState, 1000);
    // Llamada inicial
    refreshState();
  </script>
</body>
</html>
