"""Live phone sensors and activity prediction.

The sensors are read by JavaScript in the phone's browser, because Python on the
computer cannot reach them. While recording, the last few seconds of readings are
sent to Python for prediction. When a recording is stopped, a summary is sent too.
No values are simulated.
"""
import streamlit as st

from live_predict import predict

HTML = """
<p class="note">Keep this screen on and in front while recording.
Start begins a new recording.</p>
<div class="controls">
  <button id="start">Start</button>
  <button id="stop" disabled>Stop</button>
  <button id="reset">Reset</button>
  <button id="export" disabled>Export CSV</button>
  <button id="calibrate" disabled>Calibrate standing</button>
  <label>Requested rate
    <select id="rate"><option value="60">60 Hz</option><option value="50">50 Hz</option></select>
  </label>
</div>
<p id="state" role="status">Not started.</p>
<p class="note" id="calibration"></p>
<div id="prediction" aria-live="polite">
  <div id="activity">No prediction</div>
  <div id="detail">Press Start.</div>
  <div id="warning"></div>
</div>
<div id="sensors"></div>
<h4>Events</h4>
<ul id="log"></ul>
"""

CSS = """
:host { color: var(--st-text-color); font-family: var(--st-font); }
.controls { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; }
button, select { font: inherit; color: inherit; background: var(--st-background-color);
  border: 1px solid var(--st-border-color); border-radius: .5rem; padding: .6rem 1rem; }
button:disabled { opacity: .4; }
.sensor { border-top: 1px solid var(--st-border-color); padding: .75rem 0; }
.sensor h4 { margin: 0 0 .25rem; }
#prediction { border: 1px solid var(--st-border-color); border-radius: .5rem;
  padding: .75rem 1rem; margin-bottom: 1rem; }
#activity { font-size: 1.75rem; font-weight: 700; overflow-wrap: anywhere; }
#detail { font-size: .875rem; }
#warning { font-size: .875rem; font-weight: 700; margin-top: .5rem; }
.xyz { display: flex; gap: 1rem; font-size: 1.25rem; font-variant-numeric: tabular-nums; }
.xyz span { min-width: 6rem; }
.info, .note, #log { font-size: .875rem; overflow-wrap: anywhere; }
"""

JS = """
const SENSORS = [
  ["accelerometer_with_gravity", "Accelerometer", "Accelerometer (includes gravity)", "m/s^2", "accelerometer"],
  ["linear_acceleration", "LinearAccelerationSensor", "Linear acceleration (gravity removed)", "m/s^2", "accelerometer"],
  ["gyroscope", "Gyroscope", "Gyroscope", "rad/s", "gyroscope"],
];
const MAX_ROWS = 60000;
const STALL_MS = 500;
const HISTORY_MS = 8000;     // readings kept for prediction
const WARMUP_MS = 5700;      // 3 s for the filters plus one 2.56 s window
const SEND_EVERY_MS = 1280;  // half a window

export default function ({ parentElement, setStateValue, data: reply }) {
  if (parentElement.showPrediction) {          // keep the recording across reruns
    parentElement.showPrediction(reply);
    return;
  }

  const $ = (id) => parentElement.querySelector("#" + id);
  let data = {}, rows = [], events = [], running = false, full = false, startedAt = 0;
  let buffer = { acc: [], gyro: [] }, seq = 0, validFrom = 1, shown = 0;
  let waiting = false, sentAt = 0, lastActivity = null;
  let stand = null, calibrateAt = null;   // standing gravity, and when to measure it
  const BUFFERED = { accelerometer_with_gravity: "acc", gyroscope: "gyro" };

  // Sensor timestamps do not start at page load on every phone, so the offset is measured.
  let clockOffset = null;
  const clock = (t) => new Date(clockOffset + t).toISOString();
  const log = (text) => {
    events.unshift(new Date().toLocaleTimeString() + "  " + text);
    events = events.slice(0, 30);
  };
  const median = (a) => a.length ? [...a].sort((p, q) => p - q)[a.length >> 1] : 0;

  function fresh(status) {
    return { status, permission: "not checked", sensor: null, n: 0, missing: 0,
             irregular: 0, stalls: 0, stalled: false, first: null, last: null,
             arrived: 0, gaps: [], recent: [], maxGap: 0, minGap: Infinity, value: null };
  }

  function setPrediction(activity, detail, warning = "") {
    $("activity").textContent = activity;
    $("detail").textContent = detail;
    $("warning").textContent = warning;
  }

  // Throw away buffered readings and any answer still on its way.
  function restartWarmup() {
    buffer = { acc: [], gyro: [] };
    validFrom = seq + 1;
    waiting = false;
    sentAt = 0;
  }

  const span = (a) => a.length > 1 ? a[a.length - 1][0] - a[0][0] : 0;

  // Measures gravity over the last 3 s of a countdown, so the tap does not disturb it.
  function calibrateIfDue() {
    if (calibrateAt === null) return;
    const left = calibrateAt - performance.now();
    if (left > 0) {
      $("calibration").textContent = "Stand straight and still: " + Math.ceil(left / 1000) + " s";
      return;
    }
    calibrateAt = null;
    const recent = (list) => list.filter((r) => list[list.length - 1][0] - r[0] <= 3000);
    const acc = recent(buffer.acc), gyro = recent(buffer.gyro);
    const failed = (why) => {
      $("calibration").textContent = "Not calibrated: " + why + " Press Calibrate standing again.";
    };
    if (span(acc) < 2500 || span(gyro) < 2500) return failed("not enough readings.");
    const mean = [1, 2, 3].map((i) => acc.reduce((s, r) => s + r[i], 0) / acc.length);
    const spread = [1, 2, 3].map((i) =>
      Math.sqrt(acc.reduce((s, r) => s + (r[i] - mean[i - 1]) ** 2, 0) / acc.length));
    const turning = Math.sqrt(gyro.reduce((s, r) => s + r[1] ** 2 + r[2] ** 2 + r[3] ** 2, 0)
      / gyro.length);
    if (Math.max(...spread) > 0.6 || turning > 0.4) return failed("you were moving.");
    if (mean[0] < 7) return failed("the phone is not sideways with the right edge up.");
    stand = mean;
    validFrom = seq + 1;          // ignore answers computed without the calibration
    waiting = false;
    $("calibration").textContent = "Standing calibrated.";
    log("Standing calibrated");
  }

  function sendIfReady() {
    if (!running) return;
    const ready = Math.min(span(buffer.acc), span(buffer.gyro));
    if (SENSORS.some(([key]) => key in BUFFERED && data[key].stalled)) {
      restartWarmup();
      setPrediction("No prediction", "Sensor readings stopped. Waiting for them to return.");
      return;
    }
    if (ready < WARMUP_MS) {
      setPrediction("Warming up", Math.max(0, Math.ceil((WARMUP_MS - ready) / 1000)) + " s to go");
      return;
    }
    const now = performance.now();
    if (now - sentAt < SEND_EVERY_MS || (waiting && now - sentAt < 5000)) return;
    sentAt = now;
    waiting = true;
    setStateValue("buffer", { seq: ++seq, acc: buffer.acc, gyro: buffer.gyro, stand });
  }

  parentElement.showPrediction = (p) => {
    if (!p || !running || p.seq < validFrom || p.seq <= shown) return;
    shown = p.seq;
    waiting = false;
    if (p.error) {
      setPrediction("No prediction", p.error);
      return;
    }
    const percent = (v) => Math.round(v * 100) + "%";
    const [best, ...others] = p.top;
    setPrediction(best[0], "Model probability " + percent(best[1]) + ". Next: "
      + others.map(([name, v]) => name + " " + percent(v)).join(", "), p.warning || "");
    if (best[0] !== lastActivity) {
      lastActivity = best[0];
      log("Prediction: " + best[0] + " (" + percent(best[1]) + ")");
    }
  };

  function clear() {
    restartWarmup();
    lastActivity = null;
    stand = calibrateAt = null;
    $("calibration").textContent = "";
    rows = []; events = []; full = false; clockOffset = null;
    for (const [key, cls] of SENSORS) {
      data[key] = fresh(cls in window ? "Ready" : "Not supported by this browser");
    }
  }

  function onReading(key, unit) {
    const d = data[key], s = d.sensor, t = s.timestamp;
    if (d.last !== null && t <= d.last) return;
    if (clockOffset === null) clockOffset = Date.now() - t;
    if ([s.x, s.y, s.z].some((v) => v === null || v === undefined)) { d.missing++; return; }
    if (d.last !== null) {
      const gap = t - d.last;
      if (d.gaps.length >= 10 && gap > 1.5 * median(d.gaps)) d.irregular++;
      d.gaps.push(gap);
      if (d.gaps.length > 100) d.gaps.shift();
      d.maxGap = Math.max(d.maxGap, gap);
      d.minGap = Math.min(d.minGap, gap);
    } else {
      d.first = t;
    }
    if (d.stalled) {
      log(key + ": readings resumed after " + ((t - d.last) / 1000).toFixed(1) + " s");
      d.stalled = false;
    }
    if (key in BUFFERED) {
      if (d.last !== null && t - d.last > STALL_MS) restartWarmup();
      const list = buffer[BUFFERED[key]];
      list.push([+t.toFixed(1), s.x, s.y, s.z]);
      while (t - list[0][0] > HISTORY_MS) list.shift();
    }
    d.last = t; d.arrived = performance.now(); d.n++;
    d.status = "Receiving";
    d.value = [s.x, s.y, s.z];
    d.recent.push(t);
    while (t - d.recent[0] > 2000) d.recent.shift();
    if (rows.length < MAX_ROWS) {
      rows.push([clock(t), t.toFixed(2), key, s.x, s.y, s.z, unit]);
    } else if (!full) {
      full = true;
      log("Recording limit reached. Later readings are shown but not saved.");
    }
  }

  async function startSensor([key, cls, , unit, permission]) {
    const d = data[key];
    if (!(cls in window)) return;
    try {
      const result = await navigator.permissions.query({ name: permission });
      d.permission = result.state;
    } catch (e) {
      d.permission = "cannot be queried";
    }
    if (!running) return;
    try {
      d.sensor = new window[cls]({ frequency: Number($("rate").value), referenceFrame: "device" });
      d.sensor.onreading = () => onReading(key, unit);
      d.sensor.onerror = (event) => {
        const name = event.error.name;
        d.status = name === "NotAllowedError"
          ? "Blocked. In Chrome, allow Motion sensors for this site, then press Start."
          : name === "NotReadableError"
          ? "Unavailable: the phone did not provide this sensor."
          : "Error: " + name + " " + event.error.message;
        log(key + ": " + d.status);
      };
      d.status = "Starting, no readings yet";
      d.sensor.start();
    } catch (e) {
      d.status = "Could not start: " + e.name + " " + e.message;
      log(key + ": " + d.status);
    }
  }

  function summary() {
    return SENSORS.map(([key]) => {
      const d = data[key], seconds = d.n > 1 ? (d.last - d.first) / 1000 : 0;
      return {
        sensor: key, status: d.status, samples: d.n,
        seconds: +seconds.toFixed(2),
        average_hz: seconds ? +((d.n - 1) / seconds).toFixed(2) : null,
        median_interval_ms: d.gaps.length ? +median(d.gaps).toFixed(2) : null,
        longest_interval_ms: d.n > 1 ? +d.maxGap.toFixed(2) : null,
        irregular_intervals: d.irregular, missing_values: d.missing, stalls: d.stalls,
      };
    });
  }

  function render() {
    for (const [key] of SENSORS) {
      const d = data[key];
      if (running && d.sensor && !d.stalled && d.n && performance.now() - d.arrived > STALL_MS) {
        d.stalled = true; d.stalls++;
        log(key + ": no new reading for over " + STALL_MS + " ms");
      }
      if (running && !d.n && d.status.startsWith("Starting") && performance.now() - startedAt > 3000) {
        d.status = "Starting, still no readings after 3 s";
      }
    }
    $("sensors").innerHTML = SENSORS.map(([key, , title, unit]) => {
      const d = data[key];
      const r = d.recent;
      const now = running && !d.stalled && r.length > 1
        ? ((r.length - 1) * 1000 / (r[r.length - 1] - r[0])).toFixed(1) : "-";
      const s = summary().find((x) => x.sensor === key);
      const xyz = ["X", "Y", "Z"].map((axis, i) =>
        "<span>" + axis + " " + (d.value ? d.value[i].toFixed(2) : "-") + "</span>").join("");
      return "<div class='sensor'><h4>" + title + ", " + unit + "</h4>"
        + "<div class='xyz'>" + xyz + "</div><div class='info'>"
        + "Status: " + (d.stalled ? "No new readings" : d.status) + "<br>"
        + "Permission: " + d.permission + "<br>"
        + "Last reading: " + (d.last !== null ? clock(d.last) : "-") + "<br>"
        + "Rate now: " + now + " Hz, average: " + (s.average_hz ?? "-") + " Hz, samples: " + d.n + "<br>"
        + "Interval median / shortest / longest: " + (s.median_interval_ms ?? "-") + " / "
        + (d.n > 1 ? d.minGap.toFixed(1) : "-") + " / " + (s.longest_interval_ms ?? "-") + " ms<br>"
        + "Irregular: " + d.irregular + ", stalls: " + d.stalls + ", missing values: " + d.missing
        + "</div></div>";
    }).join("");
    calibrateIfDue();
    sendIfReady();
    $("calibrate").disabled = !running || calibrateAt !== null;
    $("log").innerHTML = events.map((e) => "<li>" + e + "</li>").join("");
    $("start").disabled = $("rate").disabled = running;
    $("stop").disabled = !running;
    $("export").disabled = running || !rows.length;
  }

  function stopSensors() {
    running = false;
    calibrateAt = null;
    for (const [key] of SENSORS) {
      const d = data[key];
      if (!d.sensor) continue;
      d.sensor.onreading = d.sensor.onerror = null;
      d.sensor.stop();
      d.sensor = null;
      d.stalled = false;
      if (d.status === "Receiving") d.status = "Stopped";
    }
  }

  $("start").onclick = () => {
    if (!window.isSecureContext) {
      $("state").textContent = "This page is not secure. Open it with an https:// address.";
      return;
    }
    clear();
    running = true;
    startedAt = performance.now();
    $("state").textContent = "Recording.";
    log("Started, requested " + $("rate").value + " Hz");
    setPrediction("Warming up", "Waiting for readings.");
    SENSORS.forEach(startSensor);
    render();
  };
  $("stop").onclick = () => {
    stopSensors();
    $("state").textContent = "Stopped.";
    log("Stopped");
    setPrediction("No prediction", "Stopped.");
    render();
    setStateValue("summary", summary());
  };
  $("calibrate").onclick = () => { calibrateAt = performance.now() + 7000; render(); };
  $("reset").onclick = () => {
    stopSensors();
    clear();
    $("state").textContent = "Not started.";
    setPrediction("No prediction", "Press Start.");
    render();
    setStateValue("summary", null);
  };
  $("export").onclick = () => {
    const header = "time_utc,t_ms,sensor,x,y,z,unit";
    const text = [header, ...rows.map((r) => r.join(","))].join("\\n");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
    link.download = "sensor_recording_" + Date.now() + ".csv";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  document.addEventListener("visibilitychange", () => {
    if (!running) return;
    restartWarmup();
    setPrediction("No prediction", document.hidden ? "Page hidden." : "Warming up again.");
    log(document.hidden ? "Page hidden: readings pause" : "Page visible again");
  });

  clear();
  render();
  setInterval(render, 250);
}
"""

try:
    from streamlit.components.v2 import component
    SENSOR_TEST = component("sensor_test", html=HTML, css=CSS, js=JS)
except ImportError:  # older Streamlit: the CSV tab must keep working
    SENSOR_TEST = None


@st.fragment   # a new prediction reruns this tab only, not the CSV tab
def show_sensor_test():
    st.caption("Reads this phone's sensors and predicts the current activity.")
    if SENSOR_TEST is None:
        st.error("This tab needs a newer Streamlit: pip install -U streamlit")
        return
    buffer = st.session_state.get("sensor_test", {}).get("buffer")
    result = SENSOR_TEST(key="sensor_test", data=predict(buffer) if buffer else None,
                         on_summary_change=lambda: None, on_buffer_change=lambda: None)
    if result.summary:
        st.write("Summary received by Python from the last recording")
        st.dataframe(result.summary, hide_index=True)
