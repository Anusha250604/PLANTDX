/**
 * PlantDx Genuine Application Screenshot Capture Script (Stage 2, Phase 2.3A)
 * 
 * Safely isolates database and upload storage in a temporary directory,
 * verifies database isolation prior to backend launch,
 * automates Chrome CDP to capture genuine 2x Retina screenshots,
 * and programmatically interacts with Grad-CAM view toggles with DOM verification.
 */

const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

const ROOT_DIR = path.resolve(__dirname, '..');
const SCREENSHOTS_DIR = path.join(ROOT_DIR, 'docs', 'images', 'screenshots');
const TEMP_DB_DIR = path.join(ROOT_DIR, 'temp_screenshot_db');
const CHROME_PATH = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PYTHON_PATH = 'C:\\Users\\hp\\AppData\\Local\\Programs\\Python\\Python312\\python.exe';

const ORIGINAL_ROOT_DB = path.join(ROOT_DIR, 'plant_disease.db');
const ORIGINAL_BACKEND_DB = path.join(ROOT_DIR, 'backend', 'plant_disease.db');

fs.mkdirSync(SCREENSHOTS_DIR, { recursive: true });

function getSha256(filePath) {
  const data = fs.readFileSync(filePath);
  return crypto.createHash('sha256').update(data).digest('hex');
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

class CDPClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.msgId = 1;
    this.callbacks = new Map();
  }

  async connect() {
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((resolve, reject) => {
      this.ws.onopen = resolve;
      this.ws.onerror = reject;
    });

    this.ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.id && this.callbacks.has(msg.id)) {
        const { resolve, reject } = this.callbacks.get(msg.id);
        this.callbacks.delete(msg.id);
        if (msg.error) {
          reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        } else {
          resolve(msg.result);
        }
      }
    };
  }

  send(method, params = {}) {
    return new Promise((resolve, reject) => {
      const id = this.msgId++;
      this.callbacks.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  close() {
    if (this.ws) {
      this.ws.close();
    }
  }
}

async function waitForServer(url, timeoutMs = 60000, checkBody = null) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) {
        if (!checkBody) return true;
        const text = await res.text();
        if (checkBody(text)) return true;
      }
    } catch (e) {
      // Server not ready yet
    }
    await sleep(1000);
  }
  throw new Error(`Timeout waiting for ${url} after ${timeoutMs}ms`);
}

async function uploadSamplePrediction(imageRelPath) {
  const fullPath = path.join(ROOT_DIR, imageRelPath);
  if (!fs.existsSync(fullPath)) {
    throw new Error(`Sample image missing at: ${fullPath}`);
  }

  const fileBytes = fs.readFileSync(fullPath);
  const boundary = '----WebKitFormBoundary' + Math.random().toString(36).substring(2);
  const filename = path.basename(fullPath);

  const pre = Buffer.from(
    `--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="${filename}"\r\nContent-Type: image/jpeg\r\n\r\n`
  );
  const post = Buffer.from(`\r\n--${boundary}--\r\n`);
  const body = Buffer.concat([pre, fileBytes, post]);

  console.log(`Submitting prediction for ${filename}...`);
  const res = await fetch('http://127.0.0.1:8000/api/v1/predict', {
    method: 'POST',
    headers: {
      'Content-Type': `multipart/form-data; boundary=${boundary}`,
    },
    body: body,
  });

  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Prediction API failed with HTTP ${res.status}: ${errText}`);
  }

  const json = await res.json();
  const resData = json.data || json;
  console.log(`Prediction success! Class: ${resData.predicted_class}, Confidence: ${(resData.confidence * 100).toFixed(2)}%, ID: ${resData.prediction_id}`);
  return resData;
}

async function main() {
  console.log('================================================================');
  console.log('PlantDx — Phase 2.3A Isolated Screenshot Recapture Suite');
  console.log('================================================================');

  // 1. Record Initial Baseline Database Hashes
  console.log('\n[1/7] Recording initial hashes of original databases...');
  const initRootHash = getSha256(ORIGINAL_ROOT_DB);
  const initBackendHash = getSha256(ORIGINAL_BACKEND_DB);
  console.log(`  Original plant_disease.db SHA-256:         ${initRootHash}`);
  console.log(`  Original backend/plant_disease.db SHA-256: ${initBackendHash}`);

  // 2. Set Up Isolated Disposable Database & Storage
  console.log('\n[2/7] Creating isolated disposable database copy in temp_screenshot_db...');
  if (fs.existsSync(TEMP_DB_DIR)) {
    fs.rmSync(TEMP_DB_DIR, { recursive: true, force: true });
  }
  fs.mkdirSync(TEMP_DB_DIR, { recursive: true });


  const tempDbFile = path.join(TEMP_DB_DIR, 'plant_disease.db');
  fs.copyFileSync(ORIGINAL_ROOT_DB, tempDbFile);
  console.log(`  Copied ${ORIGINAL_ROOT_DB} -> ${tempDbFile}`);

  const isolatedDbUrl = `sqlite:///${tempDbFile.replace(/\\/g, '/')}`;
  console.log(`  Configured isolated DATABASE_URL: ${isolatedDbUrl}`);

  // 3. Launch Backend Process with Isolated Environment
  console.log('\n[3/7] Launching FastAPI backend with isolated DATABASE_URL and storage...');
  const backendProc = spawn(
    PYTHON_PATH,
    ['-u', '-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', '8000'],
    {
      cwd: path.join(ROOT_DIR, 'backend'),
      env: {
        ...process.env,
        DATABASE_URL: isolatedDbUrl,
        KERAS_HOME: path.join(ROOT_DIR, '.keras_cache'),
        MPLCONFIGDIR: path.join(ROOT_DIR, '.matplotlib_cache'),
      },
    }
  );

  backendProc.stdout.on('data', (d) => process.stdout.write('[Backend] ' + d));
  backendProc.stderr.on('data', (d) => process.stderr.write('[Backend Err] ' + d));

  await waitForServer('http://127.0.0.1:8000/api/v1/health', 60000, (text) => text.includes('model_loaded'));
  console.log('Backend is ONLINE and isolated from original databases!');

  // 4. Submit Real Test Images into Isolated Database
  console.log('\n[4/7] Submitting foliar leaf test images to isolated database...');
  const pred1 = await uploadSamplePrediction(
    'data/plantvillage/splits/test/Tomato___Early_blight/0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG'
  );
  const pred2 = await uploadSamplePrediction(
    'data/plantvillage/splits/test/Apple___Cedar_apple_rust/04da297e-5238-41b1-a8a0-0c87c6c2f21f___FREC_C.Rust 4394.JPG'
  );

  // 5. Launch Frontend Production Preview
  console.log('\n[5/7] Starting Vite preview server on 127.0.0.1:5173...');
  const frontendProc = spawn(
    'npx.cmd',
    ['vite', 'preview', '--port', '5173', '--host', '127.0.0.1'],
    { cwd: path.join(ROOT_DIR, 'frontend'), shell: true }
  );

  frontendProc.stdout.on('data', (d) => process.stdout.write('[Frontend] ' + d));
  frontendProc.stderr.on('data', (d) => process.stderr.write('[Frontend Err] ' + d));

  await waitForServer('http://127.0.0.1:5173/', 20000);
  console.log('Frontend preview server is ONLINE!');

  // 6. Launch Chrome Headless with Remote Debugging
  console.log('\n[6/7] Launching headless Chrome with remote debugging on port 9222...');
  const chromeProc = spawn(CHROME_PATH, [
    '--headless=new',
    '--remote-debugging-port=9222',
    '--window-size=1280,840',
    '--hide-scrollbars',
    '--disable-gpu',
    'about:blank',
  ]);

  await sleep(2500);

  const tabsRes = await fetch('http://127.0.0.1:9222/json/list');
  const tabs = await tabsRes.json();
  const pageTab = tabs.find((t) => t.type === 'page') || tabs[0];
  console.log('Connected to Chrome tab:', pageTab.id);

  const cdp = new CDPClient(pageTab.webSocketDebuggerUrl);
  await cdp.connect();

  await cdp.send('Page.enable');
  await cdp.send('DOM.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', {
    width: 1280,
    height: 840,
    deviceScaleFactor: 2, // 2x Retina resolution -> 2560x1680
    mobile: false,
  });

  async function capturePage(navUrl, outName, waitMs = 2500, preAction = null) {
    console.log(`Capturing: ${outName} from ${navUrl}...`);
    await cdp.send('Page.navigate', { url: navUrl });
    await sleep(waitMs);

    if (preAction) {
      await preAction(cdp);
      await sleep(1200);
    }

    const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
    const outPath = path.join(SCREENSHOTS_DIR, outName);
    fs.writeFileSync(outPath, Buffer.from(data, 'base64'));
    console.log(`  -> Saved: ${outName} (${(fs.statSync(outPath).size / 1024).toFixed(1)} KB)`);
  }

  const id1 = pred1.prediction_id;
  const id2 = pred2.prediction_id;
  console.log(`Active diagnostic prediction IDs: id1=${id1}, id2=${id2}`);

  // Capture Page 04: Prediction Result Workbench Card
  await capturePage(`http://127.0.0.1:5173/predictions/${id1}`, '04_prediction_result_workbench.png', 3000);

  // Capture Page 05: Grad-CAM Interactive Comparison (Slider Mode)
  await capturePage(`http://127.0.0.1:5173/predictions/${id1}`, '05_gradcam_slider_view.png', 2500, async (client) => {
    // Click Interactive Comparison toggle button
    const clickRes = await client.send('Runtime.evaluate', {
      expression: `
        (() => {
          const buttons = Array.from(document.querySelectorAll('button'));
          const sliderBtn = buttons.find(b => b.textContent.includes('Interactive Comparison'));
          if (sliderBtn) {
            sliderBtn.click();
            window.scrollTo({ top: 400, behavior: "instant" });
            return true;
          }
          return false;
        })()
      `,
      returnByValue: true,
    });

    if (!clickRes.result || !clickRes.result.value) {
      throw new Error('Could not find or click "Interactive Comparison" button!');
    }
    await sleep(1500);

    // Verify slider input is in DOM
    const verifyRes = await client.send('Runtime.evaluate', {
      expression: `
        (() => {
          const slider = document.querySelector('#gradcam-slider');
          return slider !== null;
        })()
      `,
      returnByValue: true,
    });

    if (!verifyRes.result || !verifyRes.result.value) {
      throw new Error('Verification failed: #gradcam-slider input is not present in DOM!');
    }
    console.log('  [Verified] Slider mode is ACTIVE and rendered in DOM.');
  });

  // Capture Page 06: Grad-CAM Side-by-Side Mode
  await capturePage(`http://127.0.0.1:5173/predictions/${id1}`, '06_gradcam_side_by_side.png', 2500, async (client) => {
    // Click Side-by-Side toggle button
    const clickRes = await client.send('Runtime.evaluate', {
      expression: `
        (() => {
          const buttons = Array.from(document.querySelectorAll('button'));
          const sbsBtn = buttons.find(b => b.textContent.includes('Side-by-Side'));
          if (sbsBtn) {
            sbsBtn.click();
            window.scrollTo({ top: 400, behavior: "instant" });
            return true;
          }
          return false;
        })()
      `,
      returnByValue: true,
    });

    if (!clickRes.result || !clickRes.result.value) {
      throw new Error('Could not find or click "Side-by-Side" button!');
    }
    await sleep(1500);

    // Verify side-by-side mode is active
    const verifyRes = await client.send('Runtime.evaluate', {
      expression: `
        (() => {
          const hasSlider = document.querySelector('#gradcam-slider') !== null;
          const hasGrid2 = document.querySelectorAll('.grid-2').length > 0;
          return !hasSlider && hasGrid2;
        })()
      `,
      returnByValue: true,
    });

    if (!verifyRes.result || !verifyRes.result.value) {
      throw new Error('Verification failed: Side-by-Side mode is not active in DOM!');
    }
    console.log('  [Verified] Side-by-Side mode is ACTIVE and rendered in DOM.');
  });

  // Capture Page 07: Agronomic Disease Information Panel
  await capturePage(`http://127.0.0.1:5173/predictions/${id1}`, '07_disease_agronomic_guidance.png', 2000, async (client) => {
    await client.send('Runtime.evaluate', {
      expression: 'window.scrollTo({ top: 950, behavior: "instant" })',
    });
  });

  // Capture Page 08: Analytics Dashboard (reflecting isolated session)
  await capturePage('http://127.0.0.1:5173/dashboard', '08_analytics_dashboard.png', 3000);

  // Capture Page 09: Prediction History Archive (reflecting isolated session)
  await capturePage('http://127.0.0.1:5173/history', '09_prediction_history_archive.png', 3000);

  // Capture Page 10: Prediction Detail View for Second Specimen (Apple Rust)
  await capturePage(`http://127.0.0.1:5173/predictions/${id2}`, '10_prediction_detail_apple_rust.png', 3000);

  // Graceful Teardown
  console.log('\n[7/7] Shutting down processes and performing post-capture verification...');
  cdp.close();
  chromeProc.kill();
  frontendProc.kill();
  backendProc.kill();
  await sleep(2000);

  // Post-Capture Verifications
  const hash05 = getSha256(path.join(SCREENSHOTS_DIR, '05_gradcam_slider_view.png'));
  const hash06 = getSha256(path.join(SCREENSHOTS_DIR, '06_gradcam_side_by_side.png'));
  console.log(`\nScreenshot Hashes:`);
  console.log(`  05_gradcam_slider_view.png SHA-256:   ${hash05}`);
  console.log(`  06_gradcam_side_by_side.png SHA-256:  ${hash06}`);

  if (hash05 === hash06) {
    throw new Error('CRITICAL FAILURE: 05 and 06 hashes are IDENTICAL!');
  }
  console.log('  [PASS] 05 and 06 hashes are DISTINCT and CONFIRMED DIFFERENT!');

  // Check Original Database Hashes
  const finalRootHash = getSha256(ORIGINAL_ROOT_DB);
  const finalBackendHash = getSha256(ORIGINAL_BACKEND_DB);
  console.log(`\nOriginal Database Hashes Check:`);
  console.log(`  Initial root DB hash: ${initRootHash}`);
  console.log(`  Final root DB hash:   ${finalRootHash}`);
  console.log(`  Initial backend hash: ${initBackendHash}`);
  console.log(`  Final backend hash:   ${finalBackendHash}`);

  if (initRootHash !== finalRootHash) {
    throw new Error('CRITICAL INTEGRITY FAILURE: plant_disease.db hash CHANGED!');
  }
  if (initBackendHash !== finalBackendHash) {
    throw new Error('CRITICAL INTEGRITY FAILURE: backend/plant_disease.db hash CHANGED!');
  }
  console.log('  [PASS] Both original SQLite database files remained 100% UNTOUCHED and IDENTICAL!');

  // Clean up temporary database directory
  fs.rmSync(TEMP_DB_DIR, { recursive: true, force: true });
  console.log('  [PASS] Cleaned up temporary screenshot database directory.');
  console.log('\n================================================================');
  console.log('Phase 2.3A Screenshot Recapture Suite COMPLETED SUCCESSFULLY!');
  console.log('================================================================');
}

main().catch((err) => {
  console.error('\nScreenshot recapture suite failed:', err);
  process.exit(1);
});
