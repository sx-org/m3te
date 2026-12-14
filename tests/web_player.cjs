const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const root = path.resolve(process.argv.slice(2).find(arg => arg !== '--update') || 'sx-out/wasm64');
const update = process.argv.includes('--update');
const golden = name => path.join(__dirname, '../goldens/web_' + name + '.png');

async function snapshot(page, name, clip) {
    const actual = await page.screenshot({clip, scale: 'css'});
    if (update) fs.writeFileSync(golden(name), actual);
    const expected = fs.readFileSync(golden(name));
    const changes = await page.evaluate(async images => {
        const [a, b] = await Promise.all(images.map(async source => {
            const img = new Image();
            img.src = 'data:image/png;base64,' + source;
            await img.decode();
            const ctx = new OffscreenCanvas(img.width, img.height).getContext('2d');
            ctx.drawImage(img, 0, 0);
            return ctx.getImageData(0, 0, img.width, img.height).data;
        }));
        if (a.length !== b.length) throw Error('Image sizes differ');
        let count = 0;
        for (let i = 0; i < a.length; i++) if (Math.abs(a[i] - b[i]) > 4) count++;
        return count;
    }, [actual, expected].map(data => data.toString('base64')));
    assert.ok(changes < clip.width * clip.height * 0.001, name + ' differs in ' + changes + ' colour channels');
}

async function run() {
    const browser = await chromium.launch({
        executablePath: process.env.CHROMIUM,
        args: ['--enable-unsafe-swiftshader']
    });
    try {
        const page = await browser.newPage({
            viewport: {width: 393, height: 740}, hasTouch: true, isMobile: true, deviceScaleFactor: 1.5
        });
        const errors = [];
        page.on('pageerror', error => errors.push(error.message));
        await page.route('**/*', route => {
            const name = new URL(route.request().url()).pathname.slice(1);
            if (!/^(index\.(html|js|data|wasm)|icon\.png)$/.test(name)) return route.abort();
            return route.fulfill({path: path.join(root, name)});
        });
        // The live soundtrack drives the wings on an independent clock.
        await page.addInitScript(() => {
            window.AudioContext = undefined;
            window.webkitAudioContext = undefined;
            const frame = window.requestAnimationFrame.bind(window);
            const pending = new Map();
            let id = 0;
            let now = 1000;
            performance.now = () => now;
            Date.now = () => 1720000000000 + now;
            window.requestAnimationFrame = cb => { pending.set(++id, cb); return id; };
            window.cancelAnimationFrame = id => pending.delete(id);
            window.advance = async n => {
                for (let i = 0; i < n; i++) {
                    now += 1000 / 60;
                    const callbacks = Array.from(pending.values());
                    pending.clear();
                    callbacks.forEach(cb => cb(now));
                    await new Promise(frame);
                }
            };
        });
        const openGame = async () => {
            await page.goto('https://localhost/index.html', {waitUntil: 'load'});
            await page.locator('#overlay.hidden').waitFor({state: 'attached'});
            await page.addStyleTag({content: 'html, body { background: #192b32 } #overlay.hidden { display: none }'});
        };
        await openGame();
        await page.evaluate(() => window.advance(48));
        const failed = [];
        const check = async f => {
            try { await f(); } catch (e) { failed.push(e.message); }
        };
        await check(() => snapshot(page, 'swallow', {x: 170, y: 450, width: 104, height: 104}));
        // Chrome can settle on a taller canvas after the last window resize event.
        const bars = await page.addStyleTag({content: 'canvas { height: calc(100% - 104px) !important }'});
        await page.evaluate(() => window.dispatchEvent(new Event('resize')));
        await page.evaluate(() => window.advance(3));
        const verify = async () => {
            await page.evaluate(() => window.advance(5));
            const delta = await page.evaluate(() => {
                const c = document.querySelector('canvas');
                const box = c.getBoundingClientRect();
                const gl = c.getContext('webgl2');
                const viewport = gl.getParameter(gl.VIEWPORT);
                return [c.width, c.height, viewport[2], viewport[3]].map((v, i) =>
                    Math.abs(v - devicePixelRatio * (i % 2 ? box.height : box.width)));
            });
            assert.ok(delta.every(d => d <= 1), 'Canvas or WebGL viewport mismatch ' + delta);
        };
        await check(verify);
        await page.evaluate(() => document.documentElement.requestFullscreen());
        await page.evaluate(() => window.advance(3));
        await bars.evaluate(node => node.remove());
        await check(verify);
        await check(() => snapshot(page, 'fullscreen', {x: 0, y: 0, width: 393, height: 740}));
        await page.evaluate(() => document.exitFullscreen());
        await check(verify);

        // Two saved friends change the plumage on the first two perches.
        await page.setViewportSize({width: 402, height: 646});
        await page.evaluate(() => {
            const rest = ' 0'.repeat(25);
            localStorage.setItem('m3te.v2.save', [
                'v3', 'flags 1 1 0', 'stars 2' + rest, 'best 9500' + rest, 'vol 1.0000 1.0000', ''
            ].join('\n'));
        });
        await openGame();
        await page.evaluate(() => window.advance(24));
        await page.touchscreen.tap(191, 521);
        await page.evaluate(() => window.advance(195));
        await check(() => snapshot(page, 'puzzle_birds', {x: 40, y: 80, width: 322, height: 102}));

        assert.deepEqual([...failed, ...errors], []);
        console.log('Map swallow, fullscreen, browser controls and puzzle birds passed');
    } finally { await browser.close(); }
}

run().catch(e => { console.error(e); process.exitCode = 1; });
