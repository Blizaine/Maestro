// Verify visual trimming and that URL clips use the same Studio destinations as normal uploads.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const {execFileSync} = require('node:child_process');
const path = require('node:path');
const root = path.resolve(__dirname, '../..');
const esbuild = require(path.join(root, 'ui/node_modules/esbuild'));
const {chromium} = require(process.env.MAESTRO_PLAYWRIGHT || 'playwright');

function makeSyntheticPreview() {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'maestro-media-url-import-'));
  const videoFile = path.join(temporary, 'synthetic-preview.webm');
  try {
    execFileSync(process.env.MAESTRO_FFMPEG || 'ffmpeg', ['-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=96x54:rate=24:duration=2',
      '-an', '-c:v', 'libvpx', '-deadline', 'realtime', '-cpu-used', '5', '-b:v', '500k', '-g', '24', '-f', 'webm', videoFile],
    {windowsHide: true});
    return fs.readFileSync(videoFile);
  } finally {
    fs.rmSync(videoFile, {force: true});
    fs.rmdirSync(temporary);
  }
}

(async () => {
  const bundle = await esbuild.build({
    stdin: {
      resolveDir: path.join(root, 'ui'), loader: 'tsx',
      contents: `
        import React from 'react'; import { createRoot } from 'react-dom/client';
        import { useStore } from './src/stores/useStore';
        import { InputsPanel } from './src/components/Sidebar/InputsPanel';
        import { ControlVideoSection } from './src/components/Sidebar/ControlVideoSection';
        import { OmniReferenceSection } from './src/components/Sidebar/OmniReferenceSection';
        import { SidebarDialog, SidebarLayoutContext } from './src/components/Sidebar/SidebarPanels';
        const initial = useStore.getState();
        const sidebar = document.getElementById('sidebar');
        const anchor = document.getElementById('settings');
        const components = { frames: InputsPanel, references: OmniReferenceSection, settings: ControlVideoSection };
        let renderer;
        window.store = useStore;
        window.mount = (name, patch) => {
          renderer?.unmount();
          useStore.setState({
            ...initial, activeWorkspace: 'URL QA', refreshOutputs: async () => {},
            ...patch, params: { ...initial.params, ...patch.params },
          });
          renderer = createRoot(document.getElementById('root'));
          const input = React.createElement(components[name]);
          renderer.render(name === 'settings' ? (
            <SidebarLayoutContext.Provider value={{sidebar, settings: anchor}}>
              <SidebarDialog open title="Advanced settings" anchor={anchor} variant="settings"
                onClose={() => { window.settingsClosed = true }}>{input}</SidebarDialog>
            </SidebarLayoutContext.Provider>
          ) : input);
        };
      `,
    },
    bundle: true, write: false, logLevel: 'silent', jsx: 'automatic',
    define: {'process.env.NODE_ENV': '"development"'},
  });
  const previewBytes = makeSyntheticPreview();
  const stylesheetHref = /href=["']([^"']+\.css(?:\?[^"']*)?)["']/.exec(fs.readFileSync(path.join(root, 'ui/dist/index.html'), 'utf8'))?.[1];
  if (!stylesheetHref) throw new Error('The stylesheet reference was not found in ui/dist/index.html.');
  const stylesheetPath = path.resolve(root, 'ui/dist', stylesheetHref.replace(/^\/+/, '').split('?')[0]);
  const browser = await chromium.launch({
    headless: true,
    ...(process.platform === 'win32' ? {executablePath: process.env.MAESTRO_CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe'} : {}),
  });
  try {
    const page = await browser.newPage({viewport: {width: 420, height: 820}});
    const requests = [], characterRequests = [], errors = [], releases = [], uploads = [], fallbackUploads = [];
    const shareLink = 'https://www.tiktok.com/t/ZT5FdcyU8/';
    const postId = '7698919516109065486';
    page.on('pageerror', error => errors.push(error.message));
    let sourceHasAudio = true, sourceHasVideo = true, sourceDuration = 24;
    let failCharacter = true, replacementVideo = false;
    const makeSavedCharacter = (id, name) => ({
      id, name, created_at: 1_800_000_000, updated_at: 1_800_000_000,
      visual: {
        type: 'video', path: `/characters/${id}/visual.mp4`, filename: 'visual.mp4',
        url: `/api/v1/characters/${id}/media/visual`, thumbnail_url: `/api/v1/characters/${id}/media/thumbnail`,
        duration_seconds: 5, has_audio: true,
      },
      voice: {
        type: 'audio', path: `/characters/${id}/voice.wav`, filename: 'voice.wav',
        url: `/api/v1/characters/${id}/media/voice`, duration_seconds: 4, has_audio: true,
      },
      description: 'A saved URL reference fixture.',
    });
    let nextCharacter = makeSavedCharacter('saved-character-1', 'Example character');
    let savedCharacters = [];
    await page.route('**/*', async route => {
      const request = route.request(), {hostname, pathname} = new URL(request.url());
      const json = value => route.fulfill({json: value});
      if (hostname === 'www.tiktok.com' && pathname === '/player/v1/' + postId) {
        return route.fulfill({contentType: 'text/html', body: '<p>Official player fixture</p>'});
      }
      if (pathname === '/') return route.fulfill({
        contentType: 'text/html',
        body: '<meta name="viewport" content="width=device-width,initial-scale=1"><div id="sidebar"><button id="settings">Settings</button><div id="root"></div></div>',
      });
      if (pathname === '/api/v1/editor/media/from-url' && request.postDataJSON().url === shareLink) {
        return route.fulfill({status: 400, json: {detail: {
          code: 'tiktok_embed_only', provider: 'tiktok', post_id: postId, title: 'Public TikTok post',
          post_url: shareLink, message: 'TikTok could not provide a video file for import.',
        }}});
      }
      if (pathname === '/api/v1/editor/media/from-url/upload') {
        assert.match(request.headers()['content-type'], /^multipart\/form-data/);
        const body = request.postDataBuffer().toString();
        assert.match(body, /name="file"/);
        const filename = /filename="([^"]*)"/.exec(body)?.[1];
        fallbackUploads.push(filename);
        if (filename === 'invalid.txt') {
          return route.fulfill({status: 400, json: {detail: 'Choose a supported audio or video file.'}});
        }
        return json({
          id: 'session', title: 'Saved media', provider: 'upload', duration: 8, start_time: 0,
          has_video: true, has_audio: true, preview_has_audio: true, preview_url: '/preview',
        });
      }
      if (pathname === '/api/v1/editor/media/from-url') return json({
        id: 'session', title: 'Fixture source', provider: 'tiktok', duration: sourceDuration, start_time: 0,
        has_video: sourceHasVideo, has_audio: sourceHasAudio, preview_has_audio: sourceHasAudio,
        preview_url: '/preview',
        video_resolutions: sourceHasVideo ? [
          {id: 'source', width: 1920, height: 1080},
          {id: '720p', width: 1280, height: 720},
          {id: '480p', width: 852, height: 480},
        ] : [],
      });
      if (pathname === '/api/v1/editor/media/from-url/session/import') {
        const data = request.postDataJSON();
        requests.push(data);
        const audio = data.mode === 'audio_only';
        const name = audio ? 'trimmed audio.wav' : replacementVideo ? 'replacement video.mp4' : 'trimmed video.mp4';
        return json({
          id: name, name, type: audio ? 'audio' : 'video', workspace: data.workspace, origin: 'output',
          duration: data.end_time - data.start_time, fps: audio ? 0 : 30,
          source_path: '/outputs/' + name, url: '/api/v1/file/' + encodeURIComponent(name),
          has_audio: data.mode !== 'video_only',
        });
      }
      if (pathname === '/api/v1/editor/media/from-url/session/character') {
        const data = request.postDataJSON();
        characterRequests.push(data);
        if (failCharacter) return route.fulfill({status: 400, json: {detail: 'Character library is busy.'}});
        const character = {...nextCharacter, visual: {...nextCharacter.visual, has_audio: sourceHasAudio},
          voice: data.use_video_voice ? nextCharacter.voice : null};
        savedCharacters = [...savedCharacters.filter(item => item.id !== character.id), character];
        return json(character);
      }
      if (request.method() === 'DELETE') {
        releases.push(pathname);
        return route.fulfill({status: 204});
      }
      if (pathname === '/api/v1/upload' || pathname === '/api/v1/upload-audio') uploads.push(pathname);
      if (pathname === '/api/v1/characters') return json({characters: savedCharacters});
      if (/^\/api\/v1\/characters\/[^/]+\/media\/thumbnail$/.test(pathname)) {
        return route.fulfill({contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="96" height="54"><rect width="96" height="54" fill="#567"/></svg>'});
      }
      if (pathname === '/preview') {
        if (sourceDuration !== 2 || !sourceHasVideo) return route.fulfill({status: 404});
        const range = request.headers().range?.match(/bytes=(\d+)-(\d*)/);
        if (!range) return route.fulfill({contentType: 'video/webm', headers: {'Accept-Ranges': 'bytes'}, body: previewBytes});
        const start = Number(range[1]), end = range[2] ? Math.min(Number(range[2]), previewBytes.length - 1) : previewBytes.length - 1;
        return route.fulfill({status: 206, contentType: 'video/webm', body: previewBytes.subarray(start, end + 1),
          headers: {'Content-Range': `bytes ${start}-${end}/${previewBytes.length}`, 'Accept-Ranges': 'bytes'}});
      }
      if (pathname.startsWith('/api/v1/file/')) return route.fulfill({status: 404});
      return json({});
    });
    await page.goto('http://maestro-url-import.test');
    await page.addStyleTag({path: stylesheetPath});
    assert.ok(previewBytes.length > 0, 'A local synthetic clip was generated for the thumbnail decoder.');
    await page.addScriptTag({content: bundle.outputFiles[0].text});
    await page.evaluate(() => {
      window.characterChanges = 0;
      window.addEventListener('maestro-characters-changed', () => window.characterChanges++);
    });
    const mount = (name, patch) => page.evaluate(args => window.mount(args.name, args.patch), {name, patch});
    const state = key => page.evaluate(key => window.store.getState().params[key], key);
    const open = async (label, url = 'https://www.tiktok.com/@maestro/video/123456') => {
      await page.getByRole('button', {name: label, exact: true}).click();
      const dialog = page.getByRole('dialog', {name: 'Import from URL'});
      await dialog.getByRole('textbox', {name: 'Media URL'}).fill(url);
      await dialog.getByRole('button', {name: 'Inspect', exact: true}).click();
      return dialog;
    };
    const exactTimeInputs = async dialog => {
      const inPoint = dialog.getByLabel('Selection in seconds');
      if (!await inPoint.isVisible()) await dialog.getByText('Exact times', {exact: true}).click();
      return {inPoint, outPoint: dialog.getByLabel('Selection out seconds')};
    };
    const useClip = async (dialog, mode, resolution, provider = 'TikTok') => {
      await dialog.getByText(new RegExp('^' + provider + ' · ')).first().waitFor();
      const {inPoint, outPoint} = await exactTimeInputs(dialog);
      await outPoint.fill('7');
      await inPoint.fill('2');
      await dialog.getByRole('button', {name: 'Use clip', exact: true}).click();
      await dialog.waitFor({state: 'hidden'});
      assert.deepEqual(requests.at(-1), {
        workspace: 'URL QA', start_time: 2, end_time: 7, mode, ...(resolution ? {resolution} : {}),
      });
    };

    await mount('frames', {modelOptions: {supports_end_frame: true, audio_prompt_type_sources: {selection: ['A', 'K']}}, params: {audio_guide: undefined, video_guide: undefined}});
    const frameButton = page.getByRole('button', {name: 'Start / end frame', exact: true});
    const framesGrid = page.locator('.studio-media-grid');
    for (const [viewportWidth, gridWidth] of [[1280, 360], [320, 264]]) {
      await page.setViewportSize({width: viewportWidth, height: 820});
      await framesGrid.evaluate((grid, width) => { grid.style.width = width + 'px'; }, gridWidth);
      const frame = await frameButton.boundingBox();
      for (const label of ['Soundtrack', 'Control video']) {
        const upload = page.getByRole('button', {name: label, exact: true});
        const tile = await upload.boundingBox();
        const icon = await upload.locator('svg').boundingBox();
        const link = await page.getByRole('button', {name: 'Import ' + label.toLowerCase() + ' from URL', exact: true}).boundingBox();
        assert.ok(Math.abs(tile.width - frame.width) < 1 && Math.abs(tile.height - frame.height) < 1,
          label + ' uses the same grid cell size as the frame tile.');
        assert.ok(link.x > tile.x && link.x + link.width < tile.x + tile.width
          && link.y > tile.y && link.y + link.height < tile.y + tile.height,
          label + ' keeps the URL action inside the tile.');
        assert.ok(link.x >= icon.x + icon.width || link.y + link.height <= icon.y,
          label + ' keeps the upload icon clear of the URL action.');
      }
    }
    await framesGrid.evaluate(grid => grid.style.removeProperty('width'));
    await page.setViewportSize({width: 420, height: 820});
    sourceHasAudio = false;
    let dialog = await open('Import soundtrack from URL');
    await dialog.getByRole('alert').getByText('This source has no audio track.').waitFor();
    assert.equal(await dialog.getByRole('button', {name: 'Use clip', exact: true}).isEnabled(), false);
    await page.keyboard.press('Escape');
    await dialog.waitFor({state: 'hidden'});
    assert.equal(await page.evaluate(() => document.activeElement.getAttribute('aria-label')), 'Import soundtrack from URL');

    sourceHasAudio = true;
    sourceHasVideo = false;
    dialog = await open('Import soundtrack from URL');
    await dialog.getByText(/^TikTok · /).first().waitFor();
    assert.equal(await dialog.getByRole('radio', {name: /^Video/}).count(), 0);
    assert.equal(await dialog.getByLabel('Selection in seconds').isVisible(), true,
      'Audio-source exact time controls stay visible.');
    await useClip(dialog, 'audio_only');
    assert.equal(await state('audio_guide'), '/outputs/trimmed audio.wav');
    assert.equal(await state('audio_prompt_type'), 'A');

    sourceHasVideo = true;
    dialog = await open('Import control video from URL');
    await dialog.getByRole('radio', {name: /^Video only/}).click();
    await useClip(dialog, 'video_only');
    assert.equal(await state('video_guide'), '/outputs/trimmed video.mp4');
    assert.equal(await state('audio_guide'), '/outputs/trimmed audio.wav');

    await mount('references', {
      modelOptions: {omni_reference_limits: {image: 2, video: 2, audio: 1, total: 4}},
      params: {minimax_h3_references: []},
    });
    sourceDuration = 2;
    dialog = await open('Import reference from URL');
    await dialog.getByText(/^TikTok · /).first().waitFor();
    const exactSummary = dialog.getByText('Exact times', {exact: true});
    assert.equal(await dialog.getByLabel('Selection in seconds').isVisible(), false,
      'Video exact time inputs stay collapsed until requested.');
    const timeline = dialog.getByRole('group', {name: 'Video trim timeline', exact: true});
    const thumbnails = timeline.locator('img[alt=""]');
    await thumbnails.nth(9).waitFor();
    await page.waitForFunction(() => {
      const images = [...document.querySelectorAll('[aria-label="Video trim timeline"] img[alt=""]')];
      return images.length === 10 && images.every(image => image.complete && image.naturalWidth > 0);
    });
    const thumbnailSources = await thumbnails.evaluateAll(images => images.map(image => image.src));
    assert.ok(new Set(thumbnailSources).size >= 8, 'The filmstrip contains distinct decoded video frames.');
    await exactSummary.click();
    const {inPoint: filmstripIn, outPoint: filmstripOut} = await exactTimeInputs(dialog);
    await filmstripOut.fill('1.6');
    await filmstripIn.fill('0.4');
    const inSlider = dialog.getByRole('slider', {name: 'Selection in point', exact: true});
    const outSlider = dialog.getByRole('slider', {name: 'Selection out point', exact: true});
    const playhead = dialog.getByRole('slider', {name: 'Playhead', exact: true});
    const closeTo = async (locator, value) => {
      const actual = Number(await locator.getAttribute('aria-valuenow'));
      assert.ok(Math.abs(actual - value) < 0.01, `Expected ${value}, got ${actual}.`);
    };
    await closeTo(inSlider, 0.4);
    await closeTo(outSlider, 1.6);
    await dialog.getByText('0:01.20 selected', {exact: true}).waitFor();
    await timeline.scrollIntoViewIfNeeded();
    const timelineBounds = await timeline.boundingBox();
    await page.mouse.click(timelineBounds.x + timelineBounds.width * 0.6, timelineBounds.y + timelineBounds.height / 2);
    await page.waitForFunction(() => {
      const video = document.querySelector('video[aria-label="Source video preview"]');
      return video && Math.abs(video.currentTime - 1.2) < 0.1;
    });
    await closeTo(playhead, 1.2);
    const dragTimelineSlider = async (slider, fractionDelta) => {
      await timeline.scrollIntoViewIfNeeded();
      const track = await timeline.boundingBox(), handle = await slider.boundingBox();
      const y = handle.y + handle.height / 2;
      await page.mouse.move(handle.x + handle.width / 2, y);
      await page.mouse.down();
      await page.mouse.move(handle.x + handle.width / 2 + track.width * fractionDelta, y, {steps: 6});
      await page.mouse.up();
    };
    await dragTimelineSlider(inSlider, 0.1);
    await closeTo(inSlider, 0.6);
    await dragTimelineSlider(outSlider, 0.05);
    await closeTo(outSlider, 1.7);
    await page.waitForFunction(() => {
      const video = document.querySelector('video[aria-label="Source video preview"]');
      return video && Math.abs(video.currentTime - 1.7) < 0.1;
    });
    await dialog.getByRole('button', {name: 'Zoom to selection', exact: true}).click();
    await dialog.getByRole('button', {name: 'Show full timeline', exact: true}).waitFor();
    await dialog.getByRole('button', {name: 'Show full timeline', exact: true}).click();
    await dialog.getByRole('button', {name: 'Zoom to selection', exact: true}).waitFor();
    await page.keyboard.press('Escape');
    await dialog.waitFor({state: 'hidden'});
    sourceDuration = 24;

    dialog = await open('Import reference from URL');
    await dialog.getByText('3–5 seconds is preferred for character references.', {exact: true}).waitFor();
    const resolution = dialog.getByRole('combobox', {name: 'Save resolution', exact: true});
    assert.equal(await resolution.inputValue(), 'source');
    await resolution.selectOption('480p');
    const {inPoint, outPoint} = await exactTimeInputs(dialog);
    await outPoint.fill('24');
    await inPoint.fill('23');
    await dialog.getByRole('slider', {name: 'Playhead', exact: true}).press('End');
    await dialog.getByRole('button', {name: '3s from playhead', exact: true}).click();
    assert.equal(await inPoint.inputValue(), '21');
    assert.equal(await outPoint.inputValue(), '24');
    await dialog.getByRole('slider', {name: 'Playhead', exact: true}).press('End');
    await dialog.getByRole('button', {name: '5s from playhead', exact: true}).click();
    assert.equal(await inPoint.inputValue(), '19');
    await dialog.getByRole('button', {name: 'Full clip', exact: true}).click();
    assert.equal(await inPoint.inputValue(), '0');
    assert.equal(await outPoint.inputValue(), '24');

    const useReference = dialog.getByRole('button', {name: 'Use clip', exact: true});
    await dialog.getByRole('checkbox', {name: 'Save as a character reference', exact: true}).check();
    assert.equal(await useReference.isEnabled(), false);
    await dialog.getByRole('textbox', {name: 'Character name', exact: true}).fill('Example character');
    await outPoint.fill('1');
    await dialog.getByText('Choose at least 2 seconds to save a character reference.').waitFor();
    assert.equal(await useReference.isEnabled(), false);
    await outPoint.fill('7');
    await inPoint.fill('2');
    await dialog.getByRole('checkbox', {name: 'Save clip audio as the character’s voice', exact: true}).check();
    const importsBeforeSave = requests.length;
    await useReference.click();
    await dialog.getByRole('alert').getByText(/Character save failed/).waitFor();
    assert.deepEqual(await state('minimax_h3_references'), [], 'A failed character save leaves the input unchanged while the user can retry.');
    failCharacter = false;
    await useReference.click();
    await dialog.waitFor({state: 'hidden'});
    assert.equal(requests.length, importsBeforeSave + 2, 'Retrying requests the same trimmed clip.');
    assert.deepEqual(requests.at(-1), {workspace: 'URL QA', start_time: 2, end_time: 7, mode: 'video_audio', resolution: '480p'});
    assert.equal(characterRequests.length, 2);
    assert.deepEqual(characterRequests[0], characterRequests[1]);
    assert.deepEqual(characterRequests[1], {
      clip_id: 'trimmed video.mp4', name: 'Example character', use_video_voice: true,
    });
    assert.equal(await page.evaluate(() => window.characterChanges), 1);
    const characterReferences = await state('minimax_h3_references');
    assert.deepEqual(characterReferences.map(({type, path, library_character_id}) => ({type, path, library_character_id})), [
      {type: 'video', path: '/characters/saved-character-1/visual.mp4', library_character_id: 'saved-character-1'},
      {type: 'audio', path: '/characters/saved-character-1/voice.wav', library_character_id: 'saved-character-1'},
    ], 'The saved character response supplies both linked entries instead of adding the imported clip as a raw reference.');
    assert.equal(characterReferences.filter(reference => reference.path === '/outputs/trimmed video.mp4').length, 0);
    const characterCard = page.getByRole('button', {name: 'Edit Example character reference', exact: true});
    assert.equal(await characterCard.count(), 1, 'Saved visual and voice render as one named character card.');
    assert.equal(await page.getByRole('button', {name: 'Edit Video 1 reference', exact: true}).count(), 0);
    await characterCard.click();
    const characterSettings = page.getByRole('group', {name: 'Example character reference settings', exact: true});
    await characterSettings.getByText('Video identity', {exact: true}).waitFor();
    await characterSettings.getByText('Voice reference', {exact: true}).waitFor();
    await characterSettings.getByText(/Linked to this saved character/).waitFor();
    assert.equal(await characterSettings.getByRole('combobox').count(), 0);
    await page.getByRole('button', {name: 'Close reference settings', exact: true}).click();

    nextCharacter = makeSavedCharacter('saved-character-2', 'Second character');
    dialog = await open('Import reference from URL');
    await dialog.getByText(/^TikTok · /).first().waitFor();
    const {inPoint: capacityIn, outPoint: capacityOut} = await exactTimeInputs(dialog);
    await capacityOut.fill('7');
    await capacityIn.fill('2');
    await dialog.getByRole('checkbox', {name: 'Save as a character reference', exact: true}).check();
    await dialog.getByRole('textbox', {name: 'Character name', exact: true}).fill('Second character');
    await dialog.getByRole('checkbox', {name: 'Save clip audio as the character’s voice', exact: true}).check();
    const beforeFullAudioSave = requests.length;
    await dialog.getByRole('button', {name: 'Use clip', exact: true}).click();
    await dialog.getByRole('alert').getByText(/was saved to Characters/).waitFor();
    assert.equal(requests.length, beforeFullAudioSave + 1);
    assert.equal(await page.evaluate(() => window.characterChanges), 2);
    assert.deepEqual((await state('minimax_h3_references')).map(({type, path, library_character_id}) => ({type, path, library_character_id})), [
      {type: 'video', path: '/characters/saved-character-1/visual.mp4', library_character_id: 'saved-character-1'},
      {type: 'audio', path: '/characters/saved-character-1/voice.wav', library_character_id: 'saved-character-1'},
    ], 'A full audio slot rejects the whole second character binding without adding only its visual.');
    assert.equal((await state('minimax_h3_references')).some(reference => reference.library_character_id === 'saved-character-2'), false);
    await page.keyboard.press('Escape');
    await dialog.waitFor({state: 'hidden'});

    await page.getByRole('button', {name: 'Characters, 1 selected', exact: true}).click();
    const charactersDialog = page.getByRole('dialog', {name: 'Characters'});
    await charactersDialog.getByRole('button', {name: 'Example character added to references', exact: true}).waitFor();
    await charactersDialog.getByRole('button', {name: 'Add Second character to references', exact: true}).waitFor();
    await page.keyboard.press('Escape');
    await charactersDialog.waitFor({state: 'hidden'});

    sourceHasVideo = true;
    sourceHasAudio = false;
    dialog = await open('Import reference from URL');
    await useClip(dialog, 'video_only');
    let references = await state('minimax_h3_references');
    assert.equal(references.length, 3);
    let rawVideo = references.find(reference => reference.path === '/outputs/trimmed video.mp4');
    assert.ok(rawVideo, 'A plain video still attaches as a raw reference.');
    assert.equal(rawVideo.library_character_id, undefined);
    assert.equal(rawVideo.has_audio, false);

    await page.getByRole('button', {name: 'Edit Video 2 reference', exact: true}).click();
    await page.getByRole('group', {name: 'Video 2 reference settings', exact: true}).waitFor();
    replacementVideo = true;
    dialog = await open('Import Video 2 replacement from URL');
    await useClip(dialog, 'video_only');
    replacementVideo = false;
    references = await state('minimax_h3_references');
    rawVideo = references.find(reference => reference.library_character_id === undefined && reference.type === 'video');
    assert.equal(rawVideo.path, '/outputs/replacement video.mp4', 'A replacement changes the raw video path without binding it to a saved character.');

    sourceHasVideo = false;
    sourceHasAudio = true;
    dialog = await open('Import audio for Video 2 from URL');
    await useClip(dialog, 'audio_only');
    references = await state('minimax_h3_references');
    rawVideo = references.find(reference => reference.library_character_id === undefined && reference.type === 'video');
    assert.equal(rawVideo.audio_path, '/outputs/trimmed audio.wav', 'Audio replacement remains available on a raw video reference.');

    sourceHasVideo = true;
    sourceHasAudio = false;
    nextCharacter = makeSavedCharacter('saved-character-3', 'Replacement character');
    dialog = await open('Import Audio 2 + Video 2 replacement from URL');
    await dialog.getByRole('checkbox', {name: 'Save as a character reference', exact: true}).check();
    await dialog.getByRole('textbox', {name: 'Character name', exact: true}).fill('Replacement character');
    await dialog.getByRole('button', {name: 'Use clip', exact: true}).click();
    await dialog.waitFor({state: 'hidden'});
    await page.getByRole('button', {name: 'Edit Replacement character reference', exact: true}).waitFor();
    assert.deepEqual((await state('minimax_h3_references')).map(reference => reference.library_character_id),
      ['saved-character-1', 'saved-character-1', 'saved-character-3'], 'The saved visual-only character takes the raw video’s original slot.');

    await mount('frames', {modelOptions: {audio_prompt_type_sources: {selection: ['A', 'K']}}, params: {audio_guide: undefined}});
    dialog = await open('Import soundtrack from URL', shareLink);
    const player = dialog.locator('iframe[title="TikTok video preview"]');
    await player.waitFor();
    assert.equal(await player.getAttribute('src'), 'https://www.tiktok.com/player/v1/' + postId + '?autoplay=0&rel=0');
    assert.equal(await dialog.getByRole('link', {name: 'Open on TikTok'}).getAttribute('href'), shareLink);
    assert.equal(await dialog.getByRole('button', {name: 'Use clip', exact: true}).isEnabled(), false);
    assert.deepEqual(fallbackUploads, []);
    const chooseFile = async file => {
      const picker = page.waitForEvent('filechooser');
      await dialog.getByRole('button', {name: 'Upload saved file'}).click();
      await (await picker).setFiles(file);
    };
    await chooseFile({name: 'invalid.txt', mimeType: 'text/plain', buffer: Buffer.from('invalid')});
    await dialog.getByRole('alert').getByText('Choose a supported audio or video file.').waitFor();
    await player.waitFor();
    await chooseFile({name: 'saved-media.mp4', mimeType: 'video/mp4', buffer: Buffer.from('test fixture')});
    await dialog.getByText(/^Uploaded file · /).first().waitFor();
    assert.equal(await player.count(), 0);
    assert.equal(await dialog.getByRole('radio', {name: /^Video/}).count(), 0);
    await useClip(dialog, 'audio_only', undefined, 'Uploaded file');
    assert.deepEqual(fallbackUploads, ['invalid.txt', 'saved-media.mp4']);
    assert.equal(await state('audio_guide'), '/outputs/trimmed audio.wav');

    sourceHasVideo = true;
    sourceHasAudio = true;
    await mount('settings', {
      generationMode: 'video', params: {video_guide: undefined, video_prompt_type: 'V'},
      modelOptions: {guide_preprocessing: {choices: [['Control video', 'V']], default: 'V'}},
    });
    dialog = await open('Import control video from URL');
    await useClip(dialog, 'video_audio');
    assert.equal(await state('video_guide'), '/outputs/trimmed video.mp4');
    assert.equal(await page.evaluate(() => window.settingsClosed), undefined, 'Clicking the nested importer keeps Advanced settings open.');
    assert.equal(uploads.length, 0, 'Native destinations can use the trimmed asset without re-uploading it.');
    assert.ok(releases.length > 0);
    assert.deepEqual(errors, []);
    console.log('Verified filmstrip trimming, saved character attachments, reference limits, raw replacements, TikTok fallback, and Studio routing.');
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
