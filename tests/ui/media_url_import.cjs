// Verify that URL clips use the same Studio destinations as normal uploads.
const assert = require('node:assert/strict');
const path = require('node:path');
const root = path.resolve(__dirname, '../..');
const esbuild = require(path.join(root, 'ui/node_modules/esbuild'));
const {chromium} = require(process.env.MAESTRO_PLAYWRIGHT || 'playwright');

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
  const browser = await chromium.launch({
    headless: true,
    ...(process.platform === 'win32' ? {executablePath: process.env.MAESTRO_CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe'} : {}),
  });
  try {
    const page = await browser.newPage({viewport: {width: 420, height: 820}});
    const requests = [], characterRequests = [], errors = [], releases = [], uploads = [], fallbackUploads = [];
    const shareLink = 'https://www.tiktok.com/t/ZMaestroQa1/';
    const postId = '7698919516109065486';
    page.on('pageerror', error => errors.push(error.message));
    let sourceHasAudio = true;
    let failCharacter = true;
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
        id: 'session', title: 'Fixture source', provider: 'tiktok', duration: 24, start_time: 0,
        has_video: true, has_audio: sourceHasAudio, preview_has_audio: sourceHasAudio,
        preview_url: '/preview',
        video_resolutions: [
          {id: 'source', width: 1920, height: 1080},
          {id: '720p', width: 1280, height: 720},
          {id: '480p', width: 852, height: 480},
        ],
      });
      if (pathname === '/api/v1/editor/media/from-url/session/import') {
        const data = request.postDataJSON();
        requests.push(data);
        const audio = data.mode === 'audio_only';
        const name = audio ? 'trimmed audio.wav' : 'trimmed video.mp4';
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
        return json({id: 'test-character', name: data.name});
      }
      if (request.method() === 'DELETE') {
        releases.push(pathname);
        return route.fulfill({status: 204});
      }
      if (pathname === '/api/v1/upload' || pathname === '/api/v1/upload-audio') uploads.push(pathname);
      if (pathname === '/api/v1/characters') return json({characters: []});
      if (pathname === '/preview' || pathname.startsWith('/api/v1/file/')) return route.fulfill({status: 404});
      return json({});
    });
    await page.goto('http://maestro-url-import.test');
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
    const useClip = async (dialog, mode, resolution, provider = 'TikTok') => {
      await dialog.getByText(new RegExp('^' + provider + ' · ')).first().waitFor();
      await dialog.getByLabel('Selection out seconds').fill('7');
      await dialog.getByLabel('Selection in seconds').fill('2');
      await dialog.getByRole('button', {name: 'Use clip', exact: true}).click();
      await dialog.waitFor({state: 'hidden'});
      assert.deepEqual(requests.at(-1), {
        workspace: 'URL QA', start_time: 2, end_time: 7, mode, ...(resolution ? {resolution} : {}),
      });
    };

    await mount('frames', {modelOptions: {audio_prompt_type_sources: {selection: ['A', 'K']}}, params: {audio_guide: undefined, video_guide: undefined}});
    sourceHasAudio = false;
    let dialog = await open('Import soundtrack from URL');
    await dialog.getByRole('alert').getByText('This source has no audio track.').waitFor();
    assert.equal(await dialog.getByRole('button', {name: 'Use clip', exact: true}).isEnabled(), false);
    await page.keyboard.press('Escape');
    await dialog.waitFor({state: 'hidden'});
    assert.equal(await page.evaluate(() => document.activeElement.getAttribute('aria-label')), 'Import soundtrack from URL');

    sourceHasAudio = true;
    dialog = await open('Import soundtrack from URL');
    assert.equal(await dialog.getByRole('radio', {name: /^Video/}).count(), 0);
    await useClip(dialog, 'audio_only');
    assert.equal(await state('audio_guide'), '/outputs/trimmed audio.wav');
    assert.equal(await state('audio_prompt_type'), 'A');

    dialog = await open('Import control video from URL');
    await dialog.getByRole('radio', {name: /^Video only/}).click();
    await useClip(dialog, 'video_only');
    assert.equal(await state('video_guide'), '/outputs/trimmed video.mp4');
    assert.equal(await state('audio_guide'), '/outputs/trimmed audio.wav');

    await mount('references', {
      modelOptions: {omni_reference_limits: {image: 2, video: 1, audio: 1, total: 4}},
      params: {minimax_h3_references: []},
    });
    dialog = await open('Import reference from URL');
    await dialog.getByText('3–5 seconds is preferred for character references.', {exact: true}).waitFor();
    const resolution = dialog.getByRole('combobox', {name: 'Save resolution', exact: true});
    assert.equal(await resolution.inputValue(), 'source');
    await resolution.selectOption('480p');
    const inPoint = dialog.getByLabel('Selection in seconds');
    const outPoint = dialog.getByLabel('Selection out seconds');
    await outPoint.fill('24');
    await inPoint.fill('23');
    await dialog.getByRole('button', {name: '3s from playhead', exact: true}).click();
    assert.equal(await inPoint.inputValue(), '21');
    assert.equal(await outPoint.inputValue(), '24');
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
    await useReference.click();
    await dialog.getByRole('alert').getByText(/Character save failed/).waitFor();
    assert.deepEqual(await state('minimax_h3_references'), [], 'A failed character save leaves the input unchanged while the user can retry.');
    failCharacter = false;
    await useClip(dialog, 'video_audio', '480p');
    assert.equal(characterRequests.length, 2);
    assert.deepEqual(characterRequests[0], characterRequests[1]);
    assert.deepEqual(characterRequests[1], {
      clip_id: 'trimmed video.mp4', name: 'Example character', use_video_voice: true,
    });
    assert.equal(await page.evaluate(() => window.characterChanges), 1);
    assert.deepEqual((await state('minimax_h3_references')).map(({type, path, include_audio}) => ({type, path, include_audio})),
      [{type: 'video', path: '/outputs/trimmed video.mp4', include_audio: true}]);
    await page.getByRole('button', {name: 'Edit Audio 1 + Video 1 reference'}).click();
    dialog = await open('Import audio for Audio 1 + Video 1 from URL');
    await dialog.getByText(/^TikTok · /).first().waitFor();
    assert.equal(await dialog.getByRole('combobox', {name: 'Save resolution', exact: true}).count(), 0);
    assert.equal(await dialog.getByRole('checkbox', {name: 'Save as a character reference', exact: true}).count(), 0);
    await useClip(dialog, 'audio_only');
    assert.equal((await state('minimax_h3_references'))[0].audio_path, '/outputs/trimmed audio.wav');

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
    console.log('Verified TikTok preview and upload retry, clip resolution and ranges, character saving, and routing to Studio inputs.');
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
