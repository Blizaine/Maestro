// Focused model-delete preview copy and API confirmation payload check.
// Run: node tests/ui/model_delete_confirmation.cjs
const assert = require('node:assert/strict');
const path = require('node:path');
const root = path.resolve(__dirname, '../..');
const esbuild = require(path.join(root, 'ui/node_modules/esbuild'));

async function loadTransformed(entry, dependencies = {}) {
  const filename = path.join(root, entry);
  const source = require('node:fs').readFileSync(filename, 'utf8');
  const result = await esbuild.transform(source, { loader: 'ts', format: 'cjs' });
  const loaded = { exports: {} };
  const localRequire = name => Object.hasOwn(dependencies, name) ? dependencies[name] : require(name);
  new Function('exports', 'require', 'module', result.code)(loaded.exports, localRequire, loaded);
  return loaded.exports;
}

(async () => {
  const format = await loadTransformed('ui/src/lib/format.ts');
  const { modelDeleteConfirmationMessage } = await loadTransformed('ui/src/lib/modelDelete.ts', { './format': format });
  const api = await loadTransformed('ui/src/api/client.ts', { './readRequest': { getJson: async () => ({}) } });
  const preview = {
    model_type: 'shared_base',
    name: 'Shared Base Checkpoint',
    files: [{ file_id: 'file-one', filename: 'shared.safetensors', size_bytes: 1024 }],
    deletable_bytes: 1024 * 1024 * 1024,
    skipped_linked: ['linked.safetensors'],
    affected_models: [{
      model_type: 'child-workflow', name: 'Child Workflow', shared_bytes: 1024 * 1024 * 1024,
      files: ['shared.safetensors'],
    }],
    delete_scope: 'model checkpoint files',
    preview_token: 'preview-current',
    can_delete: true,
    blocked_files: [],
  };
  const message = modelDeleteConfirmationMessage(preview);
  assert.match(message, /1\.0 GB/, 'confirmation states the exact space reclaimed');
  assert.match(message, /Child Workflow \(1\.0 GB shared\)/, 'confirmation names dependent models and shared space');
  assert.match(message, /Linked read-only files will be kept/, 'confirmation states linked copies remain protected');

  const requests = [];
  const partialResult = {
    model_type: 'shared_base', deleted: ['shared.safetensors'], errors: ['extra.safetensors: access denied'],
  };
  const confirmation = {
    preview_token: preview.preview_token,
    acknowledge_shared: true,
    expected_affected_models: ['child-workflow'],
  };
  const originalFetch = global.fetch;
  global.fetch = async (url, options = {}) => {
    requests.push({ url: String(url), options });
    return {
      ok: true,
      status: options.method === 'DELETE' ? 207 : 200,
      json: async () => options.method === 'DELETE' ? partialResult : preview,
    };
  };
  try {
    await api.fetchModelDeletePreview('shared_base');
    const result = await api.deleteModel('shared_base', confirmation);
    assert.deepEqual(result.errors, partialResult.errors,
      'the API client preserves HTTP 207 partial-failure details for UI feedback');
  } finally {
    global.fetch = originalFetch;
  }
  assert.equal(requests[0].url, '/api/v1/models/shared_base/delete-preview');
  assert.equal(requests[0].options.method, undefined, 'preview uses a read-only GET');
  assert.equal(requests[1].options.method, 'DELETE');
  assert.deepEqual(JSON.parse(requests[1].options.body), confirmation,
    'delete sends the preview token and explicit dependent-model acknowledgement');
  console.log('Model delete confirmation copy and API payload passed.');
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
