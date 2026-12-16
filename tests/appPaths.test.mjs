import assert from 'node:assert/strict';
import test from 'node:test';
import { normalizeAppBasePath, resolveAppPath } from '../src/features/offline/appPaths.js';

test('normalizes root and project-site base paths', () => {
  assert.equal(normalizeAppBasePath('/'), '/');
  assert.equal(normalizeAppBasePath('/boscriber'), '/boscriber/');
  assert.equal(normalizeAppBasePath('boscriber/'), '/boscriber/');
  assert.equal(normalizeAppBasePath(''), '/');
});

test('resolves app-local paths beneath the configured base path', () => {
  assert.equal(resolveAppPath('/config/models.json'), '/config/models.json');
  assert.equal(resolveAppPath('/config/models.json', '/boscriber/'), '/boscriber/config/models.json');
  assert.equal(resolveAppPath('sw.js', 'boscriber'), '/boscriber/sw.js');
});