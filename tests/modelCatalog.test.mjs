import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

const catalogUrl = new URL('../public/config/models.json', import.meta.url);
const catalog = JSON.parse(await readFile(catalogUrl, 'utf8'));

test('offers Auto and all language IDs from the multilingual Whisper model vocabulary', () => {
  assert.equal(catalog.languages[0].id, 'auto');
  assert.equal(catalog.languages.length, 100);
  assert.ok(catalog.languages.some((language) => language.id === 'uk' && language.pipelineValue === 'ukrainian'));
  assert.ok(catalog.languages.every((language) => language.id && language.label));
});

test('offers multilingual model sizes plus Ukrainian Large-v3 Turbo UK with device guidance', () => {
  assert.deepEqual(catalog.models.map((model) => model.id), [
    'whisper-tiny-multilingual',
    'whisper-base-multilingual',
    'whisper-small-multilingual',
    'whisper-medium-multilingual',
    'whisper-large-v3-turbo',
    'whisper-large-v3-turbo-uk',
    'whisper-large-v3',
  ]);
  assert.equal(catalog.models[0].repository, 'onnx-community/whisper-tiny');
  assert.equal(catalog.models[1].repository, 'onnx-community/whisper-base');
  assert.equal(catalog.models[5].repository, 'subtitleking/ihnatov-whisper-turbo-uk-onnx');
  assert.deepEqual(catalog.models.map((model) => model.recommendedDevice), [
    'mobile',
    'mobile',
    'mobile',
    'desktop',
    'mobile',
    'desktop',
    'desktop',
  ]);
  assert.ok(
    catalog.models
      .filter((model) => model.id !== 'whisper-large-v3-turbo-uk')
      .every((model) => model.wasmDtype === 'q8'),
  );
  assert.deepEqual(catalog.models[5].wasmDtype, { encoder_model: 'fp16', decoder_model_merged: 'q4' });
  assert.deepEqual(catalog.models[5].webgpuDtype, { encoder_model: 'fp16', decoder_model_merged: 'q4' });
  assert.deepEqual(catalog.models[0].webgpuFp16Dtype, { encoder_model: 'fp16', decoder_model_merged: 'fp16' });
  assert.deepEqual(catalog.models[1].webgpuFp16Dtype, { encoder_model: 'fp16', decoder_model_merged: 'fp16' });
  assert.deepEqual(catalog.models[2].webgpuFp16Dtype, { encoder_model: 'fp16', decoder_model_merged: 'q4' });
  assert.deepEqual(catalog.models[3].webgpuFp16Dtype, { encoder_model: 'fp16', decoder_model_merged: 'q4' });
});
